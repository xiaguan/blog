#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "infront==0.1.0",
#     "numpy==2.4.6",
#     "safetensors==0.8.0",
#     "torch==2.14.0",
# ]
# ///

"""Inkling 2 Mini, text only. Run with uv run example.py --model DIR --port 8000."""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import infront
import torch
import torch.nn.functional as F
from safetensors import safe_open

BF16 = torch.bfloat16
MODEL = "thinkingmachines/inkling-2-mini"


def unpack(f, name):
    """Expand one expert projection on the GPU, eight experts at a time."""
    packed = f.get_tensor(name)
    scale = f.get_tensor(name + "_scale")
    nvfp4 = packed.dtype == torch.uint8
    if nvfp4:
        outer = f.get_tensor(name + "_amax") / f.get_tensor(name + "_outer_scale_denominator")
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        levels = torch.cat((levels, -levels))
        byte = torch.arange(256, device="cuda")
        pairs = torch.stack((levels[byte & 15], levels[byte >> 4]), dim=-1)

    out = torch.empty(
        (*scale.shape[:2], scale.size(2) * (16 if nvfp4 else 32)), device="cuda", dtype=BF16
    )
    for start in range(0, len(out), 8):
        group = slice(start, start + 8)
        s = scale[group].float()
        if nvfp4:
            values = pairs[packed[group].int()].view(*s.shape, 16)
            s = s * outer[group, None, None]
        else:
            values = packed[group].float().view(*s.shape, 32)
            s = torch.exp2(s - 127)
        out[group] = (values * s[..., None]).flatten(2)
    return out


def load(model: Path):
    weights, layers = {}, [{} for _ in range(24)]
    (checkpoint,) = model.glob("model-*.safetensors")
    with safe_open(checkpoint, framework="pt", device="cuda") as f:
        for key in f.offset_keys():
            if not key.startswith("model.llm."):
                continue
            name = key.removeprefix("model.llm.")
            if not name.startswith("layers."):
                weights[name] = f.get_tensor(key)
                continue
            _, index, name = name.split(".", 2)
            layer = layers[int(index)]
            if name.startswith("mlp.experts."):
                if name.endswith("_weight"):
                    layer[name] = unpack(f, key)
            else:
                layer[name] = f.get_tensor(key)
    return weights, layers


def rms(x):
    return F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)


def clip(x, limit):
    x = x.float()
    return (x * (limit / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(1)).to(BF16)


def conv(x, w, name, source=None):
    """Causal four-tap convolution. Dynamic K/V taps are stored newest first."""
    out = x.float()
    if source is None:
        taps = w[name + ".weight"][:, 0].float().T.flip(0)
    else:
        taps = w[name + ".static_w"].float()
        dynamic = F.linear(source, w[name + ".weight_proj"]).view(len(x), 8, 4)
    for lag in range(min(len(x), 4)):
        weight = taps[lag]
        if source is not None:
            weight = weight + dynamic[lag:, :, lag].repeat_interleave(128, dim=1)
        out[lag:].addcmul_(x[: len(x) - lag].float(), weight)
    return (out / (math.sqrt(5) if source is None else 3)).to(BF16)


def attention(w, xq, xk, xv, local):
    """Each of the eight K/V heads serves three query heads of width 128."""
    k = conv(F.linear(xk, w["attn.wk_dv.weight"]), w, "attn.k_sconv", None if local else xk)
    v = conv(F.linear(xv, w["attn.wv_dv.weight"]), w, "attn.v_sconv", None if local else xv)
    k = clip(k.view(-1, 8, 128), math.sqrt(512)).repeat_interleave(3, dim=1)
    v = rms(v.view(-1, 8, 128)).to(BF16).repeat_interleave(3, dim=1)
    pos = torch.arange(len(xq), device="cuda")
    out = torch.empty_like(xq)

    # Bound temporary score matrices even when the entire prefix is visible.
    chunk = 1024 if local else min(1024, 4_194_304 // len(xq))
    for start in range(0, len(xq), chunk):
        end = min(start + chunk, len(xq))
        left = max(0, start - 1023) if local else 0
        x = xq[start:end]
        q = F.linear(x, w["attn.wq_du.weight"]).view(-1, 24, 128)
        r = F.linear(x, w["attn.wr_du.weight"]).view(-1, 24, 16)
        q = clip(q.float() * w["attn.q_l2_clip.scale"], math.sqrt(512))
        r = clip(r.float() * w["attn.rel_l2_clip.scale"], 8)
        if not local:
            scale = 1 + 0.1 * ((pos[start:end, None, None] + 1) / 8192).clamp_min(1).log()
            q, r = (q * scale).to(BF16), (r * scale).to(BF16)

        lag = pos[start:end, None] - pos[None, left:end]
        bias = (r @ w["attn.rel_logits_proj.proj"]).transpose(0, 1)
        bias = bias.gather(2, lag.clamp(0, 1023).expand(24, -1, -1))
        scores = torch.einsum("thd,shd->hts", q, k[left:end]).float() / math.sqrt(128)
        scores += bias.masked_fill(lag >= 1024, -torch.inf if local else 0)
        scores.masked_fill_(lag < 0, -torch.inf)
        # The extra softmax entry is an attention sink with value zero.
        sink = F.linear(x, w["attn.attn_sink_proj.weight"]).T.unsqueeze(-1)
        probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        y = torch.einsum("hts,shd->thd", probs.to(BF16), v[left:end]).flatten(1)
        gate = F.linear(x, w["attn.gate_attn.weight"]).float().sigmoid()
        out[start:end] = F.linear((y * gate).to(BF16), w["attn.wo_ud.weight"])
    return conv(out, w, "attn_sconv")


def moe(w, x):
    logits = F.linear(x.float(), w["mlp.gate.weight"].float())
    ids = (logits.sigmoid() + w["mlp.gate.bias"]).topk(8).indices
    gain = 8 * F.logsigmoid(logits.gather(1, ids)).softmax(1)

    # Group the eight routes per token by expert, then sum them back by token.
    ids = ids.flatten()
    order = ids.argsort()
    tokens = order // 8
    ends = ids.bincount(minlength=128).cumsum(0, dtype=torch.int32)
    pairs = F.grouped_mm(x[tokens], w["mlp.experts.w13_weight"].mT, offs=ends)
    gate, up = pairs.float().view(len(order), -1, 2).unbind(-1)
    hidden = (4 * (gate / 4).tanh()) * gate.sigmoid() * (25 * (up / 25).tanh())
    hidden *= gain.flatten()[order, None]
    y = F.grouped_mm(hidden.to(BF16), w["mlp.experts.w2_weight"].mT, offs=ends)
    return torch.zeros_like(x, dtype=torch.float32).index_add_(0, tokens, y.float()).to(BF16)


def mix(blocks, query):
    """Attention across residual blocks at the same token position."""
    states = rms(torch.stack(blocks, dim=1))
    scores = (states @ query) / math.sqrt(states.size(-1))
    return (scores.softmax(1).unsqueeze(-1) * states).sum(1)


def blend(w, stream, x, message):
    prefix = f"controllers.{stream}."
    pair = torch.cat((rms(x), rms(message)), dim=-1)
    h = F.linear(pair.to(BF16), w[prefix + "down_weight"]).float()
    forget = F.linear(h, w[prefix + "forget_weight"].float()).tanh()
    gain = F.linear(h, w[prefix + "gain_weight"].float()).tanh()
    return (1 - forget) * x + gain * message


class Inkling:
    def __init__(self, model):
        self.w, self.layers = load(model)

    def layer(self, i, blocks, previous):
        """Finish a residual block every six layers. Its final attention spans the prefix."""
        w = self.layers[i]
        local = i % 6 != 5
        if previous:
            j = 2 * (i - 6)
            attn, mlp = self.w["middle_cycle_cross_pass_queries"][j : j + 2]
            k, v = self.w["middle_cycle_cross_pass_kv_queries"][j : j + 2]
            messages = {"attn": attn, "k": k, "v": v, "mlp": mlp}

        def read(stream, query, norm):
            parts = []
            for start in range(0, len(blocks[-1]), 8192):
                s = slice(start, start + 8192)
                x = mix([b[s] for b in blocks], query) if query is not None else blocks[-1][s]
                if previous:
                    msg = mix([b[s] for b in previous], messages[stream])
                    x = blend(w, stream, x, msg)
                parts.append((rms(x) * w[norm + ".weight"]).to(BF16))
            return torch.cat(parts)

        query = self.w[f"attn_res.attn_queries.{i - 1}"] if i else None
        if local:
            q = k = v = read("attn", query, "attn_norm")
            if previous:
                k = read("k", query, "attn_norm")
                v = read("v", query, "attn_norm")
        else:
            q = read("attn", query[0], "q_input_norm")
            k = read("k", query[1], "k_input_norm")
            v = read("v", query[2], "v_input_norm")

        y = attention(w, q, k, v, local)
        if i % 6 == 0:
            blocks.append(y)
        else:
            blocks[-1] = blocks[-1].float() + y
        x = read("mlp", self.w[f"attn_res.mlp_queries.{i}"], "mlp_norm")
        y = torch.cat([moe(w, part) for part in x.split(8192)])
        blocks[-1] = (blocks[-1].float() + conv(y, w, "mlp_sconv")).to(BF16)

    @torch.inference_mode()
    def logits(self, tokens, last=1):
        w = self.w
        x = w["embed.weight"][torch.tensor(tokens, device="cuda")]
        prelude = [(rms(x) * w["embed_norm.weight"]).to(BF16)]
        for i in range(6):
            self.layer(i, prelude, None)

        # Every pass restarts at the prelude. Later passes read the preceding pass's two blocks.
        previous = None
        for _ in range(3):
            blocks = prelude.copy()
            for i in range(6, 18):
                self.layer(i, blocks, previous)
            previous = blocks[2:]
        for i in range(18, 24):
            self.layer(i, blocks, None)

        x = mix([b[-last:] for b in blocks], w["attn_res.output_query"])
        x = (rms(x) * w["norm.weight"]).to(BF16)
        logits = torch.mm(x, w["unembed.weight"][:200058].T, out_dtype=torch.float32)
        return 30 * (logits / 30).tanh()


class Scheduler:
    """FIFO, one greedy token per step. Recompute the whole prefix every time."""

    def __init__(self, model):
        self.model = Inkling(model)
        self.queue = deque()
        self.tokens = []

    def submit(self, request: infront.Request):
        self.queue.append(request)

    def step(self, ledger: infront.RequestLedger):
        if not self.queue:
            return
        req = self.queue[0]
        if ledger.is_aborted(req.id):
            ledger.retire(req.id)
        else:
            if not ledger.is_active(req.id):
                ledger.admit(req.id)
                self.tokens = req.prompt_tokens
            token = self.model.logits(self.tokens).argmax().item()
            self.tokens.append(token)
            count = ledger.completion_tokens(req.id)
            stop = req.stop_policy.classify(token) if count >= req.min_tokens else None
            ledger.push_tokens(req.id, [token])
            if stop is not None:
                ledger.finish(req.id, infront.FinishReason.stop(stop))
            elif count + 1 >= req.max_tokens:
                ledger.finish(req.id, infront.FinishReason.length())
            else:
                return
        self.queue.popleft()
        self.tokens = []

    def metrics(self):
        running = int(bool(self.tokens))
        return infront.SchedulerMetrics(
            num_running_reqs=running, num_waiting_reqs=len(self.queue) - running
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    infront.serve(
        lambda: Scheduler(args.model),
        model=args.model,
        served_model_names=[MODEL],
        host="127.0.0.1",
        port=args.port,
        max_model_len=config["text_config"]["model_max_length"],
        capabilities=infront.Capabilities(logprobs=False, sampling=False),
    )
