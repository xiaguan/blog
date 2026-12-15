"""Reproduce PyTorch #193402 with two CUDA graphs and no custom kernels.

Run each case in a fresh process on a free GPU. Tested on RTX PRO 6000.
    uv run --no-project --python 3.13 --with torch==2.14.0 repro/cublas_workspace.py keep
    uv run --no-project --python 3.13 --with torch==2.14.0 repro/cublas_workspace.py reuse
    uv run --no-project --python 3.13 --with torch==2.14.0 repro/cublas_workspace.py empty

"empty" can cause a CUDA illegal address on affected builds. To compare policies,
use torch==2.15.0 with and without TORCH_CUBLAS_WORKSPACE_CACHE=1.
"""

import argparse

import torch


def print_history(tensor):
    # Follow one allocation through the native CUDA caching allocator.
    trace = torch.cuda.memory._snapshot()["device_traces"][tensor.device.index]
    for event in trace:
        if event.get("addr") != tensor.data_ptr():
            continue
        names = [frame["name"] for frame in event.get("frames", [])]
        functions = ("setWorkspaceForHandle", "CUDAGraph::reset", "clearCublasWorkspacesForStream")
        callers = [fn for fn in functions if any(fn in name for name in names)]
        print(event["action"], event["size"], *callers)


@torch.inference_mode()
def run(case):
    torch.manual_seed(410132)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    stream = torch.cuda.current_stream()
    x = torch.randn(24, 2304, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, 2304, device="cuda", dtype=torch.bfloat16)

    # Both graphs use one stream, separate pools. Keep all inputs and outputs alive.
    add = torch.cuda.CUDAGraph()
    with torch.cuda.graph(add, stream=stream):
        z = x + 1
    add.replay()
    stream.synchronize()

    ref = torch.mm(x, w.T, out_dtype=torch.float32)
    mm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mm, stream=stream):
        y = torch.mm(x, w.T, out_dtype=torch.float32)
    mm.replay()
    stream.synchronize()
    assert torch.equal(y, ref) and torch.equal(z, x + 1)
    y.zero_()

    if case != "keep":
        del add
    if case == "empty":
        torch.cuda.empty_cache()
    else:
        size = torch.backends.cuda.cublas_workspace_size()
        marker = torch.full((size,), 0xA5, device="cuda", dtype=torch.uint8)
        print_history(marker)
        before = marker.cpu()
        assert torch.all(before == 0xA5)

    mm.replay()
    stream.synchronize()
    after = None if case == "empty" else marker.cpu()
    correct = torch.equal(y, ref)
    print("matmul correct:", correct)
    assert correct
    if after is not None:
        changed = (after != before).sum().item()
        print("unrelated bytes changed:", changed)
        assert changed == 0, "Replaying the matmul modified an unrelated tensor"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("keep", "reuse", "empty"))
    case = parser.parse_args().case
    print(torch.__version__, torch.cuda.get_device_name(), case)
    torch.cuda.memory._record_memory_history(max_entries=512, stacks="all")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(case)
