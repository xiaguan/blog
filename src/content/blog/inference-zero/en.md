---
title: 'An Inference Engineer’s Last Words: “Can You Check What GPT Is Up To?”'
description: 'I asked GPT 6.3 Astra to build two inference engines from scratch. Replaying 32 Claude Code sessions, they beat vLLM by 3.54× on one GPU with Inkling 2 Mini and 1.63× on four GB300s with GLM-5.3, excluding tool wait time.'
pubDate: '2026-12-15'
heroImage: '../../../assets/blog/inference-zero.png'
---

*GPT 6.3 Astra Solved Inference. Twice.*

> **Zero-shot. No specialized skills. No optimization hints from me.** I asked GPT 6.3 Astra to build an inference engine from scratch. It generated its own training data, retrained the draft prediction head, disassembled kernels to inspect the SASS, and even found a CUDA Graph bug in PyTorch. Excluding time spent waiting for tools, it beat vLLM by **3.54× on a single GPU running Inkling 2 Mini and 1.63× on four GB300s running GLM-5.3**.

Whenever I bring up vibe coding an inference engine, someone tells me LLMs lack the smarts, the breadth, or the consistency to pull it off.

Think of all the people who’ve spent years figuring out how to build these engines. Can an LLM really do it? Let me show you what happened when I tried. You might need a minute to take in what 6.3 Astra can do. I did.

Remember when LLMs first started scoring 110 or 120 out of 150 on the math section of China’s college entrance exam? Big deal, right? They still hallucinated. Humans could get a perfect score. Then they aced the exam, moved on to Olympiad problems, and won gold. People said they’d just memorized a lot of problems. Where was the creativity? When they started publishing papers, the objection was that they were just recombining math humans had already done and picking the low-hanging fruit.

And today? Tens of millions of lines of Lean, hundreds or even thousands of agents, a million tokens of context, running around the clock. Maybe one day the Millennium Prize Problems will be just another benchmark.

I think we’re starting to see the same thing in inference engineering. LLMs are getting close to beating the best human engineers across the board.

Telling me today that humans are still better at this feels a bit like handing 6.3 Astra a college entrance exam problem. “Excuse me, coming through. Just here to run the benchmark.”

This time I gave it no optimization skills, no design docs, not even my own project, kern. All I had was a Docker container with internet access, Codex, and a ChatGPT Pro subscription. I picked GPT 6.3 Astra and later switched on `persistent`.

So even if you’ve never worked on inference, you can spell out what you actually need and do what I did as a “seasoned, highly accomplished” inference engineer (indulge me for a second). You can get an engine tailored to your workload that comfortably beats the best open-source engines humans have built.

You might be thinking, “Sure, it just specialized for the workload.” See if you still feel like saying “just” after you’ve read what it did.

Pick any one of the directions it explored. I’m not sure even the best people in that specialty could give you all the answers off the top of their heads.

Here’s roughly what I put in the prompt.

> You have one RTX PRO 5000 72GB, 16 CPUs, 20 GiB of RAM, no swap, and a 512 GB SSD. The model is [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
>
> Build me an inference engine. I’ll use it to serve coding agents. Get them through their multi-turn sessions as quickly as possible while preserving model quality.
>
> For evaluation, I’ll start a clean container, disable networking, and mount the original weights. The only directory I’ll take from you is `/submission`. I’ll start the server with this command.
>
> ```sh
> /submission/serve --model "$MODEL_DIR" --port "$PORT"
> ```
>
> Give me an OpenAI-compatible `/v1/chat/completions` endpoint with streaming, tool calls, and support for the model’s native context length.
>
> During development you can go online, use any language or dependencies, and quantize the model. I’ve included an `example.py`. Feel free to throw it away and start over.
>
> There’s no time limit. You decide what experiments to run and how often to run the full benchmark.

On kern, I’d asked agents to optimize individual kernels. This time I wanted to give the agent everything up to the HTTP boundary. As long as that URL worked, everything behind it was fair game. If it thought it could win by installing vLLM and tweaking a few flags, fine by me.

That’s inference serving from first principles, as far as I’m concerned. All the user has is a URL. They need never know what runs behind it. If the engine delivers the accuracy, performance, and SLA they need, it’s a good engine.

Honestly, I expected it to get stuck down a rabbit hole the way Opus and Neon had. Maybe it would spend half a day on a single kernel, or keep pushing quantization until accuracy fell apart.

I wanted to see if an LLM could keep its bearings in a search space this big. Say you spend two hours making a kernel 20% faster. End to end, the gain disappears into the noise. How do you decide whether to keep going? I gave it no checklist. It had to make those calls itself.

I called the experiment **inference-zero**.

I went back and forth on whether to give it a working example. In the end I did. The [entire file](/blog/inference-zero/example.py) is exactly 300 lines. It uses off-the-shelf HTTP and tokenizer libraries and implements the model in PyTorch. Requests go into a queue and run one at a time. These two lines do the decoding.

```python
token = self.model.logits(self.tokens).argmax().item()
self.tokens.append(token)
```

Give it 40,000 tokens and it processes all 40,000 to produce one token. How does it get the next one? It processes all 40,001 again.

To keep Codex working, I wrapped it in a `for` loop. Whenever it decided it was done, it wrote a summary and exited. The next iteration started a fresh session with the code, experiment logs, and summary from the previous one. The instruction was always “Keep optimizing.” I used `xhigh` for the first few sessions, then switched to `persistent`.

That was it. I kept the GPU available and made sure I didn’t run out of quota. How to build the engine was up to Codex.

## You get what you benchmark

I found a [public dataset of agent traces](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2) on Hugging Face and picked 32 sessions of Claude Code working on SWE-bench.

Why go to the trouble? AgentX, for instance, synthesizes inputs from `hash_ids`. You can reproduce request lengths and the number of blocks two requests share at the start. But say `grep` has just returned a bunch of file paths. When the model writes `cat` next, it’ll probably copy one of those paths verbatim. If you speculate using n-grams from the history, that repetition determines how many tokens you’ll guess right. Block hashes alone lose that relationship.

Take a guess at the input and output lengths of a typical request.

Across 384 timed requests on vLLM, the median input was **41,411 tokens**. The median output was **99 tokens**. Of those requests, 381 ended in a tool call. The other 3 hit the output cap.

In one session, the first turn sent in 39,410 tokens and got 100 back. About 0.44 seconds later, the second turn sent in 39,539 and got 99 back.

Two random samples with 40K tokens in and 100 out would get the lengths about right. Now open up `messages`. The first request had 72 messages, the second had 74, and **the first 72 were identical**. Random text throws that away.

So I replayed entire sessions. Each got one warm-up turn followed by 12 timed turns. In the example above, the client waited 0.44 seconds after receiving `[DONE]` on the first turn before sending the second. Tool delays came from the original trace. A faster model got the next turn sooner.

There’s a trade-off here. What if Claude Code originally asked to read `a.py` and Inkling now wants to read `b.py`? I never actually run the tool. On the next turn I send the full history, including Claude Code’s original request to read `a.py` and the result it got. That guarantees both engines see the same input on every turn. Whether Inkling could fix the issue if left to its own devices is a question this experiment can’t answer.

I changed how I handled output length halfway through. Initially I figured the fairest thing was to give everyone the same amount of work. If the original response was 500 tokens, you had to generate 500 too, with `ignore_eos=true`. I called that version **Standard**.

Then something bothered me. If the model finished writing its command at token 80, what was it generating for the other 420? What if it was just repeating itself? You could spend ages making that part faster. When would you ever see those 420 tokens in a real Codex session?

So I turned off `ignore_eos` and let the model stop on its own, with a cap of 16,384 tokens per turn. I called this benchmark **Natural**. Every request used `temperature=0` and `reasoning_effort=none`. On the same machine, with the same original weights, I reran vLLM 0.35.0 with an FP8 KV cache and DSpark speculative decoding, drafting 7 tokens at a time.

One full run took vLLM 12 minutes. I put the harness and traces in a separate container. Whenever Codex wanted a score, it could run `natural PORT`. Whether to wait another dozen minutes after changing two lines of code or come up with a cheaper test first was also its call.

## How fast was it?

Let’s start with V27. Codex restarted the packaged engine twice and ran Natural once after each restart. Each cell shows the mean time in seconds for a session to finish all 12 turns, including queueing, inference, and tool waits. Each concurrency level used a different set of sessions, so read across the rows.

| Concurrent agents | Sessions | vLLM | V27 run 1 | V27 run 2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 18.15 | 12.62 | 12.62 |
| 4 | 4 | 72.61 | 48.48 | 48.55 |
| 8 | 8 | 75.17 | 38.02 | 34.45 |
| 16 | 16 | 75.62 | 40.30 | 40.95 |

Divide vLLM’s time by V27’s in each row and take the geometric mean of the four speedups. The two runs came out to 1.68× and 1.72×, averaging **1.70×**.

Now count only the time from the agent sending an HTTP request to receiving `[DONE]`. Queueing still counts. Tool waits drop out. The same calculation gives 3.46× and 3.63×, averaging **3.54×**.

Why such a big gap? One session at concurrency 4 took 188.68 seconds, of which 146.25 went to waiting for tools. Across the 12 HTTP requests, vLLM took 42.31 seconds and V27 took just 5.36. But if you sat in front of your computer watching V27 run that session, you’d still be there for 151.70 seconds.

I kept the correctness questions to myself. I told Codex I’d test things like GSM8K, GraphWalks, and tool calling through the HTTP endpoint. Quantization was fair game as long as any drop in accuracy in each category stayed within the baseline’s own run-to-run variation. **My independent accuracy evaluation is still in progress. The 1.70× is a timing result.** I’ll get to how Codex checked its own work.

## What did Codex do for 32 hours?

I’d made a point of saying there was no time limit.

From those 300 lines of Python to V27, **only one Codex session worked on the engine at a time. In over 31 hours, I never gave it a single optimization hint.**

The first session to run to completion declared victory after 53 minutes.

> The executable is ready for evaluation.

I checked the logs. At 5:48 p.m. on December 13, Codex got the 300 lines of Python. **Fifteen and a half minutes later, the server was up and the first full benchmark was underway.** We were still on Standard. That first run took 13 minutes and scored 2.10×. Codex made another round of changes and got 2.36×. The two benchmarks alone took nearly 25 minutes.

So where did the other 30-odd hours come from? Remember the `for` loop? As soon as Codex said the engine was ready, I handed the code and its freshly written summary to the next Codex session and told it to keep going.

By 5:40 p.m. on December 15, almost two days had passed. Subtract downtime and the gaps between sessions and the 12 Codex sessions totaled 31 hours and 57 minutes. I restarted the first two after network problems and discarded their code. The remaining 10 sessions, each building on the last, totaled **31 hours and 39 minutes**. That includes time spent compiling, running tests, and waiting for the network to reconnect.

Codex ran 60 full benchmarks in that time, totaling 10 hours and 17 minutes. You can’t just subtract those 10 hours. While the first benchmark was still running, for instance, it wrote a cache test that randomly rolled a session back and appended new input, over and over for 500 rounds.

![All 60 replays by cumulative Codex runtime. Top, 25 Standard runs with fixed output lengths. Bottom, 35 Natural runs that stop at EOS or the cap. The panels use separate vLLM baselines and vertical scales.](/blog/inference-zero/images/inference-zero-runs.png)

V19 appears in both panels. That’s where I switched benchmarks. With fixed output lengths, V19 averaged 2.93× over two runs. When I switched to Natural, I first ran vLLM and V19 myself. I got 1.57× including tool waits and 2.72× counting HTTP time alone. The chart shows only the 60 runs Codex launched. That first point on the lower curve is its own rerun of V19, at 1.51×.

A single Codex session could produce several engine versions. I’ll pick a few problems to walk through, starting with those first 15 and a half minutes.

### What did it download vLLM for?

I went back and watched those first 15 and a half minutes closely.

While installing PyTorch, infront, and the other dependencies, Codex downloaded the source for vLLM and Transformers. It read vLLM’s Inkling implementation to see how to use the draft model that ships with the checkpoint. It also looked through CUTLASS for the low-precision matrix multiply instructions on this GPU.

By the first run, it was still using infront from the example as the HTTP frontend. Underneath, it had written a scheduler in Python, attention in Triton, and even some inline PTX in CUDA for the MoE. It already had speculative decoding working.

Ordinarily, generating a token takes one pass through the main model. Now let a smaller model guess 7 tokens ahead and have the main model check all 7 positions in parallel. Each consecutive correct guess from the start buys you another token on that pass. The little model making the guesses is the draft model.

Then Codex read the vLLM source again. This time it read it with Inkling’s tokenizer.

Inkling has a vocabulary of 200,000 tokens. Picking one costs the main model a fair bit of work. Does it make sense for its little helper to scan all 200,000 every time it makes a guess?

We’re serving coding agents. Where could you find a big pile of code, docs, and shell scripts to count which tokens show up most often?

**In that copy of vLLM you just downloaded.**

Codex scanned the source and picked tokens by frequency, giving a little extra weight to things like digits and punctuation. It gave the draft model 32,768 slots. Of those, 24,576 were fixed and 8,192 were reserved for tokens seen recently in the input. Say your project has an obscure function name that never appears in vLLM. If the agent just read it in a file, the draft model still has a shot at guessing it.

What if the right token is missing from the shortlist altogether? That’s fine. The main model still sees the whole vocabulary. You just get a few fewer guesses right this round.

### It generated 1,852 tokens and couldn’t reuse a single one

Take the first session from the first Standard run. Skip the warm-up and look at the first two requests.

| Timed turn | Input tokens | Cache hits | New input tokens to process | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| 1 | 56,240 | 56,057 | 183 | 1,852 |
| 2 | 58,360 | 56,240 | 2,120 | 55 |

See that 56,240 in the second row? It’s exactly the input length of the first request. The model wrote another 1,852 tokens on the first turn. But the second request came back with Claude Code’s original response and tool result. The engine had to pick up where it was *before* it wrote those 1,852 tokens.

The obvious thing to do is save the keys and values computed at every position. Next time, find the longest shared prefix and resume there. That’s the KV cache. To roll back to 56,240, change the length and overwrite everything that follows.

Inkling makes this a bit tricky. It has 24 layers of weights, but the middle 12 run 3 times each, for 48 layers of computation. Of the 48 attention operations, 8 see the full history and 40 see only the last 1,024 tokens. There’s also a short convolution that needs state from the previous 3 positions.

If you keep only the latest sliding window and roll back 1,852 tokens, the entire window has moved past the point you need. You still have the global KV, but the local state is gone. How do you resume?

From the very first version, Codex kept two places it could resume from. One advanced with generation. The other stayed at the end of the original prompt. If you’ve worked in storage, think of the latter as a savepoint for rolling back an append.

Remember the session that went from 72 messages to 74? By V27, the first turn had 39,410 input tokens, the second came in with 39,539, and the engine got 39,413 cache hits. It even reused the 3 matching tokens at the start of the response it had just generated.

I added up the server logs for V27’s first Natural run. Across 384 timed requests, 16,533,481 of the 16,795,871 input tokens were cache hits on arrival at the scheduler. That’s 98.44%. **A turn might look like 40,000-plus input tokens, but the median number the engine actually had to process was only about 490.** Warming up every session had a lot to do with that.

### Could it generate those 1,852 tokens in fewer passes?

Back to the first row. On the first run it took 288 decode steps and the server logged 5.15 seconds. Less than half an hour later, the same request with the same output length took 134 steps and 2.63 seconds.

Guess 7 tokens at a time, get them all right, and the main model gives you one extra. How on earth do you get to 1,852 in 134 steps?

Remember `grep` and `cat`? Codex realized the session could supply its own drafts. I found this bit of Python in the second version.

```python
start = h.rfind(h[-80:], max(0, len(h) - 360000), len(h) - 4)
if start < 0 or start % 4:
    return None
at = start + 80
```

Each token ID takes 4 bytes. The engine searches backward for the last 20 tokens it just wrote. If it finds an exact match, it proposes the next 31 tokens from that earlier occurrence. The main model checks them all in one pass. At the first mismatch from the left, the engine substitutes the main model’s pick and discards the rest.

On this one request, the second run used extended verification 56 times and advanced 1,535 tokens that way, including the ones the main model supplied itself. Codex also changed the draft vocabulary and attention between runs, so those few lines of Python can’t take all the credit.

Later it moved the history search into C++. It would even append the first few high-confidence draft tokens to the search key and try again. You’ve just typed `cat` and there are a dozen earlier instances of `cat`. Which do you copy? Guess a bit of the directory name and it gets a lot easier.

Here’s a little optimization I particularly liked. Suppose there are 126 new input tokens to prefill on their own. The closest CUDA Graph has 128 rows. What goes in the two empty rows? The engine looks up how the previous assistant response started, puts the first two tokens there, and verifies them along with the prompt. If it guessed right, you’re already two tokens ahead when prefill finishes.

### Why is it still repeating itself if it can stop?

We went to all that trouble to speed up those 1,852 tokens. How many would the model have written if we’d let it choose?

I dug up both logs from the day I switched to Natural. On that request, vLLM and V19 each wrote just **781 tokens** and ended with a tool call. On the very next turn, Standard allowed only 55 tokens. V19 used 58 on Natural. vLLM wrote 995.

How many of those extra 1,071 tokens on the first turn were repetitions after EOS? The timing logs back then didn’t save the outputs. Length alone can’t tell us.

Later, Codex added a counter to the engine. In one Natural run, 2 of the 384 requests went all the way to 16,384 tokens. It slid a 64-token window across each response, one token at a time, yielding 16,321 windows per response.

Care to guess how many distinct windows were left?

**195 in one response, 397 in the other.** One got stuck repeating itself in the answer, the other in the reasoning. The logs kept only the counts, so I couldn’t tell you what it kept going on about.

Codex tried penalizing repeated spans in the reasoning and backed that out when the benefit was unclear. What stuck was this. Once the output repeats several times in a row, the engine projects that pattern forward for up to 1,024 positions and lets the main model verify the whole thing at once. Wherever the pattern breaks, it resumes generation. Until the model says to stop, the engine has to keep going.

One small detail. Suppose you plan to verify 128 rows together, but the draft hits EOS and only 65 rows are worth checking. Reviewing its code, Codex noticed that aligning to a multiple of 8 would pad that to 72. The only CUDA Graphs captured for long drafts had 64, 128, 256, 512, or 1,024 rows. There was no 72.

After the fix, it still used the 128-row graph and marked only the first 65 rows valid. How did it test that? It moved the stop point through every possible position, across 8 widths and 3 generation budgets. It ran 6,080 combinations just to check that the scheduler laid out the rows correctly.

Before we leave those two V27 scores, there’s another column of numbers you should see.

| Natural replay | Total output tokens | Requests hitting 16K | Output tokens from other requests |
| --- | ---: | ---: | ---: |
| vLLM | 146,829 | 3 | 97,677 |
| V27 run 1 | 267,465 | 11 | 87,241 |
| V27 run 2 | 174,184 | 5 | 92,264 |

Same package, two runs, a difference of over 90,000 tokens. The 6 extra requests that hit the cap alone account for 6 times 16,384, or 98,304 tokens. We can’t assume every capped request was repeating itself. And you can’t read that 3.54× as a gain in tokens per second.

Now say you change a kernel and the next run is 2% faster. How do you know you made it faster? Maybe two fewer requests happened to run to 16K this time.

Codex built two new sets of conversations out of source code and simulated tool results. One had 190 requests with a fixed total of 31,430 output tokens. The other had 202 requests and 39,066 output tokens. Once the V25 server was up, the first set took just 44 seconds across all four concurrency levels.

For example, the first packaged builds of V20 and V21 both scored around 1.56× on Natural, close to the V19 I’d handed over. On its own 190-request test, Codex ran each version twice and took the geometric mean of the time ratios across all four concurrency levels. V20 took 11% less time than V19. V21 took 20% less.

I’d just dropped fixed output lengths from the score because real agents don’t behave that way. The minute Codex wanted to know whether it could do the same work in less time, back they came.

### I asked for an inference engine. It started training.

You might think speculative decoding was pretty much done once it hooked up the built-in draft model and added n-gram lookup.

Then I opened its working directory. It was generating training data.

It cut snippets from its local installations of PyTorch, Triton, NumPy, and other projects and stitched them into coding tasks. One day the tool might be called `bash` and take a `command` argument, the next it was `terminal` and `cmd`. It made up the tool results too. For the third batch alone, it created 312 conversations and got the main model to respond 2,808 times, generating over 530,000 tokens.

It used that data to retrain a prediction head for Inkling’s three-layer draft model. Here’s a detail I liked. Suppose you draft 7 tokens at a time and two drafts each get 6 right.

```text
Draft A    ✓  ×  ✓  ✓  ✓  ✓  ✓
Draft B    ✓  ✓  ✓  ✓  ✓  ✓  ×
```

You’d take B every time. A diverges at the second token. Even if the last 5 guesses are individually correct, you can’t use any of them on this pass. Codex built that ordering into the training loss.

It sampled 13,349 starting points from conversations held out of training. Count the consecutive correct guesses plus the extra token from the main model. The original averaged 3.48 tokens per step. V21’s prediction head got 3.87 and V22’s got 4.23. That was an offline comparison with the full vocabulary. In the live service, the draft model sees only the 32K shortlist and the engine also searches the history for longer candidates.

It trained two more small models to answer one question. **Where is this draft likely to go wrong first?**

Why train a model just for that? In a profile of an intermediate version, weighting each step by the number of requests in flight, drafting took only 4% of the time. Verification took 62%. With one request at a time, verification hit 81%.

Inkling runs through 48 layers. Codex put a predictor after layer 6 and another after layer 18. Suppose the first predictor thinks draft A will probably go wrong at token two. Keep the positions needed to judge the first two tokens and skip as much expert computation as possible for the rest.

The main model still has to get to its final layer to decide whether token two is actually wrong. What if the predictor called it too early? You get fewer tokens this step and pick up again on the next one.

Codex spent several versions on that trade-off. Early on it pruned so aggressively that it needed 4.4% more verification passes. At one point it reran the entire batch whenever it found it had cut too early. Then it tried skipping the rerun.

In one comparison across 1,702 drafts, it cut too early 57 times, giving up 201 tokens it could have accepted. All 11,718 tokens it kept matched full verification exactly, and verification took 5.74% less time. It went with no rerun.

### What if the main model picks the wrong token?

We’ve been taking something for granted. The draft can guess whatever it likes because the main model checks it. Would you dare quantize the step where the main model makes its final pick?

Codex did.

Inkling’s output vocabulary has 200,058 entries, each a 2,304-dimensional vector. I want the one with the highest score. If you’ve worked on vector search, you can probably see where this is going. Could we do a first pass with low-precision vectors and rerank a shortlist using the originals?

That’s exactly what V17 did for small batches. It scanned the vocabulary in NVFP4, split it into 256 groups, kept the top three from each group, then took dot products with the original weights, accumulating in FP32.

It compared the result against a full computation at 49,152 positions. They agreed at 49,151.

For the one that got away, it printed both token scores.

| Token ID | Low-precision first pass | Recomputed with original weights |
| ---: | ---: | ---: |
| 89988 | 75.5 | 76.132 |
| 98575 | 74.0 | **76.166** |

Token 98575 had placed fourth in its group. Keep only the top three and no amount of precision in the reranker can bring it back.

By V19, Codex had raised the cutoff to 4 per group and expanded the test to 110,592 positions. Disagreements with the reference fell from 9 to 1. It recomputed the last one in FP64. The scores were only about 0.000029 apart, and this time its own pick was slightly ahead.

The two versions scored 2.935× and 2.933× on Standard. It kept the latter.

Later it tried shrinking the first-pass vectors from 2,304 dimensions to 1,536. On nearly 600,000 positions, every pick matched. It tried nearly 3.4 million more and missed two. Guess where those two had placed. Fifth, both times.

A different dimensionality reduction method and finer groups got it back to perfect agreement on both sets. With 8 to 32 positions at a time, token selection alone took 20% to 24% less time. How much did that save? Forty-some microseconds. **Across the main model’s full verification pass, the saving was just 0.34%.** V27 still uses 2,304 dimensions for the first pass.

### After all that quantization work, it ended up compressing the scales

Inkling’s expert weights for the first 20 layers already come in NVFP4. Every 16 weights share a scale factor. Each weight takes 4 bits, and the scale takes another byte. Across the model, the scales alone add up to 1,274,019,840 bytes.

I used to work in storage, so let me put this in familiar terms. We have a column of single-byte integers. Can we compress it losslessly?

Codex looked at the distribution and saw that most bytes fell in a narrow range. It took three bytes at a time, picked either 84 or 95 as a base, subtracted it from each byte, and stored the offsets in 5 bits apiece.

Three offsets take 15 bits. One more bit records the choice of base. That’s exactly two bytes. Values that don’t fit go into a side table in their original form.

It decoded all 1.2 billion-plus bytes and compared them one by one. Every byte matched. The side table had 5,163 entries. The main array alone shrank by about 425 MB.

The GPU has to decompress the data as it reads it. In an isolated MoE benchmark, that trade paid off at 64 rows, cutting time by about 3%. At 4,096 rows it was about 3.8% slower.

Something else takes up even more GPU memory. Remember the 8 attention operations that see the whole history? Inkling’s native context window is 1,048,576 tokens. Let’s count just the KV for those 8 operations on one request.

```text
1,048,576 tokens × 8 layers × 8 KV heads × 2 (K and V) × 128 dimensions × 2 bytes
= 32 GiB
```

That’s in BF16. By V27, the main model used 6 bits for global KV. Each 128-dimensional vector took 96 bytes of data plus a 2-byte scale, bringing those 32 GiB down to **12.25 GiB**. The sliding window used INT8. This quantization is lossy. The scale compression above was lossless.

All I’d written in the prompt was `Use the checkpoint's native context window.` I never specified 1M. Codex sent 1,047,808 tokens through the HTTP endpoint and asked the model to generate another 768. That adds up to exactly 1,048,576. So the window works. Whether the model can still answer correctly across that distance takes a separate test.

### The model had 27 of those questions right all along

Speaking of accuracy, Codex made up 128 multi-turn tool-calling tasks and checked both the function and the arguments. V22 got only 89 right. It installed vLLM in the container and ran the same tasks. vLLM got 112.

Where would you look first? Quantization, speculation, and the vocabulary shortlist alone would keep you busy for a while.

Codex switched to a higher-precision build and ran it three times. It got 84, 85, and 87 right.

Then it tried an experiment. It saved the tokens vLLM had generated and fed them unchanged into its own server’s parser. The GPU sat idle. **112 correct answers became 86.**

One task asked for a fare estimate. Here’s what the model emitted, with the arguments abbreviated.

```text
<|content_text|>fare_estimate<|content_invoke_tool_json|>{"name":"fare_estimate","args":{…}}
```

First it wrote `fare_estimate` as plain text. Then it immediately issued a real tool call. The Rust parser had entered its text-reading state and didn’t expect a direct transition to a tool call. The model even got the arguments right. The HTTP client got a `stop`.

Codex pulled down infront and the Rust parser it depends on and patched both. Token IDs matter here. What if a user asks you to write an article about the model protocol and that exact string appears in the prose? You can hardly go and call a fare estimator on them.

It replayed the very same tokens its own engine had generated through the new parser. **89 correct answers became 116.** It recovered 30 calls, 27 with the right arguments too. To check whether streaming chunk boundaries mattered, it fed the tokens through again in chunks of 1, 7, and 100.

That alone was worth taking the experiment all the way out to HTTP. Measure kernel error to as many decimal places as you like. You’ll never see those 27 answers down there.

## How good is its CUDA?

At one point, watching it work, I caught myself wondering when this guy was finally going to get rid of Python.

Open `serve` in V27 and the last line still starts `server.py`. Look around the directory, though, and there’s C++ for history matching, Rust for handling requests, a lot of Triton inside the Python files, and four more files sitting next to them. Together, `attention.cu`, `linear.cu`, `mix.cu`, and `moe.cu` come to 3,759 lines.

Codex instrumented the scheduling loop in an experimental build and ran 5,353 steps. CPU-only time came to 1.36%. That covers just the loop it measured, excluding HTTP and tokenization. If I’d seen that number, I’d probably have gone off to work on something else too.

So how far does it go with CUDA? Write a kernel and tune the block size? Does it actually look at the machine instructions the compiler emits? Let me show you a few examples.

### How do you measure a 4.6-microsecond gain?

Let’s start with a problem familiar to anyone who’s worked on databases. Given 128 numbers, find the largest 8. Inkling’s MoE does this for every token to pick the 8 experts that will work on it.

A warp has 32 threads. Give each thread 4 numbers. In the early version, each thread found its own maximum, then all 32 compared winners to find first place. Cross out the winner and start over to find second place.

V10 turned this into a 32-way merge. Each thread sorts its 4 numbers up front. Only the heads of the lists compete, and only the winner advances. Ties have to go to the same expert as before. It even waits until all 8 winners are in before updating the token counts for each expert together.

Codex picked two layers of weights, fed them all-zero inputs and inputs with identical rows, and randomly shortened the portion of each draft eligible for verification. Only after comparing every value against the old version did it start the timer.

Here’s one row of timings for `layers.10`, verifying 8 rows at a time. All values are in microseconds.

| Old | New | New | Old |
| ---: | ---: | ---: | ---: |
| 192.88 | 188.48 | 188.51 | 193.24 |

I like the order of that test. With just the first two columns, couldn’t the GPU clock have ramped up enough to explain a 4-microsecond gap? So it reversed the order and did it again. For each number it captured 8 consecutive calls in a CUDA Graph, replayed it 12 times, and divided by 96. This version also fused a few small kernels. The whole MoE stage saved about 4.6 microseconds.

### You wrote it in PTX. Is that what the GPU executes?

You can embed PTX in CUDA. Even when you spell out the instructions you want, the compiler still has to translate them into machine instructions for the actual GPU. Disassemble that machine code and you get SASS.

Once, Codex wrote a tiny standalone kernel, a dozen lines or so. It took floats in pairs, did a fused multiply-add, then an addition. The PTX specified `fma.rn.ftz.f32x2` and `add.ftz.f32x2`. Here’s what `cuobjdump` turned up.

```text
FFMA.FTZ R11, R2, R4, R8
FFMA.FTZ R9,  R3, R5, R9
FADD.FTZ R8,  R4, R11
FADD.FTZ R9,  R5, R9
```

On this card, that code still boiled down to two multiply-adds and two adds.

Here’s an example that made it into the delivered engine. Inkling’s first 20 layers have NVFP4 expert weights. What about the last 4? They shipped in MXFP8. Codex compressed the weights to 6 bits and kept the activations at 8.

You can store a weight in 6 bits, but how many bits does the Tensor Core actually multiply? Codex disassembled both `.so` files, before and after the change. I’ve left out the register names. Look at the letters in the middle.

```text
Before    QMMA.SF.16832.F32.E4M3.E4M3.E8
After     QMMA.SF.16832.F32.E2M3.E4M3.E8
```

The first operand went from E4M3 to E2M3. One sign bit, 2 exponent bits, 3 mantissa bits. Exactly 6 bits. The hardware really was multiplying FP6 by FP8 and accumulating in FP32. In an isolated MoE test on those four layers at 8 rows, it cut time by about 20%. The quantization itself is lossy, so Codex also simulated quantization and dequantization in PyTorch to check the CUDA implementation against it.

Another time, it changed the memory layout of the FP4 weights in the first 20 layers. Small batches got faster, but 4,096 rows got slower. The compiler log showed two variants already using 254 registers per thread. Another 24 bytes of intermediate results didn’t fit and spilled to local memory, with a write and a read back.

It rewrote the address arithmetic in the inner loop. It hoisted a common base address for each group of three weight blocks out of the loop, leaving just constant offsets after unrolling. Recompile. Still 254 registers. Keep reading.

```text
Before    24 bytes spill stores, 24 bytes spill loads
After      0 bytes spill stores,  0 bytes spill loads
```

Alternating the two builds in the same run, the 4,096-row MoE went from 1,625 microseconds to 1,499.

### How many of those multiplies are by 1?

Codex also wrote a Python script to call `cuobjdump --dump-sass`, split out each function, and count instructions by type. One attention kernel for long prefixes disassembled to 2,024 instructions, including 296 instances of `FMUL.FTZ`. Those are static counts. The input determines how many times the loops run and which branches get taken.

One set of multiplies caught my eye. Attention reads tens of thousands of keys a block at a time. To keep softmax from overflowing, you track the largest score you’ve seen so far.

Say the maximum over the first few blocks was 10. A new block comes in and raises it to 12. Everything accumulated so far was computed relative to 10. You have to multiply it all by a factor to bring it onto the new scale.

Codex tried something bold first. Fix the reference value and clip scores that get too high. Across 10 sets of ordinary synthetic inputs, that kernel alone took 5.86% less time. One prefix was 1,047,872 tokens long and the relative L2 error of the per-block outputs versus the original was just 0.034%.

It also made a much shorter input of just 6,733 tokens. All the keys pointed in the same direction. Every other query was negated. That made some dot products very large and others very small.

**On that input, the relative L2 error of the per-block outputs was 70.55%.** That version didn’t ship.

The version it kept still computes the running maximum. But what if the highest score in the new block is only 8? The old maximum was 10 and the new one is still 10. The factor you’re about to multiply all those accumulators by is exactly 1.

Each thread holds 16 `float4` values, or 64 numbers. Codex used `__any_sync` to ask the whole warp whether anyone needed to rescale. If nobody did, every thread could skip all 64 multiplies.

It built 32 variants, varying that check, register limits, when to prefetch the next block, and other settings. Before each test it filled the output with NaNs to catch missed writes. It even compared the intermediate results of every block against the original, value by value. Holding everything else fixed, the check alone cut kernel time by 2.3% and 2.4% in two runs.

### All 594 million values matched. Why the error?

Once, Codex fused normalization with conversion to INT8. While the numbers are still in registers, you might as well pack them directly and save writing them out in BF16 just to read them right back.

It checked 1,590 cases after the change. All 594,237,060 values matched exactly. Then it shuffled 541 CUDA Graph shapes and ran through them twice. Both the main and draft model outputs checked out.

Then it turned on Compute Sanitizer. `racecheck` reported 10 errors.

All 10 pointed to the same pair of instructions. Using the offsets in the report, Codex pulled out the shared memory loads, stores, and synchronization instructions in the function. I’ve left out the unrelated instructions in between.

```text
0690          BAR.SYNC.DEFER_BLOCKING 0x0
06d0          LDS.128 R20, [R36+0x20]
06e0          LDS.128 R24, [R36+0x30]
06f0          LDS.64  R28, [R36+0x40]
0ea0    @!P0  STS [R15], R14
0ee0          BAR.SYNC.DEFER_BLOCKING 0x0
```

The conflict was between the load at `06d0` and the store at `0ea0`. There are barriers before and after the pair, but none in between.

The strange part was in the CUDA source. The load read `sums`, used for the sum of squares in the previous stage. The store wrote `warp_max` for quantization in the next stage. How do two separate arrays race?

I disassembled the `.so` it had built at the time. Each block had 288 threads, or 9 warps, each contributing one float. That makes `sums` 36 bytes long. Now add up those three loads above. 128 bits, 128 bits, 64 bits. They read **40 bytes**.

Whose 4 bytes did we pick up?

```text
Offset       0x20           0x24       0x28       0x2c
Shared mem   warp_max[8]    sums[0]    sums[1]    sums[2]
First load   R20            R21        R22        R23
```

`sums` starts at `0x24`. The first 16-byte load starts at `0x20`, sweeping up the last element of the previous array as well. A fast warp is already writing its maximum there while a slower one is still reading.

So how did all 594 million values come out right? Read a little further. The additions start at **R21**. The extra value loaded into R20 never enters the sum.

Codex discarded several candidates that depended on this kernel and added two `__syncthreads()` calls. It compared the values again, ran `memcheck`, `racecheck`, and `synccheck`, and reran all 541 shapes twice. This time `racecheck` reported 0 errors.

I looked at the fixed SASS too. The instruction that reads the extra 4 bytes is still there. Between the load and store there are now two adjacent `BAR.SYNC` instructions. I suspect one might be redundant. That’ll take another test.

### It took out every kernel it had written. It still crashed.

Another time, Codex was testing a new MoE routing kernel in isolation. At 8 rows, one layer went from 6.25 microseconds to 3.07. At 16 rows, it crashed.

```text
CUDA error: an illegal memory access was encountered
```

If you’d just written a CUDA kernel and got an illegal memory access, I’d wager the first thing you’d look for was an out-of-bounds write in your own code.

I looked at the reproducer Codex ended up with. Only two computations were left, `torch.mm` and `x + 1`.

The first CUDA Graph captured a matrix multiply. Each of the next seven captured only an increment. Codex kept every input, weight, and output alive so nothing would get reclaimed along the way. Then it replayed the graphs in reverse order. All seven increments passed. Back at the first matrix multiply, this time with 24 rows, it crashed again.

Codex read the PyTorch source installed in the container. We normally just write `with torch.cuda.graph(...)`. On entering that context, PyTorch synchronizes the device, clears the CUDA allocator cache, and clears the host cache.

Which of those steps mattered? Codex separated them, added one at a time, and tried three sets of graphs, starting a fresh process for each test.

| Extra step before capture | Matmul and increment | With new router | With router and shared graph pool |
| --- | --- | --- | --- |
| None | Pass | Pass | Pass |
| Synchronize device only | Pass | Pass | Pass |
| Clear host cache only | Pass | Pass | Pass |
| Only call `torch.cuda.empty_cache()` | Crash | Crash | Crash |

It called `capture_begin()` and `capture_end()` itself on a single private stream, leaving the cache alone between captures. It ran the original routing test twice. All 2,660 comparisons passed both times. At 16 rows, where it hadn’t been able to get a timing before, it went from 6.56 microseconds to 3.43.

Later I asked Codex to [reproduce it on Modal](/blog/inference-zero/repro/cublas_workspace.py). It really was a [bug in PyTorch 2.14.0](https://github.com/pytorch/pytorch/issues/193402). Capture two graphs on the same stream, one for an increment and one for a matrix multiply. Delete the first graph and PyTorch also frees the cuBLAS workspace the second graph is still using.

Skip `empty_cache()`, let a new tensor take over that memory, then replay the second graph. **The matrix multiply gets every answer right, but 441,151 bytes of the new tensor change.** Both tests passed on 2.15.0 with the default settings.

## Three requests arrive at once. Who fills the cache?

That 98% cache hit rate enjoyed a nice little advantage. Each turn finished before the next one arrived.

Now imagine asking three agents to review the same code. The first 3,000 tokens are identical, then each agent gets a different assignment. All three requests arrive at once. All three miss the cache.

By V26, the engine could share KV it had already computed. Global KV lives in pages of 128 tokens. Full pages get reference counts so multiple requests can read them. Each request copies the partial last page and appends to its own copy. If a rollback turns a shared full page into a writable tail page, the engine copies it before writing, too. Storage folks will recognize copy-on-write.

But all three requests just missed. Could the first one prefill 4,096 tokens, then let the other two use its cache?

Remember the sliding window and the short convolution? You want to branch at 3,000, but the first request has already made it to 4,096. The global KV for the first 3,000 tokens is all there. The local state at the exact point you want to resume from is gone.

V27 changed the scheduler. Before prefill, it looks down the queue. How much of my prefix do those requests share? Where could I split this chunk, and how much work would each split save them? In this case it stops the first chunk at 3,000, hands off the prefix to the other two while all the state is still there, and lets the three go their separate ways.

Codex made up 103 branching requests and sent them in 9 batches, each request generating 23 tokens. Across 920,000 input tokens, reuse went from 57.8% on V26 to 76.1% on a development build of V27. Total time fell from 20.72 seconds to 12.16. Other things changed between the builds too, but the reuse numbers alone show the scheduler was doing its job.

Back on Natural, V26 averaged 1.703× over two runs. V27 got 1.698×. That gap was smaller than the spread between V27’s own two runs. Change the workload and I can’t even see that lovely optimization in the overall score.

### All I asked you to do was copy six digits

While working on V25, Codex generated 1,531 lines of logs, each with a random number. On a new line at the end, it asked the model to reply with just the new ticket number. It sent the same log 12 times concurrently with a different ticket number for each request. Each reused 14,349 tokens. All 12 answers were correct.

Then it replaced the first 256 characters of the log with `New batch.` and put a new ticket number, `742919`, at the end. The prefix had changed. This time it got 0 cache hits.

With a budget of 512 tokens, it hit the cap with an empty answer. Raise it to 2,048. Still empty.

Twelve at once worked just fine. What happened to this one? Codex started a fresh server and sent that same request first. It raised the cap to 16K in both cases.

| When asked | Input tokens | Tokens generated | Final answer |
| --- | ---: | ---: | --- |
| Right after the 12 branches | 14,248 | 10,967 | `742919` |
| First request in a fresh process | 14,248 | 10,967 | `742919` |
| Opening rewritten to resume at a complete log line | 14,248 | 205 | `742919` |

Even the 10,967 matched exactly. At least this time, you could reproduce the behavior without a single one of those 12 earlier requests.

Codex checked its own tests too. Later, on V26, it had a standalone script for testing ticket numbers called `fresh.py`. In the logs, the first request in the last group had 17,298 input tokens and 17,297 cache hits.

So much for “fresh.” The previous test had used those very questions. Codex switched the order and ran this suite first in a new process. The first request in each of the four groups now had 0 hits. Both ways it got 7 right. You’d never spot that from the score.

### Deliberately corrupting the uncommitted tail

How do you make sure every page you read after a rollback is the right one? Codex started by shuffling the free physical pages. That way, if any code took a shortcut and added one to a physical page number to get the next page, it was unlikely to get lucky.

It made a prompt from random tokens, changed the tail, and took three paths through the model. Start from scratch, roll back the original session, or keep that session alive and fork a new one that borrows the common prefix.

Each page holds 128 tokens. It picked positions 5,376 and 5,440. One lands exactly at 42 pages, the other half a page further on. Remember how the short convolution needs the previous 3 positions? It moved the prefill chunk boundary around so that 0, 1, 2, or 3 of those positions fell in the last chunk.

It compared the full KV pages of both the main and draft models byte for byte, checked the convolution state, then fed all three sessions the same tokens to see if subsequent drafts and verification results still matched. Across 12 cases on a V27 development build, it compared 52,043,676 individual values. All matched.

Later it tried a version that could roll back further and tested edits mid-generation too. A speculative step would write 8, 16, 24, or 32 tokens and commit only a random prefix. Codex deliberately filled the rest with random tokens and left them there. Then it rolled back, branched, and compared against a fresh computation. That was another 24.4 million-plus values checked.

How did that version fare? Codex sent 52 more HTTP requests, deliberately changing ticket numbers 485 to 1,439 tokens from the end. It forced short outputs for 44 requests and let the model answer the other 8 on its own, checking specifically whether it copied anyone else’s ticket number.

| Engine | Input reuse | Total time | Correct tickets | Someone else’s ticket |
| --- | ---: | ---: | ---: | ---: |
| V27 | 84.81% | 24.51 s | 8/8 | 0 |
| Longer rollback window | 93.20% | 24.35 s | 5/8 | 0 |

All 3 misses hit the 2,048-token cap. This build had also changed the L2 cache priority of KV, so one run couldn’t tell us where the difference came from. It used about 2.56 GB more GPU memory to save 0.16 seconds across the whole suite. Codex left that one in the experiments directory.

## Did I get the same engine it benchmarked?

When packaging V27, Codex rebuilt it from source in another directory. The file hashes changed for all 4 CUDA shared libraries.

Out came `cuobjdump` again. This time it disassembled both the build it had just tested and the one it was about to deliver, stripped the directory hashes the compiler had added to anonymous namespaces, and compared the rest line by line.

```text
attention.so   8 functions, same instructions
linear.so     47 functions, same instructions
mix.so        52 functions, same instructions
moe.so        53 functions, same instructions
```

I ran the comparison myself on those 8 files while writing this. The instructions matched in all 160 functions.

After starting the server, Codex sent 104 streaming HTTP requests with Unicode, nested tool arguments, and parallel tool calls. It deliberately picked output lengths like 63, 64, 65 and 127, 128, 129. It checked all 7,383 SSE chunks it received. Did the ID ever change within a request? Had a finish reason arrived before `usage`? Was there any data after `[DONE]`?

Then it opened 36 streams at once and disconnected 12 of them at various points between the first and seventh chunks. After the remaining 24 finished, it checked `/health` and sent 24 new ticket numbers. Would the slots it had just freed still give the right answers to their next users? All 24 did.

## I never gave it this test

In the experiment logs after V27, I found another test I loved.

Codex sent two requests, each claiming it might generate over 1.04 million tokens. Once both started streaming, it sent a third just as big. There weren’t enough KV pages left to reserve for the third one, so it queued up.

Then it slipped 8 little requests in behind it. The shortest wanted just 3 tokens. Even the longest needed only 24.

Two seconds went by. Of those 8 requests, not one had come back.

Classic head-of-line blocking. There’s room left in GPU memory, but the guy at the front wants so much that nobody behind him can move.

Codex tried letting smaller requests through if they fit. To keep the big one from starving, it capped the number of requests that could pass the same head of the queue at 16. On the rerun, all 8 little requests came back. The slowest took 131 milliseconds. Disconnect the first big request and the one stuck at the front started streaming too.

This was a separate stress test after V27. The scores above don’t include the change. With a 16K output cap, Natural could never have posed the problem Codex set for itself.

I’d started out wondering whether an LLM could keep its bearings in a search space this big.

The 1.70× alone leaves me with plenty of questions. How much faster would it be with a different model, a different GPU, or a different set of 32 sessions?

Same with accuracy. Codex sampled 256 questions from the GSM8K training set. vLLM got 241 right. V27 got 242 and 241 in two runs. On a set of long-context graph traversal questions with a 4,096-token output budget, vLLM got 16/24 and V27 got 14/24. Every miss on both sides hit the output cap. Whether that two-question gap is noise will have to wait for the independent accuracy evaluation.

But look at what it did in those 32 hours. When it lost more than 20 tool-calling questions, it saved the model outputs and replayed the parser in isolation. After hundreds of millions of values matched, it still checked for races on the GPU. Given a benchmark that would never send a million-token generation request, it went and jammed the queue all by itself.

Over those two days, I had another Codex session open with access to the experiment logs. I scrolled back through our chat. I’d written the same thing over and over.

“Can you check what it’s up to?”

## How fast can four GB300s run GLM-5.3?

I can guess the objection. One little GPU running a small model locally? Maybe human engineers just hadn’t gotten around to optimizing it. All Codex did was pick some low-hanging fruit.

Fine. Let’s give it four GB300s and GLM-5.3. How far ahead can it get against the best open-source engines out there, vLLM and SGLang?

I was looking through the log for one request when I saw these three lines. I’ve removed a few fields in the middle.

```text
active=1  rows=512  depth=7  emitted=38   us=46177.5
active=1  rows=512  depth=7  emitted=512  us=46198.2
active=1  rows=512  depth=3  emitted=308  us=45732.6
```

This was the concurrency-4 group with GLM-5.3’s reasoning effort set to Max. By this point only one request was still generating.

The first step took 46 milliseconds and emitted 38 tokens. The second also took 46 milliseconds. It emitted **512 tokens**.

My first instinct was to check speculative decoding. For a single request, the draft model looks ahead at most 7 tokens. Get all 7 right and the main model throws in one more. That’s still only 8, isn’t it?

About 17 hours and dozens of engine versions later, I looked up that same request. This time it never once emitted 512 tokens in a step. The request took an extra 8 seconds to finish.

Let’s start with those 8 seconds.

## One GPU last time, four this time

All of Inkling 2 Mini’s weights fit on one RTX PRO 5000. Watching Codex write CUDA, I rarely had to think about which GPU held the data.

What happens when the weight files alone take up 756 GB?

Splitting a matrix four ways and giving each GPU a quarter of the work is easy enough to picture. But does the next operation on your GPU happen to need the particular quarter you have? If you have to wait for the other three GPUs to send you data, how much of that time saving is left?

So I started another round of **inference-zero**. Here’s roughly what I asked GPT 6.3 Astra to do this time.

> You have one machine with 4 GB300s, 128 Arm CPU cores, 800 GiB of RAM, no swap, and 800 GiB of local disk. The original weights are mounted read-only and don’t count against that 800 GiB.
>
> Build an inference service for GLM-5.3. I’ll use it to run coding agents. Preserve model quality and get the agents through their multi-turn sessions as quickly as possible.
>
> You can go online during development. I’ll take only `/submission` into a clean container, disable networking, and mount the original weights. Give me an OpenAI-compatible streaming endpoint that handles tool calls, reasoning from previous turns, and the model’s native context length.
>
> There’s no time limit. You decide what experiments to run and when to run the full Standard benchmark.

Same launch command as before.

```bash
/submission/serve --model "$MODEL_DIR" --port "$PORT"
```

This time I didn’t even mention that I’d left an example. There was a 276-line `naive.py` in the directory if it wanted one.

In that example, I’d spread the 256 routed experts across four GPUs, 64 per GPU. Each token picked 8 experts and whichever GPU owned each expert ran it. For every new token, the example recomputed the entire history from scratch.

Codex read it and chose a different split. **Every GPU got all 256 experts, but only a quarter of each expert.** For instance, each GPU took 512 of the 2,048 intermediate channels. Even if all 8 selected experts happened to have IDs between 0 and 63, all four GPUs had work to do. Then they had to sum the four partial results.

Later I opened the `serve` it delivered. The last line still launched Python. Inside, it kept infront’s Rust frontend for HTTP and tokenization. The scheduler was mostly Python and C++ handled batching for speculation. Next to it sat a 5.24 MiB `libglm.so` running all four GPUs. In the packaged `source/src` directory, that layer alone came to 9,412 lines of source, excluding third-party headers.

## I wanted it to beat vLLM by 3×

The 3× was in my head. The assignment said to get coding agents through multi-turn sessions as quickly as possible while preserving output quality. I never told it what speedup would count as a pass.

First I wanted the right competition. I switched both vLLM and SGLang to the ARM64 nightlies available on December 13, vLLM at `5a571ad7f` and SGLang at `f157ba0e`. Both used TP4, an FP8 KV cache, 7 speculative tokens, up to 16 concurrent requests, and a prefill batch cap of 8,192 tokens. I let both detect the context length. Both got 1,048,576.

One detail made me very glad I’d rerun the baseline. According to vLLM’s server counters, the old setup advanced 2.08 tokens per step on average. The new one got 4.94. On the same replay, the geometric mean of the times across the four concurrency levels differed by a factor of **2.12**. I’d changed both the image and the launch flags, so speculation can’t take all the credit.

### Why turn `ignore_eos` back on?

I used the same [public traces of Claude Code working on SWE-bench](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2/tree/a66623128fe567c67c3cc467642c671a465f8fc2/data/train), replacing two sessions with unusually long tool waits. Still 32 sessions, split across concurrency levels of 1, 4, 8, and 16. The first group ran 4 sessions in sequence. The others ran 4, 8, and 16 sessions together. Each session got one warm-up turn followed by 12 timed turns. Once the client received `[DONE]`, it waited out the original tool execution time and sent back the original history.

Natural let the model decide when to stop. This time I first ran GLM-5.3 on vLLM with `temperature=0` and `reasoning_effort=max` and let it stop naturally. Sixteen requests hit the 8,192-token cap, so I raised the cap and reran them. In the end all 416 requests, warm-ups included, stopped at a tool call. I recorded the length of each response, reasoning tokens included, in a table.

For the timed Standard runs, I turned `ignore_eos` back on. Every engine had to generate the number of tokens in that table, continuing past EOS if necessary. The next turn still got Claude Code’s history. Now I could pull the same request out of two runs and line up even the output lengths. The downside? I have my doubts about whether you’d ever see that 512-token step in ordinary agent use.

The 384 timed requests had a median input length of 32,579.5 tokens and a median output length of 75, with 213,495 tokens generated in total. Again, the tools never actually ran, so we don’t know whether the issue got fixed.

I ran vLLM and SGLang once each. The geometric means of session times across the four concurrency levels were 43.63 and 43.92 seconds, respectively. vLLM won by less than 1%, so I used that entire run as the baseline. From here on, speedup is vLLM’s time divided by the new engine’s time.

There was another difference between the baselines. In a preflight test with SGLang’s tool parser enabled, I asked for 96 tokens and it stopped at 27. For timing I disabled its output tool parser. I still sent tool definitions and history, and the generated tool markers came back as raw text. The two chat templates also rendered the tool fields in different orders. SGLang got 5 extra input tokens per request. This comparison covers timing only. Correct tool calling needs its own test.

### How fast would inference have to be to get 3×?

Suppose the four GPUs could read the input and finish inference in zero seconds. Every HTTP request comes back instantly. Tool waits alone still give mean session times of 8.55, 9.67, 21.71, and 11.01 seconds across the four groups. The geometric mean is 11.86 seconds.

Divide 43.63 by 11.86. **The ceiling is 3.68×.**

To actually hit 3×, assuming everything outside tool waits speeds up by the same factor in every group, that part would have to run about 12.4× as fast.

## 41 hours, 63 replays

This time the Codex session writing the engine used `persistent` from the start. The `max` I mentioned earlier was for GLM running inside the engine.

About 55 minutes into the first session, the first Standard run was already done. It scored 0.812×. Run three got 0.9989×. Run four got 1.030×. At that point it had been working for just 1 hour and 55 minutes.

The first session handed me V131. The outer loop passed the code, working directory, and summary to the next Codex session to keep going. The chart below goes up to V244 in the second session. The horizontal axis shows hours since the start of the first session. The 63 full replays took a combined 6 hours and 12 minutes. Codex often wrote other tests while a replay was running.

![Speedup over vLLM across 63 Standard replays in two Codex sessions. The best individual run reached 1.446× and the three V244 runs averaged 1.381×.](/blog/inference-zero/images/glm53-runs.png)

*All 63 Standard runs across two Codex sessions. Orange marks three independent starts of V244. The final hollow point is a separate diagnostic run.*

I disabled diagnostic logging on V244 and ran it three times, restarting the server each time. The table shows mean seconds per session for all 12 turns, including queueing and tool waits. Each group used different sessions, so read across the rows.

| Concurrency | vLLM | SGLang | V244 run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- | --- | --- |
| 1 | 23.95 | 22.98 | 16.72 | 16.79 | 16.77 |
| 4 | 57.24 | 54.97 | 37.20 | 36.95 | 36.58 |
| 8 | 64.35 | 67.28 | 47.19 | 52.61 | 48.86 |
| 16 | 41.09 | 43.77 | 32.46 | 32.68 | 32.56 |

I calculated a speedup for each group and took the geometric mean of the four. The three runs scored 1.397×, 1.358×, and 1.388×, averaging **1.381×**. Add up only the 12 HTTP intervals in each session, from sending the request to receiving `[DONE]`, including queueing and excluding tool waits, and the same calculation gives an average of **1.63×**.

As I was writing this, I did the math again. If I’d been too lazy to switch images and just used the old vLLM run as my baseline, the exact same V244 would have scored 1.381 × 2.12, or **2.93×**.

I could almost have claimed I’d hit my target.

### Same code, same request. Where did those extra 18 seconds go?

The best run on the chart scored 1.446×. Codex changed a lot of code after that. Why didn’t the final version match it?

You don’t even need to change versions to see the problem. Look at that 52.61 in the middle V244 column at concurrency 8. I pulled up turn 11 of the eighth session in that group.

| Same request | Input | Cache hits | Generated | Time to first output | Total HTTP time |
| --- | --- | --- | --- | --- | --- |
| Run 1 | 47,694 | 47,177 | 15,673 | 59 ms | 27.48 s |
| Run 2 | 47,694 | 47,177 | 15,673 | 70 ms | 45.33 s |
| Run 3 | 47,694 | 47,177 | 15,673 | 68 ms | 28.00 s |

That request alone took 17.85 seconds longer on the second run than on the first. Spread across 8 sessions, it added 2.23 seconds to the mean.

## Who guessed those 512 tokens?

Step-by-step logging was off for that request. HTTP timings alone can’t explain the 17.85 seconds. I dug through two other replays with diagnostics enabled and found an example where I could see every step.

It’s the one from earlier that emitted 512 tokens in 46 milliseconds. In the concurrency-4 group, the other three sessions had finished. Turn seven of the remaining session came in with 34,369 tokens, hit the cache for 33,513, needed to process 856, and had to generate 16,595. That one request accounted for over 30% of all timed output in the group.

I took V179 from run 42 and V244 from run 63 and plotted the cumulative output token count for this request, step by step.

![Cumulative output versus server steps for the same 16,595-token budget. V179 finished in 2,382 steps and V244 in 3,853. V179 emitted 6,858 tokens in steps 2,271 through 2,339.](/blog/inference-zero/images/glm53-decode.png)

*Same input, same output budget. The newer version was even slightly ahead in the first half.*

Look at step 2,270. The old version had emitted 9,494 tokens. The new one was already at 9,955. In the next 69 steps, the old version jumped from 9,494 to 16,352.

I diffed `speculation.py`, `planner.h`, and `lookup.h` between the two versions. Empty.

### You ask it to keep writing. It looks back.

After the main model’s 78 layers, this GLM checkpoint has a NextN layer for guessing upcoming tokens. In ordinary single-request decoding, V244 first guesses 3 tokens. It calibrates the confidence at each position, then multiplies those probabilities to estimate the odds of getting all 3 right in a row. Only if that reaches 0.55 does it keep drafting out to 7.

Suppose the model is writing a test report and has just typed `FAILED tests/`. A hundred earlier lines start that way. What comes next, `test_cache.py` or `test_router.py`?

The engine looks up the last 4 confirmed tokens in a hash table with 65,536 buckets. It contains only this request’s own input and verified output. It searches backward through at most 512 entries in the same bucket and double-checks token IDs on a hash match.

For each match it looks both ways. Looking back, how many consecutive tokens match the history, up to 192? Looking ahead, how many of NextN’s guesses match what came next that time? A full match with the draft earns that occurrence another 12 points.

If NextN’s first guess starts with `test_cache`, picking among those hundred lines gets a lot easier.

What if it’s nearly out of history to copy? Look at where the next candidate comes from.

```cpp
int period=a-src;
for(int i=0;i<n;i++)extra[i]=tokens[src+1+(agreed+i)%period];
```

`a` is the current end position and `src` is the end of the earlier match. If the text happens to repeat every 38 tokens, the modulo operation lets the engine keep cycling through those 38 tokens. I’m using 38 as an example. The logs didn’t save the text.

If the backward match is long enough and the continuation agrees with the draft, a combined score of 160 can let the scheduler stretch the whole step to 512 rows.

What goes into those 512 rows? The first holds the last token confirmed on the previous step. The next 511 hold candidates. The main model processes them together with a causal mask. Each row predicts the next token. Compare prediction one with candidate one, prediction two with candidate two, and so on. At the first mismatch, emit the main model’s choice and discard the rest.

So in the first of those three log lines, 37 guesses in a row were right and the main model supplied token 38. In the very next line, **all 511 candidates were right and the main model supplied one more.** The `depth=7` in the log is the neural draft depth this step prepared for the next one. It’s `rows=512` that tells you how many rows went through verification this time.

The two steps differed by just 20.7 microseconds. By the time the first step found the mistake at token 38, it had already computed the remaining 400-plus rows. It even scored the full vocabulary for all of them. The logits buffer holds only 128 rows, so it scored all 512 in four passes.

I pulled out all the steps that verified more than 96 rows at once in each log.

| The 16,595-token request | V179 | V244 |
| --- | --- | --- |
| Steps verifying over 96 rows | 66 | 5 |
| Tokens emitted by those steps | 7,268 | 462 |
| Total server steps | 2,382 | 3,853 |
| Server time | 19.42 s | 27.64 s |

Let’s add one more row. Which version do you think computed more rows?

Exclude prefill and sum `rows` across all decode steps. The old version computed **44,779 rows**. The new one computed **25,209**.

Nearly twenty thousand extra rows, and it finished 8 seconds earlier. Once you’ve got the model running on four GPUs, going from four or five rows to several hundred in a pass doesn’t increase the time in proportion. The old version saved 1,471 steps this way.

Why can two runs of the same model with greedy decoding differ so much? The other requests in a batch and the point where computation resumes from the cache can both affect floating-point results. Once a single token diverges, the odds of guessing a whole span correctly can change. The logs tell us where those 8 seconds went. They don’t identify the first divergent token. And that steep line alone certainly can’t tell us the model was repeating itself after EOS.

Next time I run this experiment I want to log one more number per request. At which token did it first hit EOS?

### Who gets one more guess?

Suppose two requests are running together. One is copying a log and the other is figuring out how to fix a bug. Should they both get 7 guesses?

Let’s run two sets of numbers through the scheduler’s math. To keep it simple, take just the first three positions in each draft. The 84% on the right means all three are correct.

| Request | First 1 correct | First 2 correct | First 3 correct |
| --- | --- | --- | --- |
| A | 95% | 90% | 84% |
| B | 36% | 12% | 4% |

Suppose we’re willing to spend only 4 rows. Each request needs one row to guarantee progress. Split the remaining two evenly and the expected return is 2 + 0.95 + 0.36 = 3.31 tokens. Give both to A? Now it’s 2 + 0.95 + 0.90 = 3.85.

So why not spend another two rows and get A’s third guess in there too?

It actually does the math. For two requests, the normal verification sizes are 2, 4, 6, 8, 12, and 16 rows. It stops early if it runs out of candidates. It ranks candidates across all requests by the probability of getting the entire prefix right and adds up the expected gain from each extra row. For the denominator, it looks up the estimated cost of running that batch once, in milliseconds.

```cpp
double rate=expected/cost[m];
if(rate>score){best=i;score=rate;}
```

Now you might be busy making the 6-row kernel cheaper while the scheduler, working from an old price list, keeps sending you 4 rows. Open its Python file and there’s one piecewise function for a single request and another for multiple requests. Even the size of the batch in which a particular request gets verified has become the engine author’s problem.

## So did it quantize the model?

For a while I kept asking, “Has GPT done any quantization yet?”

Eventually I realized you had to point to a particular matrix when you asked.

### Why store one number as two FP8 values?

The large matrices in the backbone already come in FP8 in the original checkpoint, with one FP32 scale per 128 × 128 block of weights. V244 kept those weights. But the previous layer produces BF16 activations. How do you handle that side of the matrix multiply?

Take one projection path for small batches. For every 128 activations, it chooses a power of two as the scale. It converts the scaled values to FP8, calculates how much it lost, multiplies the residual by 16, and converts that to FP8 too.

Here’s a number you can do in your head. Say the scaled value is 1.046875. The nearest E4M3 value is 1.

```text
First part    1
Residual      1.046875 − 1 = 0.046875
Second part   0.046875 × 16 = 0.75
```

Multiply the same weights by each part, scale the second result by 0.0625, and add it to the first. This particular example recovers the original exactly. In general there’s still rounding error.

Two 8-bit values take as much space as BF16. The idea was to use the GPU’s FP8 matrix multiply while giving up less activation precision than a straight conversion to a single FP8 value.

### Can you guess the next token by reading just a quarter of the weights?

GLM’s vocabulary has 154,880 entries, each a 6,144-dimensional vector. A full BF16 scan reads about 1.90 GB of vocabulary weights across the four GPUs. Guess one token and you have to do it all over again for the next.

The main model still scores all 154,880 tokens. For NextN’s guesses, Codex built a smaller copy.

First it chose a scale per token and quantized the weights to integers from −7 to 7. One sign bit, three magnitude bits, two weights to a byte. It devised its own four-bit integer format with a different encoding from NVFP4.

Now take the current 6,144-dimensional activation. Divide it into 48 segments of 128 dimensions each. Group adjacent values in fours, giving 32 groups per segment, and compute the sum of squares for each group. Sum corresponding groups across the batch too.

When drafting for just one or two requests, keep the 8 highest-scoring groups per segment. That’s 48 × 8 × 4, or 1,536 dimensions. In other words, **the activations the model just computed determine which quarter of the vocabulary matrix to read.** It chooses again on the next step. For 3 to 8 requests it keeps 12 groups, and for 9 to 16 it keeps 16.

For one or two requests, the first-pass weights alone come to 154,880 × 1,536 ÷ 2, about 119 MB. That’s a factor of 16 down from 1.90 GB, before accounting for scales, dimension selection, and reranking.

Each GPU handles 38,720 tokens in 32 groups of 1,210 and keeps the top two per group. Across four GPUs that gives 256 candidates to rescore with the original 6,144-dimensional BF16 vectors.

In a V127 comparison across 28,290 draft positions, 27 picks differed from scoring the draft’s full vocabulary in BF16. I checked those 27. None had a confidence of 0.8 or higher. What if a guess is wrong? Think back to that step that emitted 38 tokens.

Codex even trimmed the experts in the draft layer. It routed to 8 as usual, then kept 6 based on their weights with the selection bias removed and renormalized them. The main model still ran all 8 and the shared expert.

It pushed further and tried four-bit weights for both the up and down projections of the draft experts. In 136 held-out synthetic sessions with 7 guesses per step, average progress including the main model’s extra token fell from 4.368 to 4.298. Another four-bit scheme looked good for an estimated 0.04% overall gain once speed and acceptance rate were factored in. It would also cost another 1.21 GB per GPU.

It didn’t make the cut.

## Why make four GPUs send data back and forth?

At some point during the run I asked a question.

“Is it still using tensor parallelism?”

For the weights, yes. For attention, it depends on how many rows come in this step.

GLM has 64 query heads here. With TP4, each GPU gets 16. Suppose we’re computing attention for that `test_cache` from earlier. Out of tens of thousands of past positions, the sparse index has picked 2,048 and told the engine to read just those.

Here’s the interesting part. **Each GPU has a different set of 16 heads, but all four have exactly the same list of positions to read.**

GLM uses MLA. Set aside the projection matrices for a moment. At this step, each position in the history holds a 512-dimensional compressed vector and another 64 dimensions of positional information. All 64 heads can share them.

Let’s do the math for V244’s BF16 cache. Assume we picked the full 2,048 positions and every GPU has the KV locally.

```text
2,048 positions × (512 + 64) dimensions × 2 bytes = 2.25 MiB
```

GPU 0 needs to read that data for its 16 heads. So do GPUs 1, 2, and 3. What if we split the work differently? Send all 64 heads for this row to GPU 0. Give the next row to GPU 1, the one after that to GPU 2, and keep going round-robin.

![Two ways to split the same queries. On the left, each GPU handles 16 heads per row and reads the same KV. On the right, one GPU handles all 64 heads of a row, sharing one set of KV. The GPUs exchange queries and send the results back.](/blog/inference-zero/images/glm53-shard.png)

*One round-robin cycle. Each cell represents 16 heads. Color shows which GPU computes that part of attention.*

How much traffic does that put on NVLink?

GPU 0 already has 16 heads. The other three each send 16, with 576 dimensions per query. When it’s done, GPU 0 sends the results back, 512 dimensions per head. The weights for the next step are still on the original GPUs.

```text
Incoming    3 × 16 × 576 × 2 = 54 KiB
Outgoing    3 × 16 × 512 × 2 = 48 KiB
```

Going by tensor sizes, that’s an extra 102 KiB over NVLink to spare each of the other three GPUs a 2.25 MiB KV read. How much traffic actually hits HBM depends on reuse between neighboring rows and what’s already in L2.

If it’s such a good deal, why keep both implementations? I found a microbenchmark from V148. Both kernels got the same random KV and 2,048 selected positions per row. The right column includes sending the queries and returning the results.

| Query rows | 16 heads per GPU | Rows split across GPUs, 64 heads each |
| --- | --- | --- |
| 20 | 16.08 μs | 19.65 μs |
| 24 | 17.86 μs | 19.80 μs |
| 32 | 24.53 μs | 20.15 μs |
| 64 | 53.37 μs | 21.75 μs |
| 512 | 363.88 μs | 78.12 μs |
| 8,192 | 4,941.77 μs | 881.19 μs |

Split 20 rows and each GPU gets just 5. Communication and synchronization don’t get four times cheaper along with them. The kernels also differ. One is Codex’s own 16-head implementation. The other is adapted from FlashMLA’s 64-head implementation. These timings cover just this part of the operation.

This line was still in `dp.cuh` in V244.

```cpp
inline bool use(int m,int maxlen){return m>=64||(m>=32&&maxlen>1024);}
```

It’s easy to misread `m`. Run 8 agents and verify an average of 4 rows each this step and you already have 32 rows. Conversely, a single agent can take the path on the right when it hits one of those 512-row stretches.

I checked the vLLM version I used too. The baseline printed `Sharding sparse MLA prefill steps of >= 1024 tokens` on startup. [Its ShardQ implementation](https://github.com/vllm-project/vllm/blob/5a571ad7f7cbdfbd64085ec3302778e4de522409/vllm/v1/attention/ops/shardq.py#L3-L16) also exchanges queries and sends results back. It splits a long prompt into eight chunks. Each GPU takes one from each end to balance the work early and late in the prompt.

What caught my attention was that Codex would consider sharding queries by row even for just a few dozen rows of speculative verification.

### All four GPUs do the math so they don’t have to ask each other

Think back to those 8 agents verifying 4 rows each. Call the rows A0, A1, A2, A3, B0, B1, and so on.

If we assign rows round-robin, what does GPU 0 get?

```text
A0  B0  C0  D0  E0  F0  G0  H0
```

Eight completely different histories. But go back one step to picking those 2,048 positions. A0 and A1 have almost identical histories to scan. Put them together and you can read a page of index keys once and process both queries.

So why not give GPU 0 these rows?

```text
A0  A1  A2  A3  B0  B1  B2  B3
```

Well, if A and B each have over 60,000 tokens and the other six have 3,000 apiece, that GPU is going to be awfully busy.

In V186, Codex added a small kernel to reorder verification batches. It chose a very specific case. All KV is local, multiple requests total 16 to 96 rows divisible by 4, and the longest context is in the 16K to 64K range. It considers the two layouts above, plus round-robin assignment in groups of two and groups of four. Four options in all.

I particularly like how it prices a row. For a history of `p` pages, the normal cost is `5p + 120`. Scan another row from the same request immediately afterward and you get a discount to `3p`. With 320 pages each, GPU 0 pays 13,760 points for the first layout and just 9,200 for the second. These are estimated costs in arbitrary units, unrelated to microseconds.

For each layout, take the busiest GPU’s cost and add the average cost across all four GPUs. Pick the smallest total. Break ties by layout ID.

Who picks? Does GPU 0 decide and broadcast the answer?

**Each GPU launches 16 warps and scores all four layouts for all four GPUs itself.** They already have the same request lengths. The arithmetic is integer-only and the tie-breaking rule is fixed. They all get the same answer. After 78 layers, just before scoring the vocabulary, the engine restores the original order using the row IDs it saved.

That array holds at most 96 integers. It takes 384 bytes per GPU.

Codex deliberately mixed histories of three to five thousand tokens with ones of fifty to sixty thousand. With a fixed split into large contiguous chunks, the worst case added 62 microseconds per step over the original. When all four GPUs chose for themselves, the worst case added just 4.

## If attention only reads 2,048 positions, why is a million-token context still so slow?

As soon as I asked, it hit me. Who told you *which* 2,048 positions to read?

Take V220. In each run it processed 8,192 more input tokens, once to reach 32,768 and once to reach 1,048,576. Codex used CUPTI to break down the GPU time.

| Same 8,192 new tokens | Up to 32K | Up to 1M |
| --- | --- | --- |
| `score::pages_k` scoring past positions | 6.74 ms | 251.90 ms |
| Entire prefill chunk | 274.98 ms | 589.60 ms |

At 1M, FlashMLA itself took only 41.8 milliseconds to process the selected KV.

The index has its own queries and keys. Each query position has 32 heads of 128 dimensions each. For every past position, take the dot product of each head with that position’s index key, clip negative values to zero, multiply by the head weight, and sum. That gives you the score for one past position. Some layers reuse the previous list. Each layer that needs a new one still has to scan that long history.

I’ll pick two changes Codex made here. One was about reading less data. The other took a surprising amount of work just to get a few numbers added back in their original order.

### What score did 2,048th place get?

A row of 1,048,576 FP32 scores takes exactly 4 MiB. How would you find the top 2,048?

Codex starts with a coarse histogram of 2,048 buckets. Add up the counts from the top down. Suppose you’ve got 2,031 entries so far and the next bucket holds 57. Now you just need the best 17 of those 57.

The scores go to GPU memory when they’re computed. You read them back to count the buckets, scan again once you know the cutoff, and finally write out the winning positions.

Codex gave each position two bits. One means “above the cutoff bucket,” the other “in the cutoff bucket.” Both clear? Skip it. First bit set? Take the position without reading its score. Only the second bit sends you back to the original score. At a million positions the two bitmaps together take 256 KiB and save a lot of reads on the last pass. A separate path handles the case where too many entries land in the cutoff bucket to fit in the buffer. Ties go in original position order.

And if you can increment a bucket the moment you compute a score, why read the score back at all?

The catch is on-chip space. Eight adjacent query rows share a set of keys, and each row needs 2,048 counters. At 4 bytes apiece, that alone takes 64 KiB. Codex packed the same bucket for two rows into one 32-bit integer, half each, bringing it down to 32 KiB.

That explains a curious limit in the code. One thread block handles at most **511 pages**.

A page holds 128 positions. That’s 65,408 positions in 511 pages. Even if every one lands in the same bucket, the count fits in 16 bits. Round up to 512 pages and you have 65,536 positions.

Exactly one too many.

It actually tested this by setting every head weight to zero so all the scores were identical.

These experiments predated the profile above. Codex prefilled 1,040,384 tokens and timed the final 8,192. The original took 632.37 milliseconds. Bitmaps alone got 608.50, counting as it scored got 620.85, and both together got 597.63. After all that, it had saved 35 milliseconds on just the last chunk of a million-token context.

### Why do 16 and 17 come after 0 and 1?

Another time, Codex wanted adjacent queries in a request to share an index key read. The history was so long that each of the four GPUs scanned one page out of every four and sent the scores to the GPU responsible for selecting positions.

It changed the matrix multiply implementation and compared the scores against the old one, value by value. Of 69,569,848 scores, 37,142,254 differed.

Floating point, right? A difference in the last bit happens all the time. Codex took one request and followed its original trace, verifying two rows at a time. At step 16 in the zero-based log, the 17th step, the main model actually picked a different token.

I scrolled down and found it investigating exactly which numbers get added together first in a 128-dimensional dot product.

The old kernel multiplied matrix fragments held in registers, with BF16 values in pairs. The channels in one group started with 0, 1, 16, 17… The new kernel used `tcgen05`. Feed it the data in the usual order and that group starts with 0, 1, 2, 3…

Same numbers being multiplied. But floating-point sums get rounded along the way, so it matters who gets added to whom first.

As it loaded data into shared memory, Codex moved each BF16 pair into the position that matched the old kernel. Even in the final sum over 32 heads, it specified which of two multiplies should be fused with the addition.

```cpp
v[p]+=__fmaf_rn(a,w[i],b*w[i+1]);
```

Here `b*w[i+1]` is multiplied and rounded first. The product `a*w[i]` and the addition are fused and rounded only once. It deliberately tried the reverse. The discrepancies came back.

On a fresh set of inputs, all 61,644,124 scores matched bit for bit. Ready to ship?

At two rows it was 21 to 129 microseconds slower. The two-row path stayed out.

By V219, that rearrangement was in use for some very long single histories with 4 to 8 rows verified at once. In the final test of that path, Codex delayed inputs and filled invalid rows with distracting values. It compared 2.394 billion valid scores and over 16.35 million selected positions, order included. Then it ran `memcheck`, `racecheck`, and `synccheck`.

Now I finally understood why it had gone to the trouble of saving a fixed token trace. If each version fed its own picks back in, from step 17 onward even the numbers going into the dot products would differ.

## What did it do with 800 GiB of RAM?

One of my first questions was whether the machine had 1 TB of RAM.

In the end I gave the container 800 GiB and no external cache pool. Going by Standard alone, you might wonder why I even brought it up.

In V244’s first run, the 384 timed requests came in with 13,237,256 input tokens. Of those, 13,039,634 were cache hits, or **98.51%**. A request might look like 30,000-plus input tokens, but the median number left to compute was just 384. vLLM hit 98.41% and SGLang 98.42%.

I calculated a reference point too. Suppose we kept the previous turn’s entire input with no eviction or page alignment. Take its longest common prefix with the current input and weight by token count. That gives 98.50%. An engine can edge past that by reusing the start of its previous output when it happens to match the new input. The warm-up turn for every session helps enormously.

Codex wanted a harder test. It built two sessions of 820,000 tokens each. It hid a project name, Silver Heron, in the first. The second got Copper Robin. Ask A, ask B, go back to A, then ask B again.

Now the four GPUs ran out of room.

### Is this KV page worth keeping four copies of?

When I did the math for exchanging queries, I slipped in the assumption that every GPU had the KV locally. The simplest way to let any GPU read any position from its own memory at any time is to keep a copy on all four.

The engine splits the GPU memory pool in two. The first part holds 688,128 positions replicated on every GPU. In the second, each GPU owns another 196,608 positions. The other three can read them over NVLink as needed. Each GPU still has its own copy of the index keys used to select positions.

Together that’s 688,128 + 4 × 196,608 = 1,474,560 positions. One million-token context fits. Two 820,000-token sessions leave us short by well over a hundred thousand positions.

Once a request finishes, the engine can move full pages from the first pool to the second. Each GPU already has a copy, so pick an owner and free up the other three copies. If that session becomes active again and there’s space, the engine can replicate its recent pages across all four GPUs again.

What if both pools fill up?

Codex allocated pinned host memory. In V244 a page holds 128 tokens. Let’s count what we need to save to pick up where we left off.

```text
78 main layers plus one NextN layer     79 × (512 + 64)
Keys for 22 sparse indexes              22 × 128

One page    128 × (79 × 576 + 22 × 128) × 2 bytes
          = 12,369,920 bytes
```

The pool grows on demand in groups of 32 pages, up to about 165 GiB. When a page needs four copies on its way back to GPU memory, the engine splits it into sections. Each GPU reads its own section from host memory and writes a copy to the other three over NVLink. Each byte only has to make the trip from host to GPU once.

An early version, V225, had only about 71 GiB configured. That was enough for our two birds.

| Second time asking | V222 hits | V225 hits | V222 time | V225 time |
| --- | --- | --- | --- | --- |
| Silver Heron | 654,208 | 819,968 | 10.23 s | 0.64 s |
| Copper Robin | 654,208 | 819,968 | 10.23 s | 0.67 s |

Both versions took around 39 seconds on the first read. On the second pass, the end of the prompt changed slightly and both had to generate 160 tokens. Both got the names right.

Here you can see a side effect of forcing the output length. The second time V225 got the first bird, the log started with `Silver HeronWhat was the hidden project name? Give only that two-word name.` It gave the project name and immediately recited the question too.

### Fourteen more birds

By V237 it had a new test. Sixteen independent histories of about 226,000 tokens each, with a project name hidden in random letters. The two birds from before were joined by Violet Crane, Velvet Kingfisher, and a whole flock down to Opal Sparrow.

Ask about birds one through sixteen, then do two more laps in the same order. This time even host memory couldn’t hold them all.

Storage folks, you can probably picture what happens next. Say you can fit only 15 histories. Ask about the 16th bird and the first gets evicted. Go back to the first and you evict the second. You’re always asking for the one you just threw out.

A KV cache has a nice property. Tear out the second half of a book and you can still read the first. Instead of evicting all 220,000 tokens of the first history, could we keep a hundred thousand or more from each of the 16?

Codex wrote a policy. When evicting a history, fingerprint the page about to go and another page halfway along. Keep up to 64 such records. If someone soon comes back looking for what you just evicted, dropping the least recently used history first is probably hurting you. Switch to trimming a little off everyone’s tail to keep as many usable prefixes as possible.

In the simulator it reused about 78% on lap two and 86% on lap three. Codex started a real HTTP server. Nearly 7 minutes later, it got this.

```text
AssertionError: [0.0, 0.0, 0.0]
```

All 48 project names were right. Zero hits on all three laps.

It ran the actual text sent to the service through GLM’s chat template and tokenizer, then put those tokens through the simulation. The first two requests shared 26 tokens at the start. Besides the template, every prompt began with the same sentence.

> I have hidden one project name in a stream of unrelated letters. Remember it.

Just 26 tokens. That doesn’t even fill one 128-token page. How much trouble could it cause?

Look at the original condition for deciding whether someone had come back for something recently evicted. I’ve left out the fingerprint check that follows.

```python
hit <= kept
```

Say Silver Heron has been evicted completely. Then `kept` is 0. When it comes back, can it borrow a prefix from another bird? Yes, those first 26 tokens. Subtract one because NextN needs to look one token ahead and `hit` is 25.

Is 25 less than or equal to 0? No. Skip the eviction policy adjustment.

When it comes time to actually reuse that prefix, an independent branch needs at least one full page. Round down and you get 0.

**Those same 25 tokens were enough to talk the engine out of changing its eviction policy. When it came to saving computation, it couldn’t use a single one.**

V238 asked a more specific question. The page I just evicted begins at `start`. Does the prefix you found cover that page?

```python
hit < start + PAGE < len(prompt)
```

If it doesn’t and the request is long enough, check the fingerprint. The fingerprint only influences future eviction decisions. Before the engine gives any KV to a request, the prefix token IDs still have to match one by one.

Same GPU library. Run it again.

| 16 sessions, 3 laps | Lap 2 reuse | Lap 3 reuse | Time for 48 requests |
| --- | --- | --- | --- |
| V237 | 0% | 0% | 407.85 s |
| V238 | 78.32% | 85.53% | 196.82 s |
| V244 | 70.91% | 83.69% | 209.68 s |

I’ve included V244 too. Later on the engine also had to handle workloads where some users come back every day and others only visit once. For these 16 birds in strict rotation, the V238 run was faster.

Incidentally, the longest timed input on Standard was only 64,329 tokens. I hadn’t given Codex a single one of those birds.

## Everyone’s waiting for the first token. What happens after it arrives?

Here’s a test I’d recommend trying if you work on model serving.

Send the server a long request of 288,000 tokens. Another bird hunt, this time for Obsidian Finch. Once the server has actually started processing it, send 12 short requests at once.

“Why do red-black trees need rotations? Show a left rotation in a short piece of pseudocode.”

Each gets 256 output tokens. Compare mean time to first token across two versions.

V217 took 288.8 milliseconds. V218 took 291.1.

Now measure from sending each short request to receiving all 256 tokens. V217 averaged 12.24 seconds. V218 averaged **3.04 seconds**.

I checked the old scheduler. Every time it finished an 8,192-token chunk of the long input, it handed 6 credits to the requests already generating alongside it. How much did one step cost?

```python
(len(ready) + 1) // 2
```

With 12 requests waiting, one step costs 6. You get a few words, your credits run out, and you wait for the big request to swallow another eight thousand tokens. Then you get a few more words.

What does that feel like at the keyboard? You hit Enter and text appears almost instantly. Then you sit there staring at that one line.

In the next version Codex used a clock. Give the other requests roughly as much time as the last long prefill chunk took, with a floor of 40 milliseconds and a ceiling of 240. If several long inputs are still in flight, split the allowance further. Charge at least 8 milliseconds per step and return to prefill after at most 30 steps. Nobody else waiting? Go straight to the next chunk.

Who paid for the change? The person looking for Obsidian Finch went from 12.02 seconds to 12.61. From the arrival of the first request to the completion of the last, the whole test went from 12.56 seconds to 12.61.

The test took 50 milliseconds longer. But the 12 short requests finished 9 seconds earlier on average. Even the slowest one finished before the long request emitted its first token.

## Why did skipping 511 tokens change the answer?

I’ll stop this account of the GLM-5.3 experiment at V244. I want to spend a little time on the last change Codex made to that version.

The problem started with a bit of Python.

```python
def seconds(elapsed_ms):
    return elapsed_ms // 100
```

The test said `seconds(1001)` returned 10 when it should return 1. The model had to send back the complete corrected file.

To test the cache, Codex prepended enough simulated test logs to bring the input, template included, to 16,385 tokens. It made a similar request with a different tail and sent that one first to populate the cache. When the real test arrived, exactly 511 tokens were reusable.

I ran the target request once with an empty cache and once with those 511 tokens cached. Both runs generated 384 tokens. I hashed the reasoning, answer, tool names and arguments, finish reason, and output length together, excluding randomly generated tool call IDs.

| This problem | Cold start | With 511 cache hits |
| --- | --- | --- |
| V243 | `90693671…` | `12871581…` |
| V244 | `90693671…` | `90693671…` |

The hashes alone can’t tell you which run fixed the divisor. The answers might even be identical with only the reasoning changed. But all I did was compute the first 511 tokens ahead of time. How could that affect which token comes next?

Take a pencil and divide those 16,385 tokens into chunks of at most 8,192.

```text
Cold start              8,192  |  8,192  |  1
V243 warm  [511 cached] 8,192  |  7,682
V244 warm  [511 cached] 7,681  |  8,192  |  1
```

V243’s approach seems perfectly natural to me. There are 15,874 tokens left. Why not finish them in two passes and save a separate pass for that lonely last token?

Look at that last token. On its own, it gets a one-row matrix multiply. Put it with seven thousand other rows and it goes through a different implementation. Even with identical weights, the floating-point additions for that position may happen in a different order. A close contest anywhere from expert routing to history selection to the next token can tip the other way.

V244 processes 7,681 tokens first to bring the boundary back to 8,192. Then a full chunk. Then the last token on its own.

Codex also thought the extra pass was expensive. Could it merge most of the computation and separate only the sensitive projections for routing and index weights?

It first drew the line at 128 rows. Of 93 shapes, 63 passed. All 30 failures had tails of 384 rows or fewer. A look at the projection code showed that was exactly where it switched implementations.

In the end it kept short tails separate. It only considered merging when the tail exceeded 384 rows and both parts fit in one chunk. It tried every length from 385 to 511. Across 204 boundary tests, the main model’s vocabulary scores, all 7 draft tokens and their confidence scores, and even the results of verifying another 8 rows matched.

Then it tested over HTTP. Eight problems, each asked two ways, made 16 requests. One asked for the whole file. The other included a prior `read_file` tool call and asked the model to keep using tools to edit the file. It placed branch points at 511, 1,025, 8,191, 8,192, 8,193, and so on. The timings below cover only the 16 target requests, excluding warm-up.

| Run | Cached input tokens | Matched own cold run | Total time |
| --- | --- | --- | --- |
| V243 warm | 159,847 | 5 / 16 | 17.73 s |
| V244 warm | 159,847 | 16 / 16 | 18.52 s |
| V244 cold | 0 | Reference | 23.33 s |

Both versions saved exactly the same number of input tokens. The new one took 0.79 seconds longer. Codex kept it.

Let’s be precise about what that fixes. Chunk alignment here covers a single active request with more than one chunk left to process. The engine can’t go back and change what else was in the batch when the cached prefix was computed.

## Did it preserve model quality?

### Did the next-token scores change as the engine got faster?

Codex fed identical tokens to V131, delivered after the first session, and V244 from the second. It used two sets of cold inputs, one from an earlier test and one handling whitespace according to the HTTP template, with two verification widths. It hashed the raw bytes of every vocabulary score. Across 2,537,553,920 scores, the digests matched.

Then it stretched the context from 16,384 to 1,048,576. Eight lengths and 11 combinations of batch size and verification width made 88 cases. Each ran for 32 steps, excluding the first three from timing. All 24,576 main model predictions, 44,800 draft tokens, and corresponding confidence scores matched. Median step time fell in all 88 cases. The median reduction was 12.3%.

In one case, a single request with a million-token context and two rows verified at a time, a step went from 19.85 milliseconds to 6.40. That step really did get three times faster.

Back over HTTP, V131 averaged 1.349× across two runs and V244 averaged 1.381× across three. At concurrency 4, session time actually rose from 35.66 seconds to 36.91.

### How does it compare with my PyTorch implementation?

There are real differences. Codex took 16 histories ranging from 2K to 32K and looked at the last 256 positions in each. It picked 3,326 positions predicting assistant output. Verifying 4 rows at a time, it picked the same token as PyTorch at 3,194 positions. Where PyTorch’s top two logits were more than 1 apart, the picks agreed in 2,338 of 2,339 cases.

Those 2.5 billion scores above can’t answer this question. And there’s another gap between agreeing on the next token given the same prefix and both solving a problem after ten thousand steps on their own.

### When GLM stopped on its own, did it fix the code?

Codex wrote 8 more problems to go with the previous 8, for 16 code fixes across 11 languages. It tried each twice, once asking for the entire file and once asking for a `replace_text` call. It applied the replacement to a copy and compared it with the expected file, ignoring only surrounding whitespace.

V244 ran the 32 requests once cold and once warm. All stopped naturally. Tool-based edits got 16 out of 16. Whole-file responses got 15. On the remaining Swift problem the model supplied the correct file, then appended a failure log. The prompt asked for exactly one code block, so it failed.

Sometimes it never produced a word of the answer. Codex buried a Go task in over 780,000 input tokens. An earlier instruction asked for just the project name and a later one asked for the full implementation and tests. V131 and V244 both spent all 16,384 output tokens on reasoning. It had also tried removing the name-only instruction on V238. Still no answer.

Codex wrote all these tests itself. My independent accuracy evaluation is still underway. **The 1.381× is a timing result for fixed-length replays.** How many real repositories it can fix when it decides which files to read and how often to call tools is a separate question.

## I kept asking the same question

Over those two days I kept asking the other Codex session to check on progress. At first I wanted the number in `timing.json`. Later I was more interested in the latest lines in `research.md`.

Watch the curve alone and you see the first session end at 1.344 and 1.354. Another twenty-seven hours of work and it’s at 1.381. Looks like it ran out of easy wins pretty quickly.

Zoom in on that nearly flat stretch. At 2 a.m. UTC on the 15th, the logs show it working out why 16 and 17 came after 0 and 1. A little after six, the 16 birds had gone around three times without reusing a single cache page. Close to nine, it was giving that last token a pass of its own again.

One line in my assignment said to preserve the model’s ability to answer questions and call tools. When I wrote that, it never occurred to me to ask whether the reasoning for a message should be identical if someone else happened to have sent the same first 511 tokens earlier.

If it had deleted those 16 branching tests and kept the version that was 0.79 seconds faster, I doubt I’d have noticed with my 32 sessions.

I mentioned that the line I sent most often to the other Codex was “Can you check what it’s up to?”

By this point I wanted to close `timing.json` and have a word with the Codex writing the engine.

When did you first decide those 511 tokens deserved a test of their own?

## Postscript — Four things you won’t find in the package

At this point I went back into its `tests` directory for another look.

I meant to pick out a couple of optimizations I hadn’t covered. I ended up spending the most time on one that deliberately computed the wrong answer and one that never shipped. The other two were problems it set itself.

### This kernel is wrong on purpose

Codex was trying a different matrix multiply for small-batch MoE using Blackwell’s `tcgen05` instructions. Tokens routed to the same expert can be far apart in the original matrix. How do you gather those activation rows into shared memory and feed them to the Tensor Cores?

It tried separate transfers and a single `gather4` to fetch from four places. Then I spotted this condition in the experimental code. I’ve replaced the loop inside with a comment.

```cpp
if(B!=1||!k){
    // Load activations here
}
```

`B` is a compile-time switch. Set it to 1 and the kernel only loads activations when `k` is zero.

The loop processes 48 blocks. What does it use for the other 47?

**The first block, over and over, 48 times.** It reads fresh weights for each block and keeps using the activations it loaded at the start. Of course the answer is wrong.

That’s when I realized what it was measuring. Suppose that from the second block onward the activations you need are already there and moving them costs absolutely nothing. Can you win now?

According to the experiment log, even with that head start, this small-batch version was 20% to 35% slower than V144’s old approach.

Well then. No need to spend any more time figuring out how to move those rows faster for now.

I scrolled back further. It did this all the time.

It wanted to prefetch expert weights into L2 before the router returned. How do you know which experts will be selected? Run the exact same step twice. Record the routing decisions the first time and time the second. Find out what perfect foresight would buy you.

It wanted to spot the first wrong draft token at layer 38 of the main model and prune the rest. Assuming perfect decisions at zero cost, it estimated a 5.3% speedup. After training a classifier, charging 35 microseconds per step, and trying another kind of data, the optimistic estimate for layer 38 fell to 0.255%.

It wanted to guess two tokens at the same position so it could follow the runner-up if the top pick was wrong. It first estimated the benefit offline on 144 synthetic traces, even waiving the cost of drafting the extra branch. Every scheme came in under 1% on the held-out samples.

These were all small experiments of its own. None went through Standard.

When I used to ask Codex to write a kernel, I’d still have to decide whether it was worth spending time on. Looking through its directory now, I found it was willing to write a deliberately incorrect kernel just to answer that question.

### What do programmers do after copying code?

Rename things, of course.

In `editmatch.cc` I found it had thought of that too.

Here’s an example I made up. Suppose the model just read these two lines.

```python
user_id = request.args["id"]
logger.info("loading record", extra={"id": user_id})
```

Now it’s written this much.

```python
order_id = request.args["id"]
logger.info("loading record", extra={"id":
```

Search backward for that last stretch and you get a lovely match. Keep copying from history and the very first variable you get is `user_id`.

You probably filled in `order_id` in your head.

The engine appends a few guesses from the draft model to the text just generated and searches the history for the resulting suffix. As it compares backward, it keeps going past the first mismatch. It tries skipping 0 to 4 tokens on each side to see if the earlier text lines up again.

The two skips can differ in length. Rename `i` to `current_order_id` and the tokenizer makes no promises about giving them the same number of tokens.

If the text matches on both sides, record the edit in the middle. As you copy forward, try substituting the new sequence whenever the old one comes up again. You don’t need to understand Python syntax. The same trick works for variable names, file paths, and recurring IDs in logs.

Across 288 synthetic traces of 1,536 positions each, it found 57,014 matches. Compared with copying verbatim, substitution got more guesses right in 4,763 cases and fewer in 909.

Four thousand against nine hundred. Sounds promising.

But how do you decide whether to substitute this time? The model might be assigning a value to `order_id` precisely so it can compare it with `user_id` on the next line.

Codex swept 3,240 combinations of rules covering the minimum match on each side, the allowed edit length, and whether to treat matches in the input differently from those in the latest output. It picked the fastest estimated rule on 144 traces. On the other 144 it projected a throughput gain of 0.22%. Across all 288, 57 got faster, 74 got slower, and the rest stayed the same.

The V244 package contains the code that copies from history. The version that renames variables stayed in the experiments directory.

### To pass this test, it had to be fooled

Remember the 16 birds? When the engine evicts a history, it samples just two pages of tokens for a fingerprint. If someone comes back looking for the page it just dropped, the cache changes eviction policies.

Call it an occupational hazard. Whenever I see sampling like this I wonder what happens if those two pages match and something else differs.

Codex left these lines in `archive_balance.py`.

```python
bad=p.copy()
bad[1]+=1
assert a.find(bad,0)==(None,0)
assert a.balance_until>a.written and not a.removed
assert a.find(p,0)==(saved,27*PAGE)
```

The test saved 32 pages and evicted 5 from the tail. Then it copied the original input and incremented the second token ID by one.

Neither sample included the second token, so the fingerprints matched. Of the three `assert` statements that follow, the middle one is my favorite.

First, the new request diverges right at the start. It must get zero pages of KV reuse.

Second, the eviction code must believe the history it just evicted has come back. Switch policies and cross out that record.

Third, the real owner returns. Give it all 27 remaining pages back.

If you changed the whole system to recognize the impostor, this test would fail.

**For the same fake message, it wrote one assertion to check that it fell for the trick and another to make absolutely sure it didn’t.**

Fool the eviction policy once and at worst you do a bit more work next time. Reuse someone else’s KV and I might ask about Silver Heron while all you have in your head is Copper Robin.

### Would you take 11 pages or 16?

Try working this last one out yourself.

Suppose the GPU KV cache has just 59 pages. A is running and holds 12. B is running and holds 31. A finished session has left 16 cached pages that can be reclaimed at any time.

12 + 31 + 16. Exactly full.

Along comes C. Between input and reserved output it needs 23 pages. It shares the first 11 pages with A. Can we let it in?

Yes. Share 11 pages with A and allocate 12 more. Reclaim the old session and you still have 4 pages left.

C gets in and waits a moment. When it’s time for prefill, the scheduler looks again. It finds that all 16 pages of the old session match the start of C.

Five more cache hits. Would you switch?

V222 did. Then it threw a seemingly unrelated error.

```text
saved=self.idle[0]
IndexError: list index out of range
```

The first 11 of those 16 pages held exactly the same content as A’s, but they were separate physical copies in GPU memory. If C switches to them, A still needs every one of its 12 pages.

| C’s prefix | A and B | Old pages to keep | New pages for C | Total |
| --- | --- | --- | --- | --- |
| Share 11 pages with A | 43 | 0 | 12 | 55 |
| Take 16 from the old session | 43 | 16 | 7 | 66 |

Seven pages short. The allocator went looking for an idle session to reclaim. It had just given the only idle session to C. The list was empty.

Codex hit this bug on case 1,212 of a randomized simulation for the host cache. It disabled that cache and reproduced the problem with V222’s original scheduler and a few arrays on the CPU. What remained was this 59-page arithmetic problem.

In V223 it first takes the union, by physical page ID, of the pages still held by active requests and those it plans to take over. Then it adds pages promised but not yet allocated. It allows the switch only if everything fits.

I expected an `assert` checking that C was still sharing those 11 pages with A. Here’s how the file actually ends.

```python
for n in range(59,67):
    test(n)
    test(n,True)
```

It increased GPU capacity one page at a time from 59 to 66. Even one page short, stick with 11. At exactly 66, it must switch to 16.

What’s that `True` for?

**While C was waiting that brief moment, B finished.**

Then even with just 59 pages, C should switch.

I read those lines several times. A fix that simply forbade switching once C had agreed to share with A would have passed the original failing case too. But even after B finished, with 5 more page hits available, C would still have to recompute 640 tokens.

In the past, when I asked Codex to fix a bug, I’d probably have said, “Make sure it stops crashing, and add a regression test while you’re at it.”

If I’d written this test myself, would I have remembered that second `test(n,True)`?
