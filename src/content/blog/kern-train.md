---
title: 'Turning Goals into a Searchable Space: From kern to kern-train'
description: 'Design philosophy from kern inference, viewing the optimization loop as search, and expanding toward full-stack searchable model training with kern-train.'
pubDate: 'Dec 02 2026'
heroImage: '../../assets/blog/kern-train.png'
---

We are about to start a new chapter: kern for training. Before discussing how to build a training optimization harness, I want to talk about what I think is the right taste in kern for inference, some principles, and some failed attempts. Looking back at where we came from helps us move forward better.

## Design and Philosophy

In terms of code and design philosophy, in the Agent era I personally lean toward functional programming and declarative composition.

Why not object-oriented programming or the like? My understanding is that OOP is "human-friendly"—human brains are small and our context is short, so we have to rely on "abstraction" to maintain a context window. What I dislike about OOP is also "abstraction": many bugs are caused by "state," including changes to so-called abstract interfaces. I prefer functional programming, where state is made explicit.

In functional programming, outputs depend only on explicit inputs, behavior is highly verifiable, and testing is very convenient. On the other hand, being stateless means units are replaceable—pulling one out and swapping in another is trivial, like building your own code out of Lego bricks; if you don't like a piece or it doesn't fit, just swap it out.

This also leads to a preference for declarative composition. I want everything that "varies" to be declared in a fixed format and written directly as `const`; I don't want to see "implicit" variables in the code. So the "core" of kern is actually a declarative JSON that declares the kernels and buffers a model's forward pass needs. Most shapes are constants; the only variables are BS and ctx length. KV cache itself is also declarative—we only recognize two kinds of KV cache: one that grows with ctx length, and one that is fixed and doesn't grow. Models can declare them freely, and the engine handles all allocation and caching.

Then there's a question: people care about "generalization." Writing an engine for every model, every piece of hardware, and every parallelism strategy sounds way too extreme.

So we carefully separate the common, general interfaces shared across all these requirements and put them into the kern repo itself, while pushing model-specific parts down into separate repos. Just like the declarative approach above, for kern itself, besides the harness, we also have `kern serve` (of course you can write your own—we have self-written examples in `examples`, and a Python serve might only take one or two hundred lines). What declarations does serve itself need? `prefill forward`, `decode forward`, and if there's MTP, then `MTP + verify forward`, plus the KV cache declaration. Buffers are pre-allocated and mapped according to their usage in the manifest.

The engine itself is unaware of any "model" logic. When a request arrives, it checks the KV cache, runs a prefill forward if needed, and once prefill finishes, keeps decoding until EOS—that's it. So a `model x hardware x parallelism strategy` combination is really just maintaining these forward operators. There isn't much to share between them anyway—at most you can reference how another one was written. What we want is specialization, customization, and the extreme performance optimization that `const` brings.

On the other hand, model capabilities + swarms have taken off. Like the inkling demo I did not long ago: Day 0 integration + optimization to SOTA (50% over vLLM/SGLang) took only one day for the kernels to basically hit Roofline, and afterward, with human ingenuity, we did some non-kernel optimizations as well. Then it went live for everyone to use for free for a few days—KV cache worked fine, the service did crash once (actually a bug in a FlashInfer operator), tool calling worked fine, performance was great. What else do we need?

It's the same for large MoE models—also takes about a day. Of course, for large MoE there is one thing that still requires a human: choosing the parallelism strategy. Right now that lives in my head. If you don't know the benefits different parallelism strategies bring, just default to TP—it won't be too bad. Evaluating parallelism strategies depends heavily on the workload; you can't use some benchmark like 1024/256 to try to determine the parallelism strategy. That's wrong, because 1024 input / 256 output doesn't represent production performance—even something like agentx doesn't necessarily represent it. You need a deep understanding of your workload. Parallelism strategies also don't exist in isolation: some need to work together with scheduling and routing strategies, like the various load balancers in DeepSeek's reports. Of course, I'm also trying to turn these priors into skills and write them down.

## On the Loop Itself: Viewing It as Search

First, let's define the problem. kern is meant for large-scale Agent swarms running efficient optimization loops. We do not do any form of code review, so we spend a huge amount of time building black-box tests that cover correctness and performance from as E2E a perspective as possible.

I personally prefer to view the Loop as a "pathfinding" search problem. Different models take different paths and yield different rewards; certain priors (like kernel-writing skills) may also lead to different paths. From the perspective of the Bitter Lesson, or scaling laws, what we need to do is make this search scale efficiently—including not wanting humans to intervene more in the search process. Frankly, today's models are already smart enough that they don't really need priors teaching them "how," such as Neon.

Search has several elements:
1. Search state: From kern's perspective, this is a few forward passes + kernels. The key is whether each node can be evaluated deterministically—we don't want the same node to score 100 the first time and 95 the second time; identical nodes should have highly deterministic scores.
2. Action space: The legal operations an Agent is allowed to perform. Under these constraints, an Agent can do whatever it wants at the kernel level—fuse, search tiling, write in CuTeDSL, write in CUDA, anything goes.
3. Evaluator: As mentioned under search state, it must verify efficiently with high fidelity, low cost, low noise, and prevent reward hacking.
4. Proposal distribution: If an algorithm turns left at every intersection, it can only cover a tiny portion of the map. Small coverage doesn't necessarily mean a low score, of course, but we still want to cover a large portion of the map. We want different models participating in different ways, with high parallelism, to achieve as much coverage as possible.
5. Search control: Resources are not infinite—where to search, and how to remember paths that have already been searched.

So we might want to spin up many Agents to optimize a specific deployment—say 3 Neon, 3 Opus, 3 GPT, 9 in total. Setting orchestration aside for a moment, all 9 Agents need GPUs for development and verification. Suppose they are optimizing a deployment on B300—do we need 9 B300s dedicated full-time?

### The Starting Point of Everything: Efficient Verification

The answer is no. Looking at Agent trajectories, most of the time they are thinking about what to write, observing, and trying things out—the actual time spent needing a GPU is small. So we have a `withgpu` CLI (really just a 100–200 line bash script, an RAII lock), like `withgpu microbench` or `withgpu kern test`, for time-division multiplexing. Also, for a large model, we often don't need to load the full model—we can use just a few layers, which also speeds up development and verification.

For correctness, we have two harnesses. One is regular `kern test`, which evaluates a new optimization at the kernel-sequence level by comparing hidden states and logits, mostly used for fast verification. The other is E2E `kern e2elogits`: we specifically curated a dataset of prompts covering math, logic, code, and long context, where we record the logits of the baseline's responses and compare them against the logits generated by the new implementation—looking at the problem from the logits perspective.

For performance, we built `kern bench` and `kern workload`. The former constructs latency tests for a single "batch," such as how long a decode batch with `bs=16`, `ctx=64k, 16k...` takes. The latter records batches and kernel shapes from production traffic (combined with `kern trace`) to generate the TOML for `kern bench`. For example, we can use a ~7-minute bench to predict that the overall workload will take 9h to process. Our optimization objective then becomes minimizing production GPU time—we optimize on real traffic, stepping down from 9h -> 8.5h. On the next deployment, as long as traffic hasn't changed dramatically, we don't have to worry about the false dilemma of "my optimization doesn't help in production."

We also heavily optimized their runtime: even for a full, unpruned large MoE model, performance benchmarking completes in about one to two minutes, using pipelined weight loading, NUMA-aware allocation, weight reuse, and so on.

Here I want to comment on some community efforts around speeding up "RSI" by optimizing various Python startup overheads. My take is: don't use Python, and none of those optimizations need to be done at all. I honestly don't quite understand why the community keeps clinging to human coding conventions and trying to patch legacy baggage left over for human developer convenience. Let's dream big—just like kern's slogan: *Built by agents. Built for agents.* Let go of the "human" baggage.

In short, time-division multiplexing + efficient verification lets me run concurrent Agents efficiently with very little GPU resource, pushing search forward quickly in parallel.

### The Search Space Determines the Ceiling

This is something kern hasn't pulled off yet, because right now kern only searches kernels—that is, providing faster forward speed. But for inference, there are other search spaces. Take decode: once all your kernels hit Roofline, is that the limit? No.

On one hand, you can tune drafting. Even without retraining, how should draft sampling be handled? For example, with an 8-token budget, should it be a chain or a tree? If a tree, what is the optimal strategy? What about confidence verification at large BS? In the future, we even want Agents to participate in training the draft model (this is also our first demo for `kern-train`). And even if we allow them to search this space, how do we verify it?

On the other hand, there is fine-grained quantization: quantizing certain parameters and activations while keeping accuracy acceptable to users. The hard part is how to evaluate what constitutes "user-acceptable accuracy." Here, I still haven't come up with a great quantization verifier.

There is also exploring parallelism strategies and scheduling strategies, as well as more aggressive features like green context dual streams and GPU scheduling.

These are our current shortcomings, and we will gradually think through how to let Agents search more.

### Budget Allocation: Knowing Where the Roofline Is

We have many kernels and many shapes that can all be optimized, but our resources are limited and we cannot expand unboundedly. We must identify high-ROI work and move forward progressively with a prioritized order.

For kernel optimization and the like, we must know where the Roofline is: if it's memory-bound, calculate the bandwidth limit; if it's compute-bound, know the limits across different quantizations and shapes; and some are instruction-issue bound.

Only by knowing each operator's Roofline can we know how much optimization headroom remains, multiply it by its weight in the actual workload, and arrive at a prioritized search plan.

## kern-train: Full-Stack Searchability Across the Entire Model Lifecycle

The world revolves around models—from mathematics all the way to the tokens of code we write at the end. We want to build a grander blueprint: handing everything from model design and training all the way to inference, and even future chip design, over to Agents. This is a higher-level problem, a bit like DeepSeek's vision—faster, stronger, cheaper. I hope Agents can take over the full stack and search toward this goal. After AI solved the Riemann Hypothesis, I don't think I need to keep assuming "oh, models can't do that"—they can, they completely can.

So the first step is moving from inference to training. Training can actually be done the same way: inference is forward, training is backward. If they are managed together, problems like train-inference consistency vanish automatically—you just need to define verify. Backward is nothing more than another deterministic computation graph, or simply another composition of pure functions.

Of course, in the first step we won't let Agents search the model architecture; instead, given data and an architecture, the goal is to finish 3 epochs of training as fast as possible. So it still needs to match precision against PyTorch, then optimize training step latency and push MFU to the Roofline. Later, we hope to gradually open up its search space to explore quantization and more.

A train step can also be a pure function.

## Let Humans Step Back, Let Agents Arrive

You can't help but marvel at how small human context is: humans have to eat and sleep, and cannot be parallelized. Agents, on the other hand, know everything from astronomy to geography, from how to make a pour-over coffee to the Riemann Hypothesis; they don't need sleep, and as long as you have the budget, you can parallelize them however you want.

Today's R&D pipeline is heavily siloed. People doing algorithms and architecture design don't necessarily understand training infra, nor how a given architecture impacts inference cost. When an algorithm researcher wants to quickly validate an idea, they need a kernel engineer to write the kernel; the kernel engineer understands it, writes it, and hands it back—all very inefficient. The more people and teams involved, the more information degrades in transit, burning massive efficiency.

Going one step further: when we do any optimization today, we default to one premise—that the hardware's Roofline is a constant given by hardware vendors, and for the sake of efficiency, our architectures must compromise for the hardware. But what if we can influence how hardware is designed in reverse? In fact, that is completely doable. I'm personally very excited to see DeepSeek do this, though I don't know how they will go about it—DeepSeek's papers have actually touched on some of this already, including Ascend and NVIDIA, and I believe they have a deep understanding of it.

Most of the complexity and most of the pushback today, I think, comes on one hand from people being reluctant to accept the "low-hanging fruit" of LLMs, and on the other hand from mental inertia—wanting to preserve "beautiful human" designs, accommodating humans, and underestimating LLM capabilities. Trust me: design a good harness, hand an optimization task over to it for 24 hours, and I don't think humans can help very much.

What is left for humans to do? Verification is the only thing in this system that must remain a human responsibility. What counts as correct, what counts as stronger, what is user-acceptable precision, what is genuine intelligence improvement rather than benchmark hacking—these are taste, value judgments, our answers to "what do we actually want?" Search capability can scale, but the objective function must be defined by humans.

So the job of a human is to make a goal highly searchable. After the Riemann Hypothesis, the experiment I want to run is to give it a bigger stage, to explore further into the unknown.

Built by agents. Built for agents.
