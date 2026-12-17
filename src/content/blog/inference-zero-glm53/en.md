---
title: 'Inference Zero, Part 2 — Five Machines, One HTTP Endpoint'
description: 'I asked GPT 6.3 Astra to scale GLM-5.3 inference to five machines with 20 GB300s. Here’s how the engine compared with SGLang on a single four-GPU machine, and how Astra handled request routing, KV cache sharing, and dynamic expert parallelism across five replicas.'
pubDate: '2026-12-18'
heroImage: '../../../assets/blog/inference-zero-glm53.png'
---

[Last time, in Inference Zero](/blog/inference-zero/en/), I asked GPT 6.3 Astra to write a GLM-5.3 inference engine from scratch and run it on four GB300s in a single machine. The last version I covered in that post was V244. Astra ran another round of experiments afterward, and V254 was the last version to complete a full replay.

The task last time was to take a given set of coding agents and get them through their multi-turn sessions as quickly as possible. This time I gave Astra V254, increased the machine count to five, and changed the optimization objective. How many new sessions could the service admit per unit of time while meeting the latency and model quality requirements?

Each machine had one container, 4 GB300s, 128 Arm cores, 800 GiB of RAM, and 4 TiB of NVMe storage. The machines could reach each other over SSH, and NVLink connected the GPUs across machines. As before, I started a single Codex session in `persistent` mode, gave it the task description, the hardware specs, read-only access to the model weights, and a `bench` command, and let it access the internet during development. It decided which experiments to run and how to use the five machines. The cluster design was still zero-shot. I gave it no reference implementation for distributed inference and no hints about routing or scheduling.

For evaluation, we start five fresh containers with no internet access. Only the contents of each container’s `/submission` directory carry over. We run the startup command once, on the first machine, and the service exposes a single OpenAI-compatible HTTP endpoint.

After 18 hours, Astra delivered a version that ran one TP4 replica per machine, serving GLM-5.3 on 20 GB300s in total. In the final replay on the development set, 140 coding agent sessions started within 1.68 seconds. Including all subsequent turns, the service completed all 3,939 requests and generated 2.39 million tokens, with **a P99 TTFT of 383 ms and a P99 TPOT of 20.20 ms**.

## Comparing with SGLang on four GB300s in one machine

Astra also made quite a few changes to the single-machine engine this time. I compared this version with SGLang, running each engine on a single machine with four GB300s and the same GLM-5.3 checkpoint. I used a different set of 140 coding agent sessions held out from development, with 3,878 requests in total. Of the loads we tested, the highest rates that met both the latency and queueing requirements were **9 new sessions per minute for SGLang and 18 for Astra**.

![Four GPUs per machine. The left panel shows P99 TTFT at different session arrival rates. The right shows how many requests were waiting for their first output on each engine at 12 new sessions per minute.](./images/agent-capacity.png)

Take 12 sessions per minute, a rate we tested on both engines. The 140 sessions started over 11 minutes and 40 seconds. The plot on the right divides this window into four equal parts. In the last quarter, an average of 8.96 requests were waiting for their first output on SGLang, compared with 0.76 on Astra. SGLang’s P99 TPOT was only 22.88 ms, well below the 40 ms limit, but 366 requests had to wait over 2 seconds for their first output, bringing P99 TTFT to 3.61 seconds. Astra’s P99 TTFT at the same load was 283 ms.

At 24 new sessions per minute, Astra’s P99 TTFT also rose to 3.18 seconds. We ran each load only once and didn’t test any intermediate rates between 9 and 12 for SGLang or between 18 and 24 for Astra.

At 6 new sessions per minute, both engines met the requirements. I paired up the sessions and compared the time each took from the start of the first turn to the final `[DONE]`.

![Four GPUs per machine, 6 new sessions per minute. The left panel breaks session time down into HTTP time and waiting time. Each point on the right shows how long the same session took on the two engines.](./images/session-time.png)

Each point on the right is one session, with SGLang on the horizontal axis and Astra on the vertical axis. Of the 140 points, 136 fall below the diagonal. The averages were 221.0 seconds for SGLang and 131.7 seconds for Astra. Subtract the 88.2 seconds per session spent waiting for tools and client dispatch on average, and the time spent on HTTP requests comes to 132.8 and 43.5 seconds respectively.

### How much of that 89.3-second gap came from generating fewer tokens?

[Last time I ran GLM-5.3](/blog/inference-zero/en/#why-turn-ignore_eos-back-on), I deliberately turned on `ignore_eos` to fix the number of output tokens for each request. This time I let the model decide when to stop. Dividing 132.8 by 43.5 gives a ratio of 3.05×, but SGLang generated 2,508,733 tokens in total and Astra generated only 1,775,723.

The median output lengths per request were almost identical at 88 and 87.5 tokens. Pairing requests by session and turn, I found that at least one engine hit the 16,384-token output limit in 86 of the 3,878 pairs. Those 86 pairs alone accounted for 560,865 tokens, or 76.5% of the total difference.

That’s why I repeated the calculation in the lower half of the plot on the left, this time taking the 108 sessions in which neither engine hit the output limit on any turn. SGLang generated 662,013 tokens and Astra 664,678, a difference of just 0.4%. Mean HTTP time per session came to 60.4 and 27.5 seconds respectively. I picked those 108 sessions after the run. During the run, the other 32 were still competing with them for the GPUs.

We can actually break down those 89.3 seconds without removing a single request. Given the definition of TPOT here, the duration of an HTTP request equals TTFT plus the number of tokens after the first multiplied by TPOT. Let $n$ be that number of tokens and $t$ be TPOT. A bar denotes the mean across the two engines for the same request, and all differences are SGLang minus Astra.

$$
\Delta T = \Delta\mathrm{TTFT} + \bar t\,\Delta n + \bar n\,\Delta t
$$

Computing this for each request, summing over all requests, and dividing by 140, we get an average of 3.1 seconds per session from the difference in time to first output, 27.4 seconds from output length, and 58.8 seconds from TPOT. This decomposition applies only to the times we observed in this run. When a request finishes early, it also changes the TPOT of other requests in the batch and the queueing time of subsequent requests. If we actually fixed the output lengths on both engines and ran the experiment again, I wouldn’t expect the difference to be exactly 89.3 − 27.4 = 61.9 seconds.

### Single-request latency and throughput under concurrency

We ran two more sets of tests on a single machine with four GPUs. In the first, we sent one request at a time, with context lengths ranging from 1K to almost 1M. We assembled a fresh prompt from shuffled code and software engineering text, then kept about 90% of the prefix, replaced the tail, and ran it again. Both engines generated 2,048 tokens on every request.

![TTFT and decode speed for a single request at different input lengths. Solid lines show cold requests, and dashed lines show follow-ups that reuse about 90% of the prefix.](./images/context-length.png)

With 1,044,480 input tokens, cold TTFT was 112.5 seconds on SGLang and 43.2 seconds on Astra. With prefix reuse, those times fell to 18.2 and 6.1 seconds respectively. Decode speeds on the cold requests were 213 and 330 tokens/s. At 512K and close to 1M, we ran just one cold and warm pair per engine at each length.

In the second test, we fixed the number of concurrent clients and took 128 coding requests from 94 sessions in the development set. We first ran each request with a one-token output budget to warm up the service. In the timed run, we issued a new request as soon as one finished, allowing up to 2,048 output tokens per request. We calculated throughput by dividing the total number of tokens generated across all requests by the elapsed time from the start of the run to the last `[DONE]`.

![Total output throughput and P99 TTFT at fixed client concurrency on a single four-GPU machine. SGLang-16 and SGLang-32 allow 16 and 32 requests to run at once respectively.](./images/concurrency.png)

There are two lines for SGLang in the plot. We initially limited SGLang to 16 running requests and measured a P99 TTFT of 9.19 seconds with 32 clients. We raised the limit to 32 to match Astra and ran it again. P99 TTFT fell to 1.04 seconds, and throughput rose from 1,417 to 1,949 tokens/s. Both of the agent session plots at the beginning use SGLang with the limit raised to 32.

With 32 concurrent clients, Astra generated 2,605 tokens/s, 34% higher throughput, though SGLang had slightly lower P99 TTFT and TPOT at this point. The warm-up requests were identical, but the engines retained different amounts of cached data. At this load, SGLang had cache hits for 99.6% of the input tokens and Astra for 89.0%. With 64 concurrent clients, P99 TTFT exceeded 2 seconds on both engines.

## Measuring multi-turn session throughput on five machines

For a typical online inference service, you can set a request rate and measure TTFT and TPOT at different loads. With coding agents, requests within a session depend on one another. The client won’t issue the next request until it receives `[DONE]` for the previous turn and the tool call finishes. In fact, the faster you make the inference engine, the more requests the same group of agents may send it in a given period of time.

So what we control here is the arrival rate of new sessions. Sessions arrive independently. Within each session, the client waits for the previous request to finish and then waits out the tool delay before sending the next request. To give different engines the same inputs, we still send the full recorded history on the next turn, even if the model generated a different tool call this time. None of the requests carry a session ID.

The development set for the five-machine tests also has 140 sessions, but the tasks differ from those used for the two agent session plots above. They come from GLM-5.3, Exgentic, and LMCache traces and include conversations that have undergone context compaction. Timing starts on the first turn this time. We set `temperature=0` and `reasoning_effort=max` and let the model generate until EOS or a limit of 16,384 tokens.

Astra ran 12 full replays on the development set, plotted below in chronological order. The top panel shows the `rate` passed to `bench`, in new sessions per minute. The other two panels show the measured TTFT and TPOT, with open diamonds for P50 and solid circles for P99.

![New session arrival rate, TTFT, and TPOT for 12 development replays on five machines. Each replay had 140 sessions. All met the latency targets, but runs 2, 4, 6, and 10 failed the queueing check.](./images/cluster-history.png)

In the first run, at 60 new sessions per minute, the 140 sessions started over 140 seconds. That run passed, but we don’t know how high the original build could have gone. Run 9 passed at 4,000 sessions per minute. The next run failed at 5,000, so Astra backed off to 4,500 and, after that passed, tried 5,000 again. Both the engine and the load changed along the way. Only runs 10 and 12 used the same `bench --rate 5000` command.

| | Run 10 | Run 12 |
| --- | ---: | ---: |
| Successful requests | 3,939 / 3,939 | 3,939 / 3,939 |
| P99 TTFT | 484 ms | 383 ms |
| P99 TPOT | 21.39 ms | 20.20 ms |
| Queue growth from Q2 to Q4 | 42.2% | 16.8% |
| Passed | No | Yes |

TTFT includes queueing time and ends when the client receives the first nonempty chunk of reasoning, text, or a tool call. For requests generating at least two tokens, TPOT is the time from that point to `[DONE]` divided by the number of output tokens minus one. The limits are 2 seconds for P99 TTFT and 40 ms for P99 TPOT. Across all 12 runs, the highest values were just 1.38 seconds and 21.88 ms respectively. The client also has to issue requests on schedule. If its P99 dispatch delay reaches 100 ms, we have to repeat the run.

Runs 2, 4, 6, and 10 all failed the queueing check. With a finite set of requests, even if the engine can no longer keep up with arrivals, P99 can still meet the target if the client stops sending new requests soon enough. So during the window in which new sessions arrive, the evaluator also counts how many requests are still waiting for their first output.

![Five machines, 140 sessions starting in 1.68 seconds. The left panel shows requests awaiting first output in runs 10 and 12. The right shows queue growth and P99 TTFT and TPOT across all 3,939 requests in each run.](./images/cluster-burst.png)

Each line on the left shows 100 evenly spaced samples over that window. Divide them into four quarters and average the 25 samples in each, and you get the squares and circles on the plot.

| Requests waiting for first output | Q1 | Q2 | Q3 | Q4 |
| --- | ---: | ---: | ---: | ---: |
| Run 10 | 18.08 | 31.44 | 37.40 | 44.72 |
| Run 12 | 17.32 | 30.32 | 31.80 | 35.40 |

If the mean increases from Q2 to Q3 and again from Q3 to Q4, and the Q4 mean exceeds the Q2 mean by at least 25% and at least two requests, the run fails. The queue actually grew in both runs, by 42.2% in run 10 and 16.8% in run 12.

Run 10 already used the cross-machine KV pool I’ll describe later. By run 12, Astra had increased the router’s penalty for busy workers, changed when workers run decode separately, and revised some GPU kernels. We ran each of these two builds once at 5,000 sessions per minute. We never tested the original build at that rate. So we can see the combined effect of the later changes here, but we can’t isolate the benefit of sharing KV across machines.

I think it’s easy to misread `rate` here. With a fixed count of 140 sessions at 5,000 per minute, all 140 start within 1.68 seconds. Each quarter in the table spans only 420 ms. Run 12 generated 2,392,483 tokens in total, and by the time the last session finished, 28 minutes and 54 seconds had elapsed. What we measured was how five machines handled a burst like this. We still haven’t measured the steady-state load they can sustain if new coding agents keep arriving.

### First-turn and follow-up latency

The `rate` here directly controls only the first request in each of the 140 sessions. The timing of the remaining 3,799 requests depends on how long inference and tool calls take on previous turns. We computed P99 separately for these two groups in runs 10 and 12.

![TTFT in runs 10 and 12. The left panel shows P50, P90, P95, and P99 across all 3,939 requests. The right panel shows P99 separately for the 140 first turns and 3,799 follow-ups.](./images/cluster-ttft.png)

Across all 3,939 requests, median TTFT fell from 70 to 65 ms, and P99 fell from 484 to 383 ms, a 20.8% drop. On first turns alone, P99 TTFT fell from 1,803 to 864 ms, a difference of almost a second. On follow-ups it fell from 295 to 243 ms.

![TPOT in the same two replays. The median across all requests fell from 4.57 to 4.25 ms. P99 moved in opposite directions for first turns and follow-ups.](./images/cluster-tpot.png)

P99 TPOT across all requests fell from 21.39 to 20.20 ms, a 5.6% drop. On follow-ups it fell from 14.73 to 13.55 ms, but on first turns it actually rose from 24.19 to 27.13 ms.

Of course, each run had only 140 first turns. With the evaluator’s nearest-rank method, P99 is the 139th value in ascending order, or the second-slowest request. A few sessions can move that P99 quite a bit.

We also ran a separate long-context stress test on the five machines. We constructed five different sets of release records, each about 1M tokens long, and asked the model to follow references between records to find a specific receipt. We sent all five requests at once, with 5,084,866 input tokens in the first round, and all five finished in 41.2 seconds. We then asked follow-up questions on those histories. Five requests took 0.64 seconds, and the next 10 took 1.15 seconds. Half of the 20 answers had to be plain text and the other half tool calls. All were correct. The service also completed all 25 multi-turn tool workflows and solved 21 of 24 harder math problems. On the other three it spent all 16,384 tokens on reasoning.

## Request routing

The first machine, A, runs an HTTP frontend written in Rust, with a Python router behind it. It starts one local worker and uses SSH to start a worker on each of the other four machines. The five workers do continuous batching independently, each running up to 32 requests at a time. They manage their own local KV caches and share part of their prefix caches over NVLink.

The SSH connections stay open after the processes start. The router sends requests and receives generated tokens through the processes’ stdin and stdout. For a 1M-token prompt, the token IDs alone take up 4 MiB as int32s. If the router blocks while writing that much data to one worker’s pipe, there’s no one to receive the tokens the other four machines are streaming back. So the router maintains a separate outbound queue for each worker and uses nonblocking writes. If the client disconnects halfway through a write, the cancellation still has to go after the remaining bytes. Otherwise, the receiver, which is reading a fixed number of bytes for the token IDs, would read the cancellation message as part of the prompt.

Astra wrote a test specifically for this, using two mock workers and real pipes. It sends a 1,048,575-token request to fill the first pipe, then sends 200 tokens to the other worker and cancels the first request in the meantime. By the time the entire second response has come back, some of the first request still hasn’t gone out. Only then does the test drain the first pipe and confirm that the cancellation went through.

In the diagram at the top, the previous turn of a conversation ran on A, and the router sent this turn to B. In a multi-turn session, the client resends the entire history on every turn. With a high enough prefix cache hit rate, the only thing left to prefill might be the result of a single tool call. If we route that request to an idle worker, prefilling the history again could take longer than waiting in the queue on the original worker. Cross-machine KV reuse gives us another option. We can pay for one copy and move both the prefill of the last few hundred tokens and the subsequent decode to another machine.

After tokenization, Astra’s router makes a single lookup in a global prefix directory to see how many tokens all five workers can reuse. The router then computes a time estimate locally for each of the five workers and takes the lowest. If there’s a tie, it prefers the worker that has been assigned fewer requests since startup.

$$
\mathrm{score}=\mathrm{load}+\mathrm{pending}+\mathrm{forward}+\mathrm{copy}-\mathrm{gain}
$$

Quite a few of these times are really weights expressed in units of time (which, of course, Astra tuned itself). For example, each active request counts for 12 ms, with an extra penalty near the batch size limit. If the router thinks this request is a continuation of a previous one, it subtracts 22 ms. Pending estimates how much time is left in the current GPU pass. Copy covers only the part of the prefix the worker needs to fetch from the shared pool. If the local prefix match extends beyond what’s in the pool, the extra portion earns a gain.

The forward term takes a little more work to compute. A batch can hold multiple prompts. A new request with just 100 tokens to process might fit into exactly 100 spare rows in a planned batch, or it might push part of another request’s prefill into the next batch. The router uses the worker’s scheduling policy to simulate when each queued prompt would finish, once with the new request and once without it. In addition to the new request’s own latency, it charges 22% of the extra weighted waiting time it imposes on other requests. Requests that have already been waiting a while get a little more weight.

We ran the router on a synthetic request of 8,321 tokens. The first 8,193 tokens matched a request that had just finished on A. The draft model needs one token of lookahead, so at 128 tokens per page, B can borrow 64 pages from A, or 8,192 tokens. Either worker has just 129 tokens left to process.

Suppose B is idle, C, D, and E are each decoding 6 requests, and none of the five machines have any prompts queued. Varying only the number of requests decoding on A gives the following estimates in milliseconds.

| Worker | Load | Pending | Forward | Copy | Gain | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, 2 streams | 4 | 0 | 46.04 | 0 | 0 | 50.04 |
| A, 3 streams | 16 | 0 | 46.20 | 0 | 0 | 62.20 |
| B, idle | 0 | 0 | 44.44 | 8.46 | 0 | 52.90 |

With two requests on A, the load is 2 × 12 + 2 − 22 = 4 ms. The extra 2 ms comes from the previous turn that just finished. B’s estimated copy cost is a fixed 6 ms plus 0.3 μs per token, or about 8.46 ms for 8,192 tokens. C, D, and E each score 127.14 ms. So with two requests decoding on A, this turn stays on A. Add one more and it goes to B.

Earlier versions used 75, 43, and 11 ms per request before settling on 12 ms. Across eight synthetic traffic patterns, mean TTFT fell from 242 ms to 230 ms. Several routing parameters changed together, so we can’t attribute the improvement to this one parameter alone.

## Sharing the prefix cache across machines

In one of the first single-machine tests, a cold request with 16,824 tokens had a TTFT of 582 ms. The next turn had 17,112 input tokens, of which 16,855 hit the cache, leaving just 257 to process. TTFT was 43 ms. For a coding agent, there’s also the time spent running tools between requests. By the time it comes back a few seconds later, the load on the original machine may have changed completely.

Astra set aside 256 slots on each GPU for KV pages that other machines could reuse. Across 20 GPUs that gives us 5,120 pages of 128 tokens each. At startup, the coordinator distributes CUDA fabric handles so every worker can map all 20 GPU buffers. Each machine keeps its existing local KV cache.

I worked out the size of a KV page in the last post. There are 78 layers in the main model plus one NextN layer, with 576 dimensions per layer, and another 22 sets of 128-dimensional keys for the sparse indexer, all stored in BF16. For cross-machine transfers, the engine reuses the layout it already had for offloading KV to host memory. That works out to 128 × (79 × 576 + 22 × 128) × 2 = 12,369,920 bytes per page. The router’s estimate of 8.46 ms was for copying 64 pages, or 755 MiB.

The entire shared pool is about 59 GiB and holds 655,360 tokens, too little for even one request that fills the context window. Astra also capped a single prefix at half of one machine’s contribution to the pool, or 512 pages and 65,536 tokens. So for a 1M-token request like the ones above, even with the entire pool free, the amount of KV we can reuse on the next turn can differ by an order of magnitude depending on whether we stay on the original worker or switch to another one.

![A writes 48 of the 64 KV pages locally and 16 on C. B gets the slot IDs from the global directory and copies the pages from A and C into its local cache over NVLink.](./images/nvlink-pool.png)

Back to the 64-page example. Suppose A only has 48 free local slots when it publishes this prefix. The allocator uses those 48 first and gets the remaining 16 from whichever worker has the most free slots, C in the diagram. So even though A did the entire prefill, when B copies the KV, some of it comes from A and some from C.

The metadata for the shared pool lives on A, where a single frontend thread maintains it. When a worker finishes writing KV, it sends the coordinator a line of JSON over stdout. Remote workers reuse the SSH connections established at startup. Suppose the first 16 new pages for request 42 are ready. Since the coordinator allocated the slots in the first place, all it needs back is the request ID and the page count to index that part of the prefix. For a very long prefill, other workers can start reusing the completed portion while the rest is still running.

For lookups, the directory uses the first 128 token IDs to select a bucket, then compares tokens exactly within the bucket to find the longest reusable prefix. A match requires at least four full pages plus one token of lookahead. Once the router picks a worker, it sends the request along with the IDs of the slots the worker can read and those reserved for the new prefix. The 129 new tokens here only give us one more full page. The four-page minimum applies to the increment too, so the directory allocates no new slots.

In this example, B gets slot IDs 976 through 1,023 and 2,048 through 2,063. The slot ID alone is enough to compute the GPU address. Take 2,053. At 1,024 slots per machine, that’s offset 5 on C. Slots are interleaved across four GPUs, so it’s the second page on GPU 1. B can copy the KV straight into its local cache over NVLink without another RPC to A or C.

One implementation detail here is that evicting a prefix and freeing its physical pages can happen at different times. The directory evicts records in LRU order. Each record holds a reference to every page it uses, and lending out those pages adds another reference to each. Suppose only one record initially references slot 2,053. Lending it to B brings the reference count to 2. Even if the directory evicts that record while B is copying, the count is still 1. Only when B acknowledges the copy does the count drop to zero, allowing C to reuse the memory.

## Scheduling prefill and decode

In the routing example, we assumed B was idle. If B is already decoding other requests, it can process the 129 new tokens in the same forward pass as draft verification for those requests. That lets them share kernel launches and expert weight reads at each layer. A batch normally has room for 8,192 rows, which can stretch to 10,240 to finish a prompt in one pass.

Since we have constraints on both TTFT and TPOT this time, prefill and decode compete for scheduling time. Suppose a request had a high draft acceptance rate over the last few steps and generated dozens of tokens in quick succession. Even if it now shares a pass with a fairly long prefill, the time averaged over all its tokens may still be short. Another request may have taken just as many steps and generated only a few tokens. Adding a prefill at this point has a much larger effect on its TPOT.

When all active requests have context lengths of at most 65,536 tokens, Astra starts a clock for each decoding request at its first token. After it has generated $n$ tokens, the time allowance is

$$
T(n) = 310\,\mathrm{ms} + (n-1)\times 33\,\mathrm{ms}
$$

For example, 4 tokens give us 409 ms. Astra tested 408 ms and 410 ms, with another prompt that still had 400 tokens left to process. At 408 ms the two can run together. At 410 ms, if prefill can still be deferred, decode gets a pass of its own.

The policy also limits how long prefill can wait. If the previous batch contained one prompt, the scheduler typically allows decode to run on its own for the next 28 ms. With multiple prompts, the window is 12 ms. Once it closes, prefill has to resume. Decode also takes priority if more than 7,800 rows are waiting for prefill and at least one request is 95 ms or more overdue for its next decode step. Longer contexts have a separate, stricter set of limits.

To order multiple prompts, the scheduler adds an offset based on the remaining prefill length to each prompt’s enqueue time and takes the earliest adjusted timestamp first.

$$
t_{\mathrm{priority}}=t_{\mathrm{enqueue}}+\min(420\,\mathrm{ms},\ 74\,\mu\mathrm{s}\times n_{\mathrm{uncached}})
$$

After borrowing 64 KV pages, our 8,321-token request has a length of just 129 for scheduling purposes, giving it an offset of 9.55 ms. Another request with 8,192 tokens left to process gets an offset of 420 ms. Even if it arrived 400 ms earlier, it would still go second. Give it a 411 ms head start and it goes first. Cross-machine prefix reuse affects TTFT both by reducing prefill work and by changing the queue order.

Astra initially used 30 μs per token for this offset, then raised it to 56 μs and finally to 74 μs. Astra later ran a controlled experiment varying only this parameter. At 54, 74, and 92 μs, mean TTFT was 288, 284, and 288 ms respectively.

## How Astra chose the scheduling parameters

Astra tried 180 combinations just for the parameters that decide whether to give decode a pass of its own.

| Parameter | Values tested | Final choice |
| --- | --- | ---: |
| Initial time allowance (ms) | 75, 115, 155, 210, 310 | 310 |
| Additional time per token (ms) | 25, 29, 33 | 33 |
| Threshold for rows waiting for prefill | 4,200, 6,100, 7,800, 9,300 | 7,800 |
| Decode delay threshold (ms) | 0, 55, 95 | 95 |

A full replay like the ones above takes nearly half an hour, so searching this parameter space directly on five machines would be fairly expensive. Astra wrote a discrete-event simulator in C++ to model request arrivals, how long each batch would occupy a worker, and the decoding progress of each request. In one round it compared 376 configurations across 6,600 synthetic traffic patterns.

It then picked 10 policies to test on the five machines and retested the finalists on fresh traffic. The policies below all saw the same 32 synthetic bursts and 12,069 requests, separate from the development replays at the beginning of this post.

| Policy | Mean TTFT | P99 TTFT | P99 TPOT | Worst burst P99 TPOT | Bursts passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 270.2 | 1,369 | 27.1 | 36.9 | 21 / 32 |
| T3 | 256.5 | 1,331 | 28.8 | 37.8 | 25 / 32 |
| T6 | 256.2 | 1,314 | 28.8 | 38.4 | 25 / 32 |
| T8 | 251.7 | 1,285 | 30.4 | 42.7 | 22 / 32 |

All latencies are in milliseconds. T3 bases its decision on how far behind schedule the next decode step is and how many rows are waiting for prefill. T6 adds the clock that starts at the first token. T8 shortens the initial time allowance as the queue grows.

![Four scheduling policies on the same 32 synthetic bursts. The panels show mean TTFT, the worst P99 TPOT across bursts, and the number of bursts passed. The dashed line marks the 40 ms P99 TPOT limit for each burst.](./images/cluster-scheduler.png)

T6 passed all 21 bursts the original scheduler passed, plus 4 more. Mean TTFT fell by 14 ms, while P99 TPOT across all requests rose from 27.1 ms to 28.8 ms.

T8 had the lowest mean and P99 TTFT, and its P99 TPOT across all requests was only 30.4 ms. But we have a P99 requirement for each replay, and looking at individual bursts, two exceeded 40 ms. T3 and T6 met that requirement on all 32 bursts. Taking queueing and the other requirements into account, both passed 25.

Astra generated another 8 bursts with 1,120 synthetic tool workflows. T3 and T6 both returned all 4,443 results correctly and passed the queueing check on the same 4 bursts. Finally, it looked at how many requests were still waiting for their first output on average in the last quarter of the session arrival window. The original scheduler had 26.70, T3 had 25.69, and T6 had 25.18. Astra went with T6. Judging by these results, there was very little difference left between T3 and T6.

## Dynamic expert parallelism

In addition to sharing KV across machines, Astra tried forming temporary EP groups for a single forward pass.

Each machine has a full copy of the model. Suppose C and D both have a batch of tokens routed to expert 17. Running TP4 independently, each machine has to read the weights of expert 17. If we process the two batches of tokens together, we can save one read of the weights and increase the M dimension of that expert’s GEMM. The cost is cross-machine communication and synchronization at every MoE layer.

In one forward pass that Astra logged, the five workers contributed 0, 0, 606, 520, and 0 rows respectively, so C and D formed a temporary EP group. Each still ran attention on its four local GPUs. At the MoE layers, they exchanged activations and expert IDs over NVLink. They split the 256 routed experts by ID, with C taking even IDs and D odd ones. After computing expert 17, D wrote C’s results back to C’s GPUs. Each computed the shared expert locally. On the next forward pass, C could run alone or form a new group with other machines.

With all five workers ready at the same time, 128 decode rows per worker, and a context length of 8,192, the median forward time dropped from 34.415 ms to 19.152 ms, taking the slowest worker’s time on each pass. Across two- and five-machine tests, including cases where workers had different batch sizes, the logits were identical at all 15,048 positions tested with EP on and off.

In the HTTP service, each of the five schedulers decides independently when to run its next forward pass, so it’s a question of how often they can line up. The workers offered batches of 97 to 640 rows in this experiment. The coordinator waited up to 1.5 ms for a match and required the largest batch to be at most 1.5 times the size of the smallest. It also had to consider context lengths. Even if the two workers have similar amounts of MoE computation, if one takes a little longer on attention, the other has to wait for it at every layer.

Across 10 synthetic mixed workloads, the coordinator found 29 matches, all of them pairs. Two workloads went through the entire run without a single match. With dynamic EP enabled, P99 TTFT improved on 4 workloads and got worse on 6. Astra kept the five schedulers independent.

Both approaches use NVLink to reuse some work across machines. Another worker can reuse KV several seconds after prefill finishes, when the next tool call comes back. To share a single read of an expert’s weights, two workers need to have compatible batches ready within a very short interval and then maintain a similar pace for dozens of layers. The five-machine microbenchmark above assumed both conditions up front.

## Astra used FP6 this time

In the previous post, the large matrices in GLM-5.3 still used the FP8 weights from the checkpoint. This time, when loading the weights, Astra quantized the gate and up projections of both the shared and routed experts to FP6, keeping the down projections in FP8. It did the same for the MTP layer.

Originally, each 128 × 128 block shared one FP32 scale. Astra divided each E4M3 value in the block by 64, rounded it to the nearest E2M3 value, and multiplied the scale by 64. That brings a row of 128 weights down from 128 bytes to 96. The savings here are in storing and reading these two matrices. For computation, the small-batch register kernel expands each group of 32 packed weights back to E4M3.

So the single-machine results above compare two complete inference services. They use the same checkpoint, but differ in weight precision, KV caching, speculative decoding, and scheduling. SGLang uses FP8 KV and EAGLE with 7 steps, a top-k of 1, and 8 draft tokens. Astra uses the model’s own NextN layer and matches in the request history to draft tokens. The main model still computes all 8 routed experts and 1 shared expert.

I also finished some of the [accuracy tests I hadn’t gotten to last time](/blog/inference-zero/en/#did-it-preserve-model-quality). Again, each service ran on a single machine with four GPUs. We ran IFEval with `reasoning_effort=max`. On an initial sample of 100 prompts with an output limit of 8,192 tokens, SGLang got 84 right and Astra 78. In 8 and 12 cases respectively, the final text sent to the grader was empty.

![The same 100 IFEval prompts with progressively larger output budgets. The left panel shows strict passes and the right shows empty final answers.](./images/ifeval-budget.png)

We raised the output limit to 131,072 and ran all 541 prompts. Picking out the original 100 again, both services passed 93. Some results changed even when the responses hadn’t reached the limit. Prompt 264, for instance, asked for JSON while forbidding the word “JSON” in the response. The first time, both returned valid JSON, but Astra put a language tag on the Markdown code block and failed. On the later run, neither included the tag. Each run generated fresh answers, and the batches could change too.

![All 541 IFEval prompts, with 834 instructions. Scores are shown by prompt and by instruction. The right panel shows the differences between Astra and SGLang and their paired bootstrap 95% confidence intervals.](./images/ifeval-accuracy.png)

Under strict prompt-level scoring, every instruction in a prompt has to be satisfied. SGLang passed 489 prompts and Astra 497. Both passed 477, SGLang alone passed 12, and Astra alone passed 20. The difference was 1.48 percentage points, with a paired bootstrap 95% confidence interval of −0.55 to +3.51 percentage points. I didn’t see a clear loss in instruction following in this run. To isolate the effect of FP6 on accuracy, we’d still need to compare the same engine with quantization on and off.

![Other small-sample tests on a single four-GPU machine, including MATH-500, AIME, BBH, and BABILong. The numbers on the right show correct answers and sample sizes for each test.](./images/accuracy-checks.png)

On the 128K tier of BABILong QA3, both engines got 3 out of 20 questions right, yet there wasn’t a single question they both got right. We allowed only 4,096 output tokens on this test. With 29 of the 40 responses running out of tokens before giving an answer, it’s hard to judge long-context retrieval ability from that score.
