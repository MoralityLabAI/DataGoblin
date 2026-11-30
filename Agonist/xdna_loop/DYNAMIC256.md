# XDNA-LOOP-05: dynamic termination and reusable context

Status: CPU synchronous protocol simulation; no hardware transport or measured NPU performance. Uses the stage-04 width-256 packed row kernel. A serial opaque C context owns four 16 KiB weight shards across requests. Loading a new matrix increments the epoch and resets its request counter; every successful job increments the counter and runs 1..8 rounds. Invalid requests leave output, statistics and request sequence unchanged. Protocol errors poison the context; destroy and recreate it before reuse. Caller must serialize access and provide disjoint buffers of the documented sizes. No automatic fallback.

Each worker checks `(epoch, request, step, shard, kind)` on BEGIN, ROUND and END. BEGIN requires the next request, ROUND the next step and a valid state, END the last completed step. Every accepted command returns a matching ACK or DOTS tag. Coordinator waits for all four replies before advancing the state and publishes the final packet only after all END acknowledgements. Actual hardware must preserve context isolation, bounded transport waits, and fail-closed handling of lost/corrupt/late responses. Epochs are local to an isolated context, not globally unique or cryptographic authentication. The CPU calls are synchronous, so this is not a proof of physical FIFO liveness, timeout recovery or DMA coherence. The wire layout is not implemented; 32-byte header size is an accounting assumption.

## Reproduce

```sh
make -f dynamic.mk test-dynamic
make -f dynamic.mk clean-dynamic
make -f dynamic.mk test-dynamic CXX=clang++ CXXFLAGS='-O1 -g -std=c++17 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer'
```

The replay uses the same 32 weight seeds and 128 batches as stage 04. It destroys the caller's matrix after loading and packing the comparison baseline. All 448 valid jobs match the fixed-schedule result across all 272 output words; all 64 invalid jobs reject without changing result or counters. The fixed schedule was previously independently checked against the C integer oracle. Direct worker tests reject uninitialized, wrong epoch/shard/request/step, duplicate, out-of-order, invalid activation, premature END and load while busy. Tests exercise multiple requests and weight epochs, including stale commands after reload. Optimized GCC and Clang ASan/UBSan passed.

## Logical traffic accounting for the replay

| Quantity | Fixed sessions | Dynamic simulation |
|---|---:|---:|
| Scheduled/issued rounds | 4096 | 1728 |
| Internal consumer state/dot payload | 22,020,096 B | 9,289,728 B |
| Dynamic command/reply frames | N/A | 20,992 |
| Assumed dynamic headers | N/A | 671,744 B |
| Weight uploads across graph invocations / epochs | 128 | 32 |
| Weight payload | 8,388,608 B | 2,097,152 B |

Dynamic rounds carry 4*(272+64)*4 = 5376 logical payload bytes. Each job requires four BEGIN and four END request/reply pairs plus four ROUND request/reply pairs per issued round. Payload plus assumed header costs 9,961,472 bytes, versus fixed payload alone of 22,020,096 bytes. These totals count broadcast per recipient, exclude hardware descriptors and do not measure DMA, wire traffic, latency or energy. The persistent context comparison assumes repeated weight use; actual NPU memory residence across requests is unverified.

## Next hardware gate

First compile and execute the existing finite graph on the real XDNA device. Then implement a persistent hardware context or explicitly supported long-lived worker with bounded queues, real transport receipts and reset/recovery on timeout. Demonstrate two or more independent requests under one measured weight load, compare every result to the CPU oracle, and include an optimized XRT/IRON resident-weight baseline. Do not issue undocumented firmware commands or claim hardware residency based on CPU simulation.
