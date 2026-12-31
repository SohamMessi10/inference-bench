# What a closed loop doesn't see

`ibench experiment pauses` measures one server two ways. The server is quick, but it stops completely
for half a second every five seconds, as a real one might for a garbage collection or a full disk
buffer. So it is stopped 10% of the time, and 10% of users arriving at random moments meet a pause.

A load test should find that.

## Setup

- A synthetic model that takes 5 ms a call, on 4 model threads, stopping for 500 ms every 5 s. It is
  labelled as not a real model.
- **Closed loop:** 4 workers, each waiting for its answer before sending again.
- **Open loop:** 100 requests a second at random moments, whatever the server does. That is far below
  what the server can do, so any delay comes from the pauses.
- 1 s warmup and 15 s measured each, so both meet exactly three pauses. Slow means 100 ms or more.
- Claude's Linux workspace: Intel Xeon @ 2.10 GHz, 2 logical CPUs, Python 3.13. Three runs, with
  different arrivals each time (`--seed 1`, `2` and `3`). The client ran at most 2.7 ms late (p99).

## Results (three runs)

| Load | Requests | p50 | p99 | Slowest | Slow requests |
|---|---:|---:|---:|---:|---:|
| closed loop | 5,954–6,243 | 8.2–8.6 ms | **13.1–13.8 ms** | 511–513 ms | 12 (0.2%) |
| open loop | 1,471–1,542 | 9.1–9.6 ms | **471–474 ms** | 511–515 ms | 124–160 (8–10%) |

It is the same server, and the two p99s differ by about 35 times.

## Why

**Each closed-loop worker can meet a pause only once.** When the server stops, all 4 workers get stuck on
the request they just sent, and nobody sends anything until it starts again. Three pauses with 4 workers
make 12 slow requests, and that is exactly what every run counted. The users who would have arrived
during those 1.5 seconds were never simulated, so they are missing from the results. This is called
coordinated omission: the load generator and the server coordinate, by accident, to leave out the bad
moments.

**A longer test doesn't help.** Between pauses the workers send as fast as they can, and all those quick
requests water down the 12 slow ones. Running for longer adds slow and quick requests at the same rate, so the
share stays at 0.2%, too small for a p99 to notice.

**The open loop keeps sending.** About 50 requests are due during each pause, and each one waits for the
rest of it. Latency counts from when a request was due, so if the client itself falls behind, that
shows too.

The slow share comes out a little under 10% because a request that arrives in the last tenth of a second
of a pause waits less than 100 ms and doesn't count as slow.

## Which one to use

- **Open loop** for "what will users see?", when users don't wait for each other.
- **Closed loop** for "how much can this server do?", and for clients that really do wait, such as a
  fixed set of batch jobs.
- The one number that did warn of trouble in the closed loop was the slowest request. If a p99 is 13 ms
  and the slowest request took 511 ms, something is being left out.

## Caveats

- One synthetic server with regular pauses. Real pauses vary in length and timing.
- The rate is chosen by hand. An open loop above the server's capacity measures a line that grows for as
  long as the test runs; the report says so when that happens.

## A mistake this work caught

Repeats of an open-loop experiment first used the same random seed, so all three runs had the same arrivals
and counted the same failures. They looked like strong agreement and were closer to one run printed three
times. Experiments now take `--seed`, reports show it, and the results above use a different one each time.
