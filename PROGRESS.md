# Progress

## Status

**All six milestones complete.** The README, the methodology, and the two experiment write-ups
are in place; see the README for the findings.
The full plan is in [`docs/design.md`](docs/design.md).

## Milestones

### Milestone 1: models and the server
- Checked before building: Hugging Face and the PyTorch download site are unreachable from the
  build machine, so the real models are trained locally on scikit-learn's bundled digits
  dataset. numpy 2.5 needs Python 3.12+, so the project supports 3.12–3.14. `httpx2` (Pydantic's
  maintained continuation of httpx) is the HTTP client. Wheels exist for every Python version
  on Linux x86-64 and Apple Silicon.
- `models.py`: `digits-small` (256×256 hidden units, 85,002 parameters) and `digits-large`
  (1024×1024, 1,126,410), trained with scikit-learn on a fixed stratified 75/25 split and served
  as numpy matrix products. Measured: 98.00% and 97.78% accuracy on the 450 held-out images.
  `synthetic` waits a configurable fixed cost plus a cost per input and labels itself
  "NOT A MODEL".
- `server.py`: `POST /v1/predict` (1–64 images of 64 pixels, 0–16), `GET /v1/model`,
  `GET /health`. Each answer reports the server's own `queue_ms` and `inference_ms`. Strict
  validation, 127.0.0.1 only, Host check, cross-site refusal, a 256 KiB body cap.
- `--threads` sets how many requests run the model at once (default 4) and is reported by
  `/v1/model`. Without it, FastAPI's thread pool would quietly allow 40 (anyio's default), and a
  benchmark would be measuring a number nobody chose.
- `cli.py`: `ibench train [MODEL ...]` and `ibench serve`.
- Tests (54): accuracy on held-out images; numpy predictions and probabilities identical to
  scikit-learn's; a batch gives the same answers as one image at a time (Hypothesis); weights
  save and load; validation of every kind of bad input; the request guards; and a real uvicorn
  process under 8 concurrent clients (240 requests, every answer checked), plus a test that
  requests beyond the thread limit wait and `queue_ms` shows it.
- Bugs found: (1) a NaN or Infinity pixel made the server answer 500 instead of 422, because
  FastAPI's default error response copies the bad value back and JSON can't encode NaN. The
  error response now says where each problem is without echoing values, which also stops a bad
  64-image request echoing 4,096 numbers. (2) A wrong expected value in my own test (a
  parameter count I added up wrongly), corrected.
- Mutation-checked: 16 deliberate bugs. Three survived at first: a ReLU on the output layer
  (it rarely changes the top answer, so the scikit-learn comparison now checks probabilities);
  queue time never measured, and the thread limit not applied (both now caught by the real-server
  queueing test). One was equivalent: allowing NaN, because NaN and ±Infinity fail the 0–16
  range check anyway; the explicit check stays for clarity.

### Milestone 2: the load generator
- `loadgen.py`: closed-loop load with `httpx2`'s async client: N workers, each sending a request
  and waiting for its answer. Phases: one `first` request on its own, `warmup` (recorded, not
  counted), then `measure`. Inputs are the 450 held-out digit images in a seeded order, and every
  answer is checked: against the true digit for a real model, against the documented rule for
  the synthetic one.
- One record per request, failures included: send time, latency, HTTP status, an error name
  (`timeout`, `connect`, `protocol`, `http 503`, `wrong number of answers`, `unreadable answer`),
  images, how many answers were right, and the server's own queue and inference times.
- Results files (JSON Lines): a header with the configuration, the method ("closed loop"), what
  `/v1/model` reported, and the machine (OS, CPU, cores, Python and library versions); one line
  per request; a summary. Written atomically; `read_results` reads them back exactly.
- `ibench load` (local URLs only: this measures your own machine, it isn't a tool for sending
  load elsewhere). Exit code 1 if every request failed.
- First real measurement, digits-large with 4 model threads, 4 s per run on the 2-CPU
  workspace: 1 worker 363 requests/s at 2.7 ms mean; 4 workers 598/s at 6.6 ms; 16 workers 609/s
  at 26.1 ms. Throughput stops growing at the thread count while latency keeps rising: the extra
  requests just queue. Answers stayed 97.7–97.8% correct, matching held-out accuracy.
- Tests (25 new) against real uvicorn servers: a healthy run, closed-loop behaviour (no worker
  sends before its answer arrives; never more requests in flight than workers), timeouts
  recorded, a deliberately broken server (503s, wrong answers, short answers, garbage), a server
  that dies mid-run, no server at all, config validation, repeatable inputs, the file round trip.
- Bugs found: (1) the summary saved measured time rounded to milliseconds, so throughput
  recomputed from a results file came out 0.1/s different; the exact value is now stored.
  (2) The measured window began from a timestamp about 67 µs before the first record's own send
  time; it is now computed from the records, so the two always agree.
- Mutation-checked: 11 deliberate bugs. Two survived at first (measured time stopping at the
  deadline, and throughput counting warmup requests); a test with slow requests and a warmup that
  recomputes both from the raw records now catches them. A wrong assumption in that new test (where the
  deadline falls) was corrected.

### Milestone 3: metrics, cold start, and the report
- `metrics.py`: nearest-rank percentiles (always a latency some request really had), shown only
  when at least 10 measurements lie beyond them: p50 needs 20 successful requests, p95 200, p99
  1,000. Each run's latency splits into wait (in the server before the model), model, and other
  (HTTP, JSON, the event loop), from the server's own timings.
- `report.py` and `ibench report FILES [--format text|markdown]`: one row per run, then notes on
  the method, the sample rule, every failure, synthetic models, and the machines, including a
  warning when runs come from different machines or Python versions.
- `coldstart.py` and `ibench coldstart`: starts a fresh server per trial and times startup (to the
  first `/health` answer), the first request, and the median of the next 20.
- Measured on the 2-CPU workspace, digits-large, 4 model threads:

  | Workers | p50 | p95 | p99 | Wait | Model | Other |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 2.61 ms | 3.23 | 4.39 | 0.60 | 0.25 | 1.82 |
  | 4 | 5.77 | 11.81 | 15.20 | 1.85 | 0.64 | 4.11 |
  | 16 | 25.53 | 35.45 | 40.68 | 9.89 | 1.28 | 14.91 |

  The model is a small part of each request (0.25 of 2.6 ms with one worker); most of the time is
  HTTP, JSON and Python overhead, which is what batching could spread over many images.
- Cold start, 3 trials each: a fresh server answers in 0.35–0.40 s; its first request takes about
  1.5× a typical one (digits-small 2.7 vs 1.6 ms; digits-large 3.4 vs 2.2 ms).
- Tests (19 new): percentiles against their definition with Hypothesis, the sample rule at its
  boundary, metrics from hand-made records, the report's notes, cold start against real servers,
  both commands and their errors.
- Bug found: in floating point, 1 − 99.9/100 isn't exactly 0.001, so the rule asked for 10,001
  samples for p99.9; an earlier `round()` workaround had hidden the same issue at p95. Both the
  rank and the rule now use exact fractions of the decimal as written.
- Bug found by running the tests with warnings as errors: the cold-start code captured each
  server's error output in a pipe it never read or closed. Besides the leak, a server that wrote
  enough errors could have filled the pipe and frozen mid-measurement. It now writes to a
  temporary file that is read only on failure and always closed, and the test settings now treat
  any unclosed file or pipe as a failure, in CI too.
- Mutation-checked: 11 deliberate bugs (off-by-one ranks, rounding instead of ceiling, no sample
  rule, a weaker rule, warmup included, wait counted twice, accuracy per request instead of per
  image, unexplained gaps, unflagged mixed machines, unreported failures, the first request
  ignored). All 11 were caught.

### Milestone 4: the batching experiment
- `batcher.py`: a dynamic batcher. A batch worker takes the first waiting request and collects
  more until the batch holds 64 images or 2 ms have passed since that first request; a request
  is never split, and one that doesn't fit starts the next batch. Each request gets back exactly
  its own answers, its wait, and the batch's size. A model error fails every request in that
  batch with the reason.
- `ibench serve --batch [--batch-max-images N] [--batch-wait-ms MS]`. With batching, there are as
  many batch workers as `--threads`, so both modes allow the same number of model calls at once
  and a comparison measures batching alone. `/v1/model` reports the settings.
- `procs.py`: one shared way to start and stop a server process (cold start now uses it too).
- `experiment.py` and `ibench experiment batching`: fresh servers with and without batching,
  identical load at each concurrency level, every results file kept, and a report whose
  conclusion sentences are computed from the numbers.
- Results (`docs/batching.md`): on digits-large, three runs, batching changed throughput by
  −39 to −42% at 1 worker, −3 to −8% at 4, +32 to +51% at 16, and +74 to +105% at 64, where
  median latency roughly halved. The synthetic model (5 ms fixed cost per call) gained 2.5× at 64.
  At 16 workers, batching's p99 was worse in one of the three runs.
- Tests (23 new): batch contents and limits, every request getting exactly its own answers
  (Hypothesis, with random sizes, limits and worker counts), waiting limits, parallel workers,
  model failures, the server with batching (test client and a real process under 16 concurrent
  clients, checking requests really were combined), the experiment end to end, its conclusions.
- Mutation-checked: 11 deliberate bugs. Two (a request that didn't fit being lost, and a model
  error swallowed) made tests hang instead of fail; the batcher tests now have a 10 s limit, so
  they fail in seconds. Four survived at first (batching ignoring `--threads`, the batch wait
  missing from `queue_ms`, a wrong conclusion threshold, latencies swapped in the comparison) and
  are now caught.

### Milestone 5: overload and failure
- Server protections, both off by default: `--max-waiting N` refuses a request at once with
  `503 busy` (and `Retry-After`) when N are already waiting; `--deadline-ms` refuses with
  `503 deadline` a request that waited that long before the model was free, unbatched or
  batched. Admission happens on the event loop, before a request can queue for a thread.
- `--fail-rate` wraps the model so a seeded fraction of calls fail; the client gets `500 model`
  with no internal details, and the full error is logged on the server.
- `GET /v1/stats`: answered, refused as busy or late, model errors, peak in progress.
- The load generator records the server's reason (`http 503 busy`), can back off after a 503
  (`backoff_ms`), measures its own event-loop lag in every run, and counts an answer that arrives
  after the client's limit as `late`, not as a success. The report shows client lag and warns
  when the load generator was overloaded (lag over 5 ms and over 10% of the median).
- `ibench experiment overload`: four servers (no limits, bounded queue, deadline, both) under the
  same overload, comparing what clients received with what the server computed. Three runs
  (`docs/overload.md`): no limits answered 0 requests in time and 99% of its work reached nobody;
  a bounded queue answered 91–92 per second in time, near the model's capacity of about 100, with
  no wasted work; a deadline alone 79–82.
- **A result I had to withdraw.** The first overload experiment (64 clients, 50 ms limit,
  digits-large) reported 4–17× more useful throughput with protection. Successful requests had a
  95 ms median under a 50 ms limit, which led to the diagnosis: on 2 shared CPUs the client's
  event loop ran up to 34 ms late, answers were read after the deadline without the timeout
  firing, and they were counted as successes. With late answers counted honestly that setup
  mostly measured the client, so it was replaced by one that overloads the server but not the
  client (lag 3–4 ms).
- The same lag measurement showed the client was overloaded in the batching experiment at 64
  workers (p99 14–70 ms). Three more batching runs gave smaller gains (+11–19% at 16, +36–56% at
  64) than the first three; `docs/batching.md` now reports all six and says which rows to trust.
- Percentiles moved into one module (`percentiles.py`) after a copy in the load generator would
  have reintroduced the floating-point bug fixed in milestone 3.
- Tests (22 new): refusing when full and recovering afterwards, deadlines with batches of 1 and 2,
  clean 500s, repeatable injected failures, refusal reasons, lag measured and saved, late answers
  under a deliberately blocked event loop, the warning rule, the overload experiment end to end
  (wasted work equals what the server computed minus what clients received, from the files).
- Mutation-checked: 13 deliberate bugs. One survived at first (the batched deadline skipped for a
  batch's first request, which a batch-of-2 test couldn't see); a batch-of-1 case now catches it.
- Python 3.14 only: 5 tests failed because an `HTTPError` (which holds the open response) was
  read but never closed; 3.14 newly warns about that, and the leak-as-failure rule from milestone
  3 turned the warning into a failure, as intended. Fixed in two test helpers and in one error
  path of `coldstart.py`, which a new test (a server whose model always fails) now covers.

### Milestone 6: write-up and final review
- `README.md` rewritten for a first-time reader: the findings first (batching, overload, and the
  withdrawn result), a quick start, a real report from the build machine, how it works, the
  methodology in brief, testing, security, limitations.
- `docs/methodology.md`: the seven rules behind every number, and where each is enforced.
- `docs/design.md` brought up to date with what was built. It still described a `load` option
  that doesn't exist (`--concurrency 1,4,16`), an HTML report that was never built, and an API
  without `/v1/stats` or the refusal reasons.
- A test parses every `ibench` command shown in the README and docs, so they can't drift from
  the code; it was checked by putting the old wrong command back, which it caught.
- Followed the README as a new user (fresh clone, fresh environment): train, serve, three load
  runs, report, cold start. All worked; the only fix was "1 workers" in the load message.
- Audit: no leftover debugging code; the three broad exception handlers are deliberate (a model
  failure becomes a clean 500, logged in full on the server).

### Milestone 7: the open loop (2026-12-31)
- `arrivals.py` plans when requests are due (random or even gaps, from a seed). `run_load` with a `rate`
  sends on that plan, counts latency from when each request was due, and records requests it couldn't
  send. `ibench load --rate`.
- Reports name each run's method and warn about mixed tables, servers that fell behind, and unsent
  requests.
- `serve --pause-ms --pause-every` stops the model on purpose. `ibench experiment pauses` measures one such
  server both ways: p99 13.1–13.8 ms with a closed loop, 471–474 ms with an open one (3 runs).
- `ibench experiment overload --rate` tested a claim the docs had made without evidence. It held.
- Bug found while measuring: repeats used one seed, so three open-loop runs had identical arrivals and
  looked like strong agreement. Added `--seed` to the experiments and measured again.
- Mutation testing by hand: 10 deliberate bugs. Two survived, both about counting latency from when a
  request was due; a test where the client itself falls behind now catches them.
- GitHub's macOS job had failed on every push since milestone 1. Most failures were tests that assumed a
  fast machine. One was a real bug: health and stats requests waited in the model's line, so an
  overloaded server looked dead.

## Commands verified

| Where | Python | Command | Result |
|---|---|---|---|
| Claude's Linux workspace | 3.12, 3.13, 3.14 | `python -m pytest`, dev and ci profiles | 54 passed (milestone 1) |
| Claude's Linux workspace | 3.13 | `ibench train`, `ibench serve --model digits-large`, one real request | 3 of 3 digits right |
| Claude's Linux workspace | 3.12, 3.13, 3.14 | `python -m pytest`, dev and ci profiles | 79 passed (milestone 2) |
| Claude's Linux workspace | 3.13 | `ibench load` at 1, 4 and 16 workers against digits-large | all requests ok |
| Claude's Linux workspace | 3.12, 3.13, 3.14 | `python -m pytest`, dev and ci profiles | 98 passed (milestone 3) |
| Claude's Linux workspace | 3.13 | `ibench report` on three runs; `ibench coldstart` on both models | numbers above |
| Claude's Linux workspace | 3.12, 3.13, 3.14 | `python -m pytest`, dev and ci profiles | 121 passed (milestone 4) |
| Claude's Linux workspace | 3.13 | `ibench experiment batching`, digits-large ×3 and synthetic ×1 | docs/batching.md |
| Claude's Linux workspace | 3.12, 3.13, 3.14 | `python -m pytest`, dev and ci profiles | 143 passed (milestone 5) |
| Claude's Linux workspace | 3.12, 3.13, 3.14 | `python -m pytest`, dev and ci profiles | 144 passed (milestone 6) |
| Claude's Linux workspace | 3.13 | the README's commands, as a new user, from a fresh clone | all worked |
| Claude's Linux workspace | 3.13 | `ibench experiment overload` ×3, `ibench experiment batching` ×3 more | docs/overload.md, docs/batching.md |
| Claude's Linux workspace | 3.13 | `python -m pytest` | 181 passed (milestone 7) |
| Claude's Linux workspace | 3.13 | `ibench experiment pauses` and `overload --rate 150`, seeds 1 to 3 | docs/pauses.md, docs/overload.md |

## Next

Possible extensions: batching measured with an open loop, a real ONNX or PyTorch model, an HTML report with
charts, and running the client on a separate machine.

## Concepts to review
- Why a benchmark must say whether its "model" is real.
- Training with one library and serving with another: checking they compute the same thing.
- Batch invariance: why batching must not change answers, and why float32 sums can differ slightly.
- Thread pools in FastAPI: plain `def` endpoints, anyio's default of 40, and why to set it.
- Why a test client isn't enough: testing against a real server process.
- Closed-loop load and coordinated omission: why it understates latency under overload.
- Open-loop load: why latency counts from when a request was due, and when each method is right.
- Why repeats need different seeds.
- Why failures must stay in the results, and why answers are checked under load.
- Saturation: throughput flattens at the server's capacity while latency keeps growing.
- Nearest-rank percentiles, and why a p99 needs about 1,000 samples.
- Where request time really goes: waiting, the model, and everything else.
- Cold start versus steady state.
- Floating-point traps in simple arithmetic, and exact fractions.
- Dynamic batching: the wait-versus-throughput tradeoff, and where the crossover falls.
- Why fixed cost per call decides how much batching helps (and why GPUs batch).
- Comparing like with like: same parallelism in both modes.
- Why one run isn't enough: the same experiment varied by 31 percentage points.
- Congestion collapse, load shedding, bounded queues and deadlines.
- Wasted work: comparing what the server computed with what clients received.
- When the load generator is the bottleneck, and how to detect it (event-loop lag).
- Withdrawing a result: why the first overload experiment was wrong.
