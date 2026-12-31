"""The batching experiment: the same load against the same model, with and without batching.

For each mode a fresh server is started with identical settings apart from batching, and the
same closed-loop load (same images, same order, same warmup and duration) is run at each
concurrency level. Every run's results file is kept, so the comparison can be checked or
reprocessed later, and the conclusion is computed from the numbers, whichever way they go.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from inferbench.loadgen import LoadConfig, run_load, write_results
from inferbench.metrics import RunMetrics, run_metrics
from inferbench.procs import ServerProcess
from inferbench.report import as_markdown

MODES = ("off", "on")


@dataclass(frozen=True)
class ExperimentConfig:
    model: str = "digits-large"
    concurrency: tuple[int, ...] = (1, 4, 16, 64)
    duration: float = 5.0
    warmup: float = 1.0
    images: int = 1
    threads: int = 4
    batch_wait_ms: float = 2.0
    batch_max_images: int = 64
    fixed_ms: float = 5.0          # synthetic model only
    per_item_ms: float = 0.5

    def server_args(self, mode: str) -> list[str]:
        args = ["--model", self.model, "--threads", str(self.threads)]
        if self.model == "synthetic":
            args += ["--fixed-ms", str(self.fixed_ms), "--per-item-ms", str(self.per_item_ms)]
        if mode == "on":
            args += ["--batch", "--batch-wait-ms", str(self.batch_wait_ms),
                     "--batch-max-images", str(self.batch_max_images)]
        return args


def run_experiment(config: ExperimentConfig, models_dir: Path, out_dir: Path | None = None,
                   progress=print) -> tuple[Path, dict[str, list[RunMetrics]]]:
    if not config.concurrency or any(not 1 <= c <= 256 for c in config.concurrency):
        raise ValueError("concurrency levels must be from 1 to 256")
    out_dir = out_dir or Path("results") / f"batching-{config.model}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[RunMetrics]] = {mode: [] for mode in MODES}
    for mode in MODES:
        with ServerProcess(*config.server_args(mode), models_dir=models_dir) as server:
            for workers in config.concurrency:
                progress(f"batching {mode}, {workers} workers ...")
                run = asyncio.run(run_load(LoadConfig(url=server.url, concurrency=workers, duration=config.duration,
                                                      warmup=config.warmup, images=config.images)))
                name = f"{mode}-c{workers}"
                write_results(run, out_dir / f"{name}.jsonl")
                results[mode].append(run_metrics(run, name))
    report = render(config, results)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return out_dir, results


def _change(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "n/a"
    if before == 0:
        return "n/a"
    return f"{(after / before - 1) * 100:+.0f}%"


def comparison_rows(results: dict[str, list[RunMetrics]]) -> list[dict]:
    rows = []
    for off, on in zip(results["off"], results["on"], strict=True):
        rows.append({
            "workers": off.workers,
            "throughput_off": off.ok_per_second, "throughput_on": on.ok_per_second,
            "throughput_change": _change(off.ok_per_second, on.ok_per_second),
            "p50_off": off.latency[50], "p50_on": on.latency[50], "p50_change": _change(off.latency[50], on.latency[50]),
            "p99_off": off.latency[99], "p99_on": on.latency[99], "p99_change": _change(off.latency[99], on.latency[99]),
            "failed": (off.requests - off.ok) + (on.requests - on.ok),
        })
    return rows


def _workers(n: int) -> str:
    return f"{n} worker" if n == 1 else f"{n} workers"


def conclusion(rows: list[dict]) -> list[str]:
    """Sentences computed from the numbers: what batching did, at which load."""
    lines = []
    for r in rows:
        if r["throughput_off"] == 0 or r["throughput_on"] == 0:
            lines.append(f"{_workers(r['workers'])}: a mode had no successful requests, so there is nothing to compare.")
            continue
        ratio = r["throughput_on"] / r["throughput_off"]
        if ratio >= 1.05:
            verdict = f"batching raised throughput {ratio:.2f}×"
        elif ratio <= 0.95:
            verdict = f"batching lowered throughput to {ratio:.2f}× of unbatched"
        else:
            verdict = "batching made no clear difference to throughput (within 5%)"
        p50 = f", median latency {r['p50_off']:.2f} → {r['p50_on']:.2f} ms" if r["p50_off"] and r["p50_on"] else ""
        lines.append(f"{_workers(r['workers'])}: {verdict}{p50}.")
    return lines


def render(config: ExperimentConfig, results: dict[str, list[RunMetrics]]) -> str:
    rows = comparison_rows(results)
    out = [
        f"# Batching experiment: {config.model}",
        "",
        f"Same model, same {config.threads} model threads, same load ({config.images} image(s) per request, "
        f"{config.warmup:g} s warmup, {config.duration:g} s measured per run); the only difference is batching "
        f"(up to {config.batch_max_images} images, waiting at most {config.batch_wait_ms:g} ms).",
        "",
        "| Workers | Requests/s off | Requests/s on | Change | p50 off | p50 on | p99 off | p99 on | Failed |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def ms(v):
        return "-" if v is None else f"{v:.2f}"

    for r in rows:
        out.append(f"| {r['workers']} | {r['throughput_off']:.1f} | {r['throughput_on']:.1f} | {r['throughput_change']} | "
                   f"{ms(r['p50_off'])} | {ms(r['p50_on'])} | {ms(r['p99_off'])} | {ms(r['p99_on'])} | {r['failed']} |")
    out += ["", "## What it shows", ""] + [f"- {line}" for line in conclusion(rows)]
    out += ["", "## Every run", "", as_markdown(results["off"] + results["on"])]
    return "\n".join(out)


# --- the overload experiment ---------------------------------------------------------------

@dataclass(frozen=True)
class OverloadConfig:
    """Heavy load with impatient clients, against a server with and without protections.

    The defaults overload the *server* without overloading the *client*: a slow model (a
    synthetic one that takes 20 ms a call) on 2 threads can answer about 100 requests a second,
    and 16 clients want more than that. An earlier version used 64 clients against the fast
    digits-large model on a 2-CPU machine; the load generator itself was then so overloaded
    that its numbers measured mostly its own delay (see docs/overload.md).
    """

    model: str = "synthetic"
    concurrency: int = 16
    duration: float = 5.0
    warmup: float = 1.0
    threads: int = 2
    client_timeout: float = 0.1   # clients give up after 100 ms
    max_waiting: int = 4
    deadline_ms: float = 60.0
    backoff_ms: float = 20.0      # a refused client waits this long before sending again, in every mode
    fixed_ms: float = 20.0
    per_item_ms: float = 0.0
    rate: float | None = None     # open loop instead: this many requests per second, and nobody backs off
    seed: int = 0                 # change it between repeats, or every open-loop run gets the same arrivals

    def load(self, url: str) -> LoadConfig:
        common = {"url": url, "duration": self.duration, "warmup": self.warmup, "timeout": self.client_timeout,
                  "seed": self.seed}
        if self.rate is not None:
            return LoadConfig(rate=self.rate, **common)
        return LoadConfig(concurrency=self.concurrency, backoff_ms=self.backoff_ms, **common)

    def modes(self) -> list[tuple[str, list[str]]]:
        queue = ["--max-waiting", str(self.max_waiting)]
        deadline = ["--deadline-ms", str(self.deadline_ms)]
        return [("no limits", []), (f"at most {self.max_waiting} waiting", queue),
                (f"{self.deadline_ms:g} ms deadline", deadline), ("both", queue + deadline)]

    def server_args(self, extra: list[str]) -> list[str]:
        args = ["--model", self.model, "--threads", str(self.threads), *extra]
        if self.model == "synthetic":
            args += ["--fixed-ms", str(self.fixed_ms), "--per-item-ms", str(self.per_item_ms)]
        return args


def _server_stats(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/v1/stats", timeout=10) as response:
        return json.load(response)


def _drained_stats(url: str, limit_s: float = 120.0) -> dict:
    """The server's counts once it has finished with clients that already gave up.

    An overloaded server can have seconds of such work left, and it all counts as wasted.
    """
    give_up_at = time.monotonic() + limit_s
    while (stats := _server_stats(url))["in_progress"]:
        if time.monotonic() > give_up_at:
            raise ValueError(f"the server was still working through old requests after {limit_s:g} s")
        time.sleep(0.05)
    return stats


def run_overload(config: OverloadConfig, models_dir: Path, out_dir: Path | None = None,
                 progress=print) -> tuple[Path, list[dict]]:
    out_dir = out_dir or Path("results") / f"overload-{config.model}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (label, extra) in enumerate(config.modes()):
        progress(f"{label} ...")
        with ServerProcess(*config.server_args(extra), models_dir=models_dir) as server:
            before = _server_stats(server.url)
            run = asyncio.run(run_load(config.load(server.url)))
            after = _drained_stats(server.url)
        write_results(run, out_dir / f"mode{index}.jsonl")
        m = run_metrics(run, label)
        computed = after["answered"] - before["answered"]
        received = sum(r.ok for r in run.records)  # every phase: the server's count covers them all
        rows.append({
            "mode": label, "ok_per_second": m.ok_per_second, "p50": m.latency[50], "p99": m.latency[99],
            "requests": m.requests, "ok": m.ok, "errors": m.errors,
            "server_answered": computed, "client_received": received,
            "wasted": max(computed - received, 0),
            "refused_busy": after["refused_busy"] - before["refused_busy"],
            "refused_deadline": after["refused_deadline"] - before["refused_deadline"],
            "client_lag_p99": m.client_lag_p99,
        })
    (out_dir / "report.md").write_text(render_overload(config, rows), encoding="utf-8")
    return out_dir, rows


def overload_conclusion(rows: list[dict]) -> list[str]:
    best = max(rows, key=lambda r: r["ok_per_second"])
    lines = [f"Most useful answers per second: {best['mode']} ({best['ok_per_second']:.1f}/s)."]
    for r in rows:
        computed = r["server_answered"]
        share = r["wasted"] / computed if computed else 0.0
        lines.append(f"{r['mode']}: {r['ok']} of {r['requests']} measured requests answered in time; the server "
                     f"computed {computed} answers and {r['wasted']} ({share:.0%}) reached nobody, because the "
                     f"client had already given up.")
    return lines


def render_overload(config: OverloadConfig, rows: list[dict]) -> str:
    def ms(v):
        return "-" if v is None else f"{v:.2f}"

    def errors(r):
        return ", ".join(f"{k}: {v}" for k, v in sorted(r["errors"].items())) or "none"

    if config.rate is None:
        load = f"{config.concurrency} workers, closed loop"
        refused = f"A refused client waits {config.backoff_ms:g} ms before sending again, in every mode."
    else:
        load = f"{config.rate:g} requests/s at random moments, open loop"
        refused = "Nobody sends again: each request is a different user."
    out = [
        f"# Overload experiment: {config.model}",
        "",
        f"{load}, clients give up after {config.client_timeout * 1000:g} ms; "
        f"{config.threads} model threads; {config.warmup:g} s warmup and {config.duration:g} s measured per mode. "
        f"{refused} Seed {config.seed}. 'late' answers "
        "came after the client's limit. Client lag is how late the load generator's own event loop ran (p99); "
        "if it is large, the client, not the server, was the bottleneck.",
        "",
        "| Server | Answered in time /s | p50 ms | p99 ms | Failed requests | Server computed | Reached nobody | Client lag p99 ms |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        out.append(f"| {r['mode']} | {r['ok_per_second']:.1f} | {ms(r['p50'])} | {ms(r['p99'])} | {errors(r)} | "
                   f"{r['server_answered']} | {r['wasted']} | {ms(r.get('client_lag_p99'))} |")
    out += ["", "## What it shows", ""] + [f"- {line}" for line in overload_conclusion(rows)]
    return "\n".join(out) + "\n"


# --- the pauses experiment ------------------------------------------------------------------

@dataclass(frozen=True)
class PausesConfig:
    """One server that stops now and then, measured by a closed loop and by an open one.

    The run lasts a whole number of pause periods, so both loops meet the same number of pauses
    whenever they start. The open loop's rate is far below what the server can do, so what it
    finds is the pauses and not a lack of capacity.
    """

    concurrency: int = 4          # closed loop
    rate: float = 100.0           # open loop, requests per second
    duration: float = 15.0
    warmup: float = 1.0
    threads: int = 4
    fixed_ms: float = 5.0
    pause_ms: float = 500.0
    pause_every: float = 5.0
    seed: int = 0                 # change it between repeats, or every open-loop run gets the same arrivals

    def check(self) -> None:
        periods = self.duration / self.pause_every if self.pause_every > 0 else 0
        if periods < 1 or abs(periods - round(periods)) > 1e-9:
            raise ValueError(f"the duration must be a whole number of pause periods ({self.pause_every:g} s each), "
                             f"got {self.duration:g} s")

    @property
    def paused_share(self) -> float:
        return self.pause_ms / 1000 / self.pause_every

    def server_args(self) -> list[str]:
        return ["--model", "synthetic", "--threads", str(self.threads), "--fixed-ms", str(self.fixed_ms),
                "--per-item-ms", "0", "--pause-ms", str(self.pause_ms), "--pause-every", str(self.pause_every)]


def run_pauses(config: PausesConfig, models_dir: Path, out_dir: Path | None = None,
               progress=print) -> tuple[Path, list[dict]]:
    config.check()
    out_dir = out_dir or Path("results") / f"pauses-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    loops = [("closed loop", {"concurrency": config.concurrency}), ("open loop", {"rate": config.rate})]
    rows = []
    with ServerProcess(*config.server_args(), models_dir=models_dir) as server:
        for label, how in loops:
            progress(f"{label} ...")
            run = asyncio.run(run_load(LoadConfig(url=server.url, duration=config.duration, warmup=config.warmup,
                                                  seed=config.seed, **how)))
            write_results(run, out_dir / f"{label.split()[0]}.jsonl")
            m = run_metrics(run, label)
            latencies = [r.latency_ms for r in run.measured() if r.ok]
            # Slow: a fifth of a pause or more. Ordinary requests take a few milliseconds.
            slow = sum(ms >= config.pause_ms / 5 for ms in latencies)
            rows.append({"loop": label, "requests": m.requests, "ok": m.ok, "per_second": m.ok_per_second,
                         "p50": m.latency[50], "p95": m.latency[95], "p99": m.latency[99],
                         "max": max(latencies, default=None), "slow": slow, "client_lag_p99": m.client_lag_p99})
    (out_dir / "report.md").write_text(render_pauses(config, rows), encoding="utf-8")
    return out_dir, rows


def pauses_conclusion(config: PausesConfig, rows: list[dict]) -> list[str]:
    lines = [f"The server was stopped {config.paused_share:.0%} of the time, so that is the share of users arriving at "
             f"random moments who met a pause."]
    for r in rows:
        share = r["slow"] / r["ok"] if r["ok"] else 0.0
        p99 = "too few requests for a p99" if r["p99"] is None else f"p99 {r['p99']:.1f} ms"
        lines.append(f"{r['loop']}: {r['slow']} of {r['ok']} requests ({share:.2%}) were slow; {p99}.")
    return lines


def render_pauses(config: PausesConfig, rows: list[dict]) -> str:
    def ms(v):
        return "-" if v is None else f"{v:.1f}"

    out = [
        "# Pauses experiment: the same server, measured two ways",
        "",
        f"A synthetic model ({config.fixed_ms:g} ms a call, {config.threads} threads) that stops completely for "
        f"{config.pause_ms:g} ms every {config.pause_every:g} s. Closed loop: {config.concurrency} workers. Open loop: "
        f"{config.rate:g} requests/s at random moments. {config.warmup:g} s warmup and {config.duration:g} s measured each. "
        f"Seed {config.seed}. Slow means {config.pause_ms / 5:g} ms or more.",
        "",
        "| Load | Requests | Answered /s | p50 ms | p95 ms | p99 ms | Slowest ms | Slow requests | Client lag p99 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(f"| {r['loop']} | {r['requests']} | {r['per_second']:.1f} | {ms(r['p50'])} | {ms(r['p95'])} | "
                   f"{ms(r['p99'])} | {ms(r['max'])} | {r['slow']} | {ms(r['client_lag_p99'])} |")
    out += ["", "## What it shows", ""] + [f"- {line}" for line in pauses_conclusion(config, rows)]
    return "\n".join(out) + "\n"
