"""When an open-loop load test sends its requests: decided before the run, not by the server.

`even` spaces requests exactly 1/rate apart. `poisson` draws random gaps with the same average,
which is what many independent users look like: some arrive close together and some far apart,
so a server has short queues even when it is fast enough on average.
"""

from __future__ import annotations

import numpy as np

PATTERNS = ("poisson", "even")


def arrivals(rate: float, seconds: float, pattern: str = "poisson", seed: int = 0) -> list[float]:
    """The moments requests are due, in seconds from the start, all before `seconds`."""
    if pattern == "even":
        count = int(np.ceil(rate * seconds))
        return [t for i in range(count) if (t := i / rate) < seconds]
    if pattern != "poisson":
        raise ValueError(f"the arrival pattern must be one of {', '.join(PATTERNS)}, got {pattern!r}")
    rng = np.random.default_rng(seed)
    times: list[float] = []
    now = rng.exponential(1 / rate)
    while now < seconds:
        times.append(float(now))
        now += rng.exponential(1 / rate)
    return times
