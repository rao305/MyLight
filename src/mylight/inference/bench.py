"""Bench-replay harness shared by ``mylight benchmark`` users and deploy/pi.

A producer thread reads frames (recorded clip, frame folder or a camera
callable) into a bounded queue. When the queue is full the oldest frame is
dropped and counted, so a slow consumer never builds unbounded latency or
memory. The consumer runs the pipeline and logs per-frame latency, resident
memory and SoC temperature.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

THERMAL_PATH = "/sys/class/thermal/thermal_zone0/temp"


class BoundedFrameQueue:
    """Thread-safe FIFO that drops the oldest item when full."""

    def __init__(self, maxsize: int = 4) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._items: deque = deque()
        self._cond = threading.Condition()
        self.dropped = 0
        self.closed = False

    def put(self, item) -> None:
        with self._cond:
            if len(self._items) >= self.maxsize:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._cond.notify()

    def get(self, timeout: float | None = None):
        """Next item, or None once the queue is closed and empty (or on timeout)."""
        with self._cond:
            end = None if timeout is None else time.monotonic() + timeout
            while not self._items and not self.closed:
                remaining = None if end is None else end - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            return self._items.popleft() if self._items else None

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


def read_temperature_c(path: str = THERMAL_PATH) -> float | None:
    """SoC temperature in Celsius from the Linux thermal zone, if present."""
    try:
        with open(path) as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def rss_mb() -> float:
    """Current resident set size of this process in MB (Linux /proc)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@dataclass
class BenchStats:
    latencies: dict[str, list[float]] = field(default_factory=dict)
    rss: list[float] = field(default_factory=list)
    temps: list[float] = field(default_factory=list)
    frames: int = 0
    dropped: int = 0
    wall_s: float = 0.0

    def summary(self) -> dict:
        def pct(v):
            a = np.asarray(v)
            return {
                "p50": round(float(np.percentile(a, 50)), 2),
                "p95": round(float(np.percentile(a, 95)), 2),
            }

        return {
            "frames_processed": self.frames,
            "frames_dropped": self.dropped,
            "wall_s": round(self.wall_s, 2),
            "processed_fps": round(self.frames / self.wall_s, 2) if self.wall_s else None,
            "latency_ms": {k: pct(v) for k, v in self.latencies.items() if v},
            "rss_mb": {"max": round(max(self.rss), 1), "last": round(self.rss[-1], 1)}
            if self.rss
            else None,
            "temperature_c": (
                {"max": max(self.temps), "last": self.temps[-1]} if self.temps else "unavailable"
            ),
        }


def run_bench(
    process: Callable[[np.ndarray, float], dict],
    frames: Iterable[np.ndarray],
    duration_s: float | None = None,
    queue_size: int = 4,
    source_fps: float | None = None,
    loop: bool = False,
    log_path: str | None = None,
    monitor_every: int = 10,
) -> BenchStats:
    """Run ``process(frame, timestamp) -> latency dict`` over frames through a bounded queue.

    ``source_fps`` paces the producer like a live camera (frames are dropped if the
    consumer falls behind); None feeds frames as fast as the queue accepts them.
    With ``loop`` the frame list repeats until ``duration_s`` (soak test).
    """
    q = BoundedFrameQueue(queue_size)
    stats = BenchStats()
    stop = threading.Event()
    frame_list = list(frames) if loop else frames

    def producer() -> None:
        t0 = time.monotonic()
        k = 0
        while not stop.is_set():
            source = frame_list if loop else frame_list
            produced = False
            for img in source:
                if stop.is_set():
                    break
                if source_fps:
                    target = t0 + k / source_fps
                    delay = target - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                else:
                    while len(q) >= q.maxsize and not stop.is_set():
                        time.sleep(0.001)
                q.put((k, time.monotonic() - t0, img))
                k += 1
                produced = True
            if not loop or not produced:
                break
        q.close()

    log = open(log_path, "w") if log_path else None
    th = threading.Thread(target=producer, daemon=True)
    start = time.monotonic()
    th.start()
    try:
        while True:
            if duration_s is not None and time.monotonic() - start >= duration_s:
                break
            item = q.get(timeout=1.0)
            if item is None:
                if q.closed and len(q) == 0:
                    break
                continue
            k, ts, img = item
            lat = process(img, ts)
            for name, v in lat.items():
                stats.latencies.setdefault(name, []).append(float(v))
            stats.frames += 1
            row = {"frame": k, "t": round(ts, 3), "latency_ms": lat}
            if stats.frames % monitor_every == 1:
                stats.rss.append(rss_mb())
                temp = read_temperature_c()
                if temp is not None:
                    stats.temps.append(temp)
                row.update({"rss_mb": stats.rss[-1], "temp_c": temp})
            if log:
                log.write(json.dumps(row) + "\n")
    finally:
        stop.set()
        q.close()
        th.join(timeout=5)
        stats.wall_s = time.monotonic() - start
        stats.dropped = q.dropped
        if log:
            log.close()
    return stats


def default_report_path(out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, name)
