"""Temporal state estimation for one tracked signal head.

The estimator consumes per-frame observations (timestamp, colour, shape,
direction, confidence) and reports a debounced state:

* STEADY_RED / STEADY_YELLOW / STEADY_GREEN once a colour has been stable for
  ``min_steady_s`` with a frame rate high enough to rule out flashing,
* FLASHING_RED / FLASHING_YELLOW when the window shows repeated ON/OFF cycles
  of one colour at a plausible flash rate (MUTCD: 50-60 flashes per minute,
  so roughly 0.8-1.2 Hz; the accepted period range is configurable),
* DARK after a long run of OFF observations,
* UNKNOWN otherwise (too little history, too low a frame rate to tell steady
  from flashing, or unreadable observations). The provisional colour is still
  reported.

Each observation may also carry the lamp brightness (see :func:`lamp_brightness`).
When it does, an observation much darker than the brightest recent lit frame
of the same track counts as OFF even if the classifier still names a colour:
a dark lamp in its housing often keeps the colour cue of the lens.

Flashing is never decided from one frame. A colour change is only accepted
after ``confirm_obs`` consecutive observations, so a one-frame glare spike or
LED flicker does not cause a transition, and OFF or ON runs shorter than
``min_phase_s`` are ignored when counting flash cycles. Missing frames
(occlusion, drops) are simply absent observations and never count as OFF.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

LIT = ("RED", "YELLOW", "GREEN")


def lamp_brightness(patch_bgr: np.ndarray) -> float:
    """95th percentile of the HSV value channel inside a signal-head box."""
    if patch_bgr is None or patch_bgr.size == 0:
        return 0.0
    value = patch_bgr.max(axis=2) if patch_bgr.ndim == 3 else patch_bgr
    return float(np.percentile(value, 95))


@dataclass(frozen=True)
class Observation:
    timestamp: float
    color: str
    confidence: float = 1.0
    shape: str = "UNKNOWN"
    direction: str = "UNKNOWN"
    brightness: float | None = None


@dataclass
class StateEstimate:
    state: str
    color: str
    flashing_check: str
    reason: str
    since: float | None = None

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "color": self.color,
            "flashing_check": self.flashing_check,
            "reason": self.reason,
        }


@dataclass
class Transition:
    timestamp: float
    previous: str
    current: str


@dataclass
class SignalStateEstimator:
    window_s: float = 3.5
    confirm_obs: int = 2
    min_steady_s: float = 1.2
    min_phase_s: float = 0.2
    flash_period_s: tuple[float, float] = (0.6, 1.7)
    min_flash_cycles: int = 3
    max_median_dt_s: float = 0.2  # need >= ~5 fps to resolve a 1 Hz flash
    dark_after_s: float = 2.0
    flash_hold_s: float = 1.0
    min_confidence: float = 0.0
    off_brightness_ratio: float = 0.5
    min_phase_obs: int = 2
    history: deque = field(default_factory=deque)
    transitions: list[Transition] = field(default_factory=list)
    _stable: str = "UNKNOWN"
    _stable_since: float | None = None
    _candidate: str | None = None
    _candidate_count: int = 0
    _candidate_since: float | None = None
    _last_flash: tuple[float, str] | None = None

    def reset(self) -> None:
        self.history.clear()
        self.transitions.clear()
        self._stable, self._stable_since = "UNKNOWN", None
        self._candidate, self._candidate_count, self._candidate_since = None, 0, None
        self._last_flash = None

    def _bright_ref(self) -> float | None:
        vals = [o.brightness for o in self.history if o.brightness is not None and o.color in LIT]
        return max(vals) if vals else None

    def _category(self, obs: Observation, min_conf: float) -> str:
        ref = self._bright_ref()
        if (
            obs.brightness is not None
            and ref is not None
            and obs.brightness < self.off_brightness_ratio * ref
        ):
            return "OFF"
        if obs.color in LIT and obs.confidence >= min_conf:
            return obs.color
        if obs.color == "OFF":
            return "OFF"
        return "UNKNOWN"

    def _debounce(self, cat: str, t: float) -> None:
        if cat == "UNKNOWN":
            return
        if cat == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate, self._candidate_count, self._candidate_since = cat, 1, t
        if cat == self._stable:
            return
        if cat == "OFF":
            # Only a long dark run becomes DARK; flash OFF phases do not.
            if self._candidate_since is not None and t - self._candidate_since >= self.dark_after_s:
                self._set_stable("DARK", self._candidate_since)
            return
        if self._candidate_count >= self.confirm_obs:
            self._set_stable(cat, self._candidate_since)

    def _set_stable(self, cat: str, since: float | None) -> None:
        if self._stable != "UNKNOWN" and cat != self._stable:
            self.transitions.append(
                Transition(since if since is not None else 0.0, self._stable, cat)
            )
        self._stable, self._stable_since = cat, since

    def _segments(self) -> list[tuple[str, float, float]]:
        """Runs of ON(colour)/OFF observations with their time spans.

        A run extends half a frame interval beyond its first and last frames (never
        past the midpoint to the neighbouring run), so a run made of one frame next
        to a gap from dropped frames still spans only about one frame interval.
        Runs with fewer than ``min_phase_obs`` frames get a zero span.
        """
        obs = [(o.timestamp, self._category(o, self.min_confidence)) for o in self.history]
        obs = [(t, c) for t, c in obs if c != "UNKNOWN"]
        if not obs:
            return []
        ts = [o.timestamp for o in self.history]
        half = float(np.median(np.diff(ts))) / 2 if len(ts) > 1 else 0.0
        runs: list[list] = []
        for t, c in obs:
            if runs and runs[-1][0] == c:
                runs[-1][2] = t
                runs[-1][3] += 1
            else:
                runs.append([c, t, t, 1])
        spans = []
        for k, (c, t0, t1, n) in enumerate(runs):
            start = t0 - half if k == 0 else max(t0 - half, (runs[k - 1][2] + t0) / 2)
            end = t1 + half if k == len(runs) - 1 else min(t1 + half, (t1 + runs[k + 1][1]) / 2)
            if n < self.min_phase_obs:
                end = start
            spans.append((c, start, end))
        return spans

    def _flashing(self) -> tuple[str | None, str]:
        ts = [o.timestamp for o in self.history]
        if len(ts) >= 2 and float(np.median(np.diff(ts))) > self.max_median_dt_s:
            return None, "insufficient_rate"
        if len(ts) < 6:
            return None, "insufficient_history"
        spans = self._segments()
        # drop short runs (one-frame glare or LED flicker), then merge neighbours
        kept = [s for s in spans if s[2] - s[1] >= self.min_phase_s]
        merged: list[list] = []
        for c, a, b in kept:
            if merged and merged[-1][0] == c:
                merged[-1][2] = b
            else:
                merged.append([c, a, b])
        for color in LIT:
            onsets = [
                merged[k][1]
                for k in range(1, len(merged))
                if merged[k][0] == color and merged[k - 1][0] == "OFF"
            ]
            if merged and merged[0][0] == color:
                onsets.insert(0, merged[0][1])
            others = {m[0] for m in merged} - {color, "OFF"}
            if others or len(onsets) < self.min_flash_cycles:
                continue
            periods = np.diff(onsets)
            lo, hi = self.flash_period_s
            offs = sum(1 for m in merged if m[0] == "OFF")
            if (
                len(periods) >= self.min_flash_cycles - 1
                and offs >= self.min_flash_cycles - 1
                and np.all((periods >= lo) & (periods <= hi))
            ):
                return color, "flashing"
        return None, "no_flash_pattern"

    def update(self, obs: Observation) -> StateEstimate:
        self.history.append(obs)
        while self.history and obs.timestamp - self.history[0].timestamp > self.window_s:
            self.history.popleft()
        self._debounce(self._category(obs, self.min_confidence), obs.timestamp)
        flash_color, check = self._flashing()
        t = obs.timestamp
        if flash_color is not None:
            self._last_flash = (t, flash_color)
        if self._last_flash and t - self._last_flash[0] <= self.flash_hold_s:
            c = self._last_flash[1]
            return StateEstimate(f"FLASHING_{c}", c, "flashing", "repeated on/off cycles", t)
        if self._stable == "DARK":
            return StateEstimate("DARK", "OFF", check, "no lit lamp for a long run")
        if self._stable in LIT:
            held = t - (t if self._stable_since is None else self._stable_since)
            any_off = any(c == "OFF" and b - a >= self.min_phase_s for c, a, b in self._segments())
            if check == "insufficient_rate":
                return StateEstimate(
                    "UNKNOWN", self._stable, check, "frame rate too low to rule out flashing"
                )
            if held >= self.min_steady_s and not any_off and check == "no_flash_pattern":
                return StateEstimate(
                    f"STEADY_{self._stable}",
                    self._stable,
                    "verified_steady",
                    "stable colour, no off phases",
                    self._stable_since,
                )
            reason = "off phases seen, flash pattern not confirmed" if any_off else "short history"
            return StateEstimate("UNKNOWN", self._stable, check, reason)
        return StateEstimate("UNKNOWN", "UNKNOWN", check, "no confirmed colour yet")
