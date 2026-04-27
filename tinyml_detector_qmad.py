"""
Tiny detector for DCASE 2026 Task 2 (unsupervised ASD).

Method: Per-band Quantile-MAD Tail Ratio (QMAD-TR)
- Train on normal log-mel frames.
- For each mel band, estimate median and MAD (robust scale).
- Compute robust z-score per frame per band.
- Aggregate anomaly evidence as tail-ratio + temporal persistence.

Implementation note:
- Pure-Python (no third-party dependency), easy to run on restricted envs.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable, List, Sequence


EPS = 1e-8


def _to_2d_list(x: Sequence[Sequence[float]]) -> List[List[float]]:
    rows = [list(map(float, row)) for row in x]
    if not rows:
        raise ValueError("input must not be empty")
    n_cols = len(rows[0])
    if n_cols == 0:
        raise ValueError("input rows must not be empty")
    if any(len(row) != n_cols for row in rows):
        raise ValueError("all rows must have same length")
    return rows


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("cannot compute percentile of empty values")
    if q <= 0:
        return min(values)
    if q >= 100:
        return max(values)
    s = sorted(values)
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    alpha = pos - lo
    return (1.0 - alpha) * s[lo] + alpha * s[hi]


@dataclass
class QMADTRConfig:
    z_threshold: float = 2.5
    min_persist: int = 4
    topk_bands: int = 8
    smooth_win: int = 5


@dataclass
class QMADTRState:
    median: List[float]
    mad: List[float]


class QMADTRDetector:
    def __init__(self, cfg: QMADTRConfig | None = None):
        self.cfg = cfg or QMADTRConfig()
        self.state: QMADTRState | None = None

    def fit(self, mel_normal: Sequence[Sequence[float]]) -> None:
        rows = _to_2d_list(mel_normal)
        t = len(rows)
        b = len(rows[0])

        med = []
        mad = []
        for j in range(b):
            col = [rows[i][j] for i in range(t)]
            m = _median(col)
            abs_dev = [abs(v - m) for v in col]
            d = max(_median(abs_dev), 1e-3)
            med.append(m)
            mad.append(d)
        self.state = QMADTRState(median=med, mad=mad)

    def _moving_average(self, x: Sequence[float], win: int) -> List[float]:
        n = len(x)
        if win <= 1 or n == 0:
            return list(x)
        half = win // 2
        out = [0.0] * n
        for i in range(n):
            l = max(0, i - half)
            r = min(n, i + half + 1)
            out[i] = sum(x[l:r]) / float(r - l)
        return out

    def score_frames(self, mel: Sequence[Sequence[float]]) -> List[float]:
        if self.state is None:
            raise RuntimeError("Call fit() before score_frames().")
        rows = _to_2d_list(mel)

        t = len(rows)
        b = len(rows[0])
        if b != len(self.state.median):
            raise ValueError("mel has different n_mels than fitted state")

        run_len = [0] * b
        frame_scores: List[float] = []

        for i in range(t):
            gated_excess = [0.0] * b
            for j in range(b):
                z = abs(rows[i][j] - self.state.median[j]) / (1.4826 * self.state.mad[j] + EPS)
                if z > self.cfg.z_threshold:
                    run_len[j] += 1
                    if run_len[j] >= self.cfg.min_persist:
                        gated_excess[j] = z - self.cfg.z_threshold
                else:
                    run_len[j] = 0

            k = max(1, min(self.cfg.topk_bands, b))
            topk = sorted(gated_excess)[-k:]
            frame_scores.append(sum(topk) / float(k))

        return self._moving_average(frame_scores, self.cfg.smooth_win)

    def score_clip(self, mel: Sequence[Sequence[float]], percentile: float = 95.0) -> float:
        fs = self.score_frames(mel)
        return _percentile(fs, percentile)


if __name__ == "__main__":
    rng = random.Random(0)

    def sample_matrix(n_frames: int, n_mels: int, sigma: float = 1.0) -> List[List[float]]:
        return [[rng.gauss(0.0, sigma) for _ in range(n_mels)] for _ in range(n_frames)]

    normal = sample_matrix(4000, 64)
    test_ok = sample_matrix(300, 64)
    test_ng = [row[:] for row in test_ok]

    for i in range(120, 180):
        for j in range(12, 20):
            test_ng[i][j] += 2.2

    det = QMADTRDetector()
    det.fit(normal)

    s_ok = det.score_clip(test_ok)
    s_ng = det.score_clip(test_ng)
    print(f"normal clip score:  {s_ok:.4f}")
    print(f"anomaly clip score: {s_ng:.4f}")
    print("pass" if s_ng > s_ok else "fail")
