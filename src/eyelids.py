from __future__ import annotations

import numpy as np
import geometry as common

FPS = 20.0
WAVEFORM_SAMPLES = 16


def ema(values: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    output = np.asarray(values, dtype=np.float32).copy()
    for index in range(1, len(output)):
        output[index] = alpha * output[index] + (1.0 - alpha) * output[index - 1]
    return output


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64) - np.mean(left)
    right = np.asarray(right, dtype=np.float64) - np.mean(right)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / max(float(denominator), 1e-10))


def lead_lag(left: np.ndarray, right: np.ndarray, max_lag: int = 5):
    correlations = []
    lags = range(-max_lag, max_lag + 1)
    for lag in lags:
        if lag < 0:
            first, second = left[-lag:], right[:lag]
        elif lag > 0:
            first, second = left[:-lag], right[lag:]
        else:
            first, second = left, right
        correlations.append(correlation(first, second))
    choice = int(np.argmax(np.abs(correlations)))
    return float(correlations[choice]), float(list(lags)[choice] / FPS)


def eye_closure_from_aperture(
    aperture: np.ndarray, common_subexpressions: bool = False
) -> np.ndarray:
    """Normalize an already computed left/right eyelid-aperture trajectory."""
    aperture = np.asarray(aperture, dtype=np.float32)
    if aperture.ndim != 2 or aperture.shape[1] != 2:
        raise ValueError(f"expected aperture shape (T, 2), got {aperture.shape}")
    aperture = ema(aperture)
    if common_subexpressions:
        center = np.median(aperture, axis=0, keepdims=True)
        scale = np.percentile(aperture, 75, axis=0) - np.percentile(aperture, 25, axis=0)
    else:
        center = np.median(aperture, axis=0, keepdims=True)
        scale = np.percentile(aperture, 75, axis=0) - np.percentile(aperture, 25, axis=0)
    # A relative floor avoids turning nearly rigid eyelids into detector-noise
    # spikes, while retaining source-local normalization across avatar styles.
    floor = np.maximum(0.01 * np.maximum(np.abs(center[0]), 1e-3), 1e-4)
    scale = np.maximum(scale, floor)[None]
    return np.clip((center - aperture) / scale, -4.0, 8.0).astype(np.float32)


def eye_closure_from_local(
    local: np.ndarray, common_subexpressions: bool = False
) -> np.ndarray:
    index = {name: position for position, name in enumerate(common.POINTS)}
    distance = lambda left, right: np.linalg.norm(
        local[:, index[left]] - local[:, index[right]], axis=1
    )
    left_width = np.maximum(distance("left_eye_outer", "left_eye_inner"), 1e-5)
    right_width = np.maximum(distance("right_eye_inner", "right_eye_outer"), 1e-5)
    aperture = np.stack(
        [
            distance("left_eye_upper", "left_eye_lower") / left_width,
            distance("right_eye_upper", "right_eye_lower") / right_width,
        ],
        axis=1,
    )
    return eye_closure_from_aperture(aperture, common_subexpressions=common_subexpressions)


def eye_closure(points: np.ndarray) -> np.ndarray:
    return eye_closure_from_local(common.local_frame(points))


def runs(mask: np.ndarray):
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return starts, stops


def bridge_short_gaps(mask: np.ndarray, maximum_gap: int = 2) -> np.ndarray:
    output = mask.astype(bool).copy()
    false_starts, false_stops = runs(~output)
    for start, stop in zip(false_starts, false_stops):
        if start > 0 and stop < len(output) and stop - start <= maximum_gap:
            output[start:stop] = True
    return output


def events(closure: np.ndarray):
    combined = closure.mean(axis=1)
    active = bridge_short_gaps(combined > 0.75)
    starts, stops = runs(active)
    valid = (stops - starts >= 2) & (stops - starts <= 20)
    return starts[valid], stops[valid], combined


def aggregate(values: list[float]) -> list[float]:
    current = np.asarray(values, dtype=np.float64)
    if not len(current):
        return [0.0, 0.0, 0.0, 0.0]
    return [
        float(np.mean(current)),
        float(np.std(current)),
        float(np.median(current)),
        float(np.percentile(current, 75) - np.percentile(current, 25)),
    ]


def resample(values: np.ndarray, samples: int = WAVEFORM_SAMPLES) -> np.ndarray:
    if len(values) == 1:
        return np.repeat(values, samples, axis=0)
    old = np.linspace(0.0, 1.0, len(values))
    new = np.linspace(0.0, 1.0, samples)
    return np.stack(
        [np.interp(new, old, values[:, column]) for column in range(values.shape[1])], axis=1
    )
