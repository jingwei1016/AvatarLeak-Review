from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

POINTS = (
    "face_left_outer",
    "face_left_inner",
    "chin",
    "face_right_inner",
    "face_right_outer",
    "left_eye_outer",
    "left_eye_upper",
    "left_eye_inner",
    "left_eye_lower",
    "right_eye_inner",
    "right_eye_upper",
    "right_eye_outer",
    "right_eye_lower",
    "nose_tip",
    "mouth_left",
    "mouth_upper",
    "mouth_right",
    "mouth_lower",
)
CLIP_LEN = 256
ARCHIVE_LEN = 262
CLIPS = 4
WINDOW_LEN = 128
WINDOWS_PER_SOURCE = 12
WINDOWS_PER_SEGMENT = 3


def segment_indices(n, segment_frames=CLIP_LEN):
    """Four equally spaced starts. Only the archived run used a near-packed shortcut."""
    if n < 1 or segment_frames < WINDOW_LEN:
        raise ValueError("Invalid track or segment length")
    if segment_frames == ARCHIVE_LEN and 0 <= n - CLIPS * ARCHIVE_LEN <= 4:
        starts = np.arange(CLIPS) * segment_frames
    else:
        starts = np.linspace(0, max(0, n - segment_frames), CLIPS).round().astype(int)
    return np.minimum(starts[:, None] + np.arange(segment_frames), n - 1)


def chunks(sequence: np.ndarray, segment_frames=CLIP_LEN) -> list[np.ndarray]:
    return [sequence[idx] for idx in segment_indices(len(sequence), segment_frames)]


def observation(raw, style, archived_times):
    """Return the model input, matched four segments, and their source frame indices."""
    if style == "human":
        # Human tracks contain every frame. Smooth before sampling, as in training.
        n = len(raw)
    else:
        # Other tracks can contain disjoint ranges, including overlapping boundaries.
        available = np.unique(archived_times)
        if len(available) != len(raw) or available[0] != 0:
            raise ValueError("Source frame index does not match the landmark track")
        n = int(available[-1]) + 1
    times = segment_indices(n).ravel()
    if style != "human" and n > CLIPS * CLIP_LEN:
        loc = np.searchsorted(available, times)
        if not np.array_equal(available[loc], times):
            raise ValueError("Required source frames are absent")
        raw = raw[loc]
    elif len(raw) != n:
        raise ValueError("Incomplete short landmark track")
    track = repair(raw, np.isfinite(raw).all(2))
    return track, np.concatenate(chunks(track)), times


def ema(values: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    decay = 1.0 - alpha
    output, _ = lfilter(
        [alpha],
        [1.0, -decay],
        values,
        zi=np.asarray([decay * values[0]], dtype=values.dtype),
    )
    return output.astype(np.float32, copy=False)


def repair(points: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    output = np.asarray(points, dtype=np.float32).copy()
    frame = np.arange(len(output))
    for point in range(output.shape[1]):
        valid = (
            np.isfinite(output[:, point]).all(axis=1)
            & np.isfinite(confidence[:, point])
            & (confidence[:, point] > 0.0)
        )
        if int(valid.sum()) < 2:
            raise ValueError(f"insufficient valid frames for point {POINTS[point]}")
        for axis in range(2):
            values = output[:, point, axis]
            values = np.interp(frame, frame[valid], values[valid]).astype(np.float32)
            output[:, point, axis] = ema(values)
    return output


def local_frame(points: np.ndarray) -> np.ndarray:
    # Eye centers are defined from the four observed eyelid/canthus points in
    # every style; no detector-specific pupil proxy is used.
    index = {name: position for position, name in enumerate(POINTS)}
    left = points[
        :,
        [
            index["left_eye_outer"],
            index["left_eye_upper"],
            index["left_eye_inner"],
            index["left_eye_lower"],
        ],
    ].mean(axis=1)
    right = points[
        :,
        [
            index["right_eye_inner"],
            index["right_eye_upper"],
            index["right_eye_outer"],
            index["right_eye_lower"],
        ],
    ].mean(axis=1)
    origin = 0.5 * (left + right)
    axis_x = right - left
    scale = np.linalg.norm(axis_x, axis=1)
    scale = np.maximum(scale, 1e-6)
    axis_x = axis_x / scale[:, None]
    axis_y = np.stack([-axis_x[:, 1], axis_x[:, 0]], axis=1)
    delta = points - origin[:, None, :]
    x = np.einsum("tpi,ti->tp", delta, axis_x) / scale[:, None]
    y = np.einsum("tpi,ti->tp", delta, axis_y) / scale[:, None]
    return np.stack([x, y], axis=2).astype(np.float32)


def relational_channels_from_local(local: np.ndarray):
    """Relational channels from an already computed per-frame face frame."""
    index = {name: position for position, name in enumerate(POINTS)}
    distance = lambda a, b: np.linalg.norm(local[:, a] - local[:, b], axis=1)
    safe = lambda value: np.maximum(value, 1e-6)
    left_width = safe(distance(index["left_eye_outer"], index["left_eye_inner"]))
    right_width = safe(distance(index["right_eye_inner"], index["right_eye_outer"]))
    left_open = distance(index["left_eye_upper"], index["left_eye_lower"]) / left_width
    right_open = distance(index["right_eye_upper"], index["right_eye_lower"]) / right_width
    mouth_left = index["mouth_left"]
    mouth_right = index["mouth_right"]
    mouth_width = safe(distance(mouth_left, mouth_right))
    mouth_center = 0.5 * (local[:, mouth_left] + local[:, mouth_right])
    chin = local[:, index["chin"]]
    nose = local[:, index["nose_tip"]]
    relation_values = [
        left_open,
        right_open,
        left_open - right_open,
        left_width,
        right_width,
        left_width - right_width,
        mouth_width,
    ]
    relation_names = [
        "left_eye_open",
        "right_eye_open",
        "eye_open_asym",
        "left_eye_width",
        "right_eye_width",
        "eye_width_asym",
        "mouth_width",
    ]
    if "mouth_upper" in index and "mouth_lower" in index:
        relation_values.append(
            distance(index["mouth_upper"], index["mouth_lower"]) / mouth_width
        )
        relation_names.append("mouth_open")
    face_left_outer, face_right_outer = (index["face_left_outer"], index["face_right_outer"])
    face_left_inner, face_right_inner = (index["face_left_inner"], index["face_right_inner"])
    relation_values.extend(
        [
            mouth_center[:, 0],
            mouth_center[:, 1],
            (local[:, mouth_left, 1] - local[:, mouth_right, 1]) / mouth_width,
            distance(face_left_outer, face_right_outer),
            distance(face_left_inner, face_right_inner),
            local[:, face_left_outer, 1] - local[:, face_right_outer, 1],
            local[:, face_left_inner, 1] - local[:, face_right_inner, 1],
            chin[:, 0],
            chin[:, 1],
            nose[:, 0],
            nose[:, 1],
            nose[:, 1] - mouth_center[:, 1],
            mouth_center[:, 0] - chin[:, 0],
            mouth_center[:, 1] - chin[:, 1],
        ]
    )
    relation_names.extend(
        [
            "mouth_center_x",
            "mouth_center_y",
            "mouth_corner_asym",
            "face_width",
            "lower_face_width",
            "outer_jaw_asym",
            "inner_jaw_asym",
            "chin_x",
            "chin_y",
            "nose_x",
            "nose_y",
            "nose_mouth_y",
            "mouth_chin_x",
            "mouth_chin_y",
        ]
    )
    relations = np.stack(relation_values, axis=1)
    coordinate = local.reshape(len(local), -1)
    names = [f"point:{point}:{axis}" for point in POINTS for axis in ("x", "y")]
    return np.concatenate([coordinate, relations], axis=1), names + relation_names


def relational_channels(points: np.ndarray):
    return relational_channels_from_local(local_frame(points))


def spectral(values: np.ndarray):
    if len(values) < 8 or np.std(values) < 1e-8:
        return [0.0, 0.0, 0.0, 0.0]
    power = np.abs(np.fft.rfft(values - values.mean())) ** 2
    power[0] = 0.0
    total = float(power.sum() + 1e-8)
    length = len(power)
    one = max(2, length // 6)
    two = max(3, length // 3)
    return [
        float(power[1:one].sum() / total),
        float(power[one:two].sum() / total),
        float(power[two:].sum() / total),
        float(np.argmax(power) / max(length - 1, 1)),
    ]


def autocorrelation(values: np.ndarray, max_lag: int = 30):
    values = values - values.mean()
    denominator = float(np.dot(values, values) + 1e-8)
    limit = min(max_lag, len(values) - 1)
    correlations = [
        float(np.dot(values[:-lag], values[lag:]) / denominator) for lag in range(1, limit + 1)
    ]
    if not correlations:
        return [0.0, 0.0]
    best = int(np.argmax(correlations))
    return [correlations[best], float((best + 1) / limit)]


def correlation(left: np.ndarray, right: np.ndarray):
    if min(float(np.std(left)), float(np.std(right))) < 1e-8:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def twelve_windows(points: np.ndarray, segment_frames=CLIP_LEN):
    windows = []
    for segment in chunks(points, segment_frames):
        if len(segment) < WINDOW_LEN:
            segment = np.concatenate(
                [
                    segment,
                    np.repeat(segment[-1:], WINDOW_LEN - len(segment), axis=0),
                ]
            )
        starts = (
            np.linspace(0, len(segment) - WINDOW_LEN, WINDOWS_PER_SEGMENT).round().astype(int)
        )
        windows.extend(
            np.asarray(segment[start : start + WINDOW_LEN], dtype=np.float32)
            for start in starts
        )
    if len(windows) != WINDOWS_PER_SOURCE:
        raise RuntimeError(f"expected 12 windows, got {len(windows)}")
    return windows
