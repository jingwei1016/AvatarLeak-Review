from __future__ import annotations

import numpy as np
import geometry as base
import geometry as locked
import eyelids as blink


def _statistics_selected_unshared(signal, suffixes):
    """Evaluate a requested statistic set with shared temporal primitives."""
    signal = np.asarray(signal, dtype=np.float32)
    suffixes = set(suffixes)
    output = {}
    if "mean" in suffixes:
        output["mean"] = float(np.mean(signal))
    if "std" in suffixes:
        output["std"] = float(np.std(signal))
    median_needed = bool(
        suffixes
        & {
            "median",
            "mean_abs",
            "zero_cross",
            "zero_cross_rate",
            "active_fraction",
        }
    )
    if median_needed:
        median = np.median(signal)
        if "median" in suffixes:
            output["median"] = float(median)
    if "p10" in suffixes:
        output["p10"] = float(np.percentile(signal, 10))
    if "p90" in suffixes:
        output["p90"] = float(np.percentile(signal, 90))
    iqr_needed = bool(suffixes & {"iqr", "active_fraction"})
    if iqr_needed:
        iqr = float(np.percentile(signal, 75) - np.percentile(signal, 25))
        if "iqr" in suffixes:
            output["iqr"] = iqr
    velocity_suffixes = suffixes & {"vel_mean_abs", "vel_std", "vel_p95_abs", "vel_p90_abs"}
    if velocity_suffixes:
        velocity = np.diff(signal)
        absolute_velocity = np.abs(velocity)
        if "vel_mean_abs" in suffixes:
            output["vel_mean_abs"] = float(np.mean(absolute_velocity))
        if "vel_std" in suffixes:
            output["vel_std"] = float(np.std(velocity))
        if "vel_p95_abs" in suffixes:
            output["vel_p95_abs"] = float(np.percentile(absolute_velocity, 95))
        if "vel_p90_abs" in suffixes:
            output["vel_p90_abs"] = float(np.percentile(absolute_velocity, 90))
    if suffixes & {"acc_mean_abs", "jerk_mean_abs"}:
        acceleration = np.diff(np.diff(signal))
        if "acc_mean_abs" in suffixes:
            output["acc_mean_abs"] = float(np.mean(np.abs(acceleration)))
        if "jerk_mean_abs" in suffixes:
            output["jerk_mean_abs"] = float(np.mean(np.abs(np.diff(acceleration))))
    centered_suffixes = suffixes & {
        "mean_abs",
        "zero_cross",
        "zero_cross_rate",
        "active_fraction",
    }
    if centered_suffixes:
        centered = signal - median
        if "mean_abs" in suffixes:
            output["mean_abs"] = float(np.mean(np.abs(centered)))
        crossing = suffixes & {"zero_cross", "zero_cross_rate"}
        if crossing:
            value = float(np.mean(np.signbit(centered[1:]) != np.signbit(centered[:-1])))
            for suffix in crossing:
                output[suffix] = value
        if "active_fraction" in suffixes:
            output["active_fraction"] = float(np.mean(np.abs(centered) > max(iqr, 1e-4)))
    missing = suffixes - set(output)
    if missing:
        raise KeyError(sorted(missing))
    return output


def _statistics_selected(signal, suffixes):
    """Selected statistics with one shared quantile computation per signal."""
    signal = np.asarray(signal, dtype=np.float32)
    suffixes = set(suffixes)
    output = {}
    if "mean" in suffixes:
        output["mean"] = float(np.mean(signal))
    if "std" in suffixes:
        output["std"] = float(np.std(signal))
    median_needed = bool(
        suffixes
        & {
            "median",
            "mean_abs",
            "zero_cross",
            "zero_cross_rate",
            "active_fraction",
        }
    )
    quantiles = set()
    if median_needed:
        quantiles.add(50)
    if "p10" in suffixes:
        quantiles.add(10)
    if "p90" in suffixes:
        quantiles.add(90)
    if suffixes & {"iqr", "active_fraction"}:
        quantiles.update((25, 75))
    quantile = {}
    if quantiles:
        order = sorted(quantiles)
        values = np.atleast_1d(np.percentile(signal, order))
        quantile = {key: float(value) for key, value in zip(order, values)}
    if median_needed:
        median = quantile[50]
        if "median" in suffixes:
            output["median"] = median
    if "p10" in suffixes:
        output["p10"] = quantile[10]
    if "p90" in suffixes:
        output["p90"] = quantile[90]
    iqr_needed = bool(suffixes & {"iqr", "active_fraction"})
    if iqr_needed:
        iqr = quantile[75] - quantile[25]
        if "iqr" in suffixes:
            output["iqr"] = iqr
    velocity_suffixes = suffixes & {"vel_mean_abs", "vel_std", "vel_p95_abs", "vel_p90_abs"}
    if velocity_suffixes:
        velocity = np.diff(signal)
        absolute_velocity = np.abs(velocity)
        if "vel_mean_abs" in suffixes:
            output["vel_mean_abs"] = float(np.mean(absolute_velocity))
        if "vel_std" in suffixes:
            output["vel_std"] = float(np.std(velocity))
        velocity_quantiles = set()
        if "vel_p95_abs" in suffixes:
            velocity_quantiles.add(95)
        if "vel_p90_abs" in suffixes:
            velocity_quantiles.add(90)
        if velocity_quantiles:
            order = sorted(velocity_quantiles)
            values = np.atleast_1d(np.percentile(absolute_velocity, order))
            mapped = dict(zip(order, values))
            if "vel_p95_abs" in suffixes:
                output["vel_p95_abs"] = float(mapped[95])
            if "vel_p90_abs" in suffixes:
                output["vel_p90_abs"] = float(mapped[90])
    if suffixes & {"acc_mean_abs", "jerk_mean_abs"}:
        acceleration = np.diff(np.diff(signal))
        if "acc_mean_abs" in suffixes:
            output["acc_mean_abs"] = float(np.mean(np.abs(acceleration)))
        if "jerk_mean_abs" in suffixes:
            output["jerk_mean_abs"] = float(np.mean(np.abs(np.diff(acceleration))))
    centered_suffixes = suffixes & {
        "mean_abs",
        "zero_cross",
        "zero_cross_rate",
        "active_fraction",
    }
    if centered_suffixes:
        centered = signal - median
        if "mean_abs" in suffixes:
            output["mean_abs"] = float(np.mean(np.abs(centered)))
        crossing = suffixes & {"zero_cross", "zero_cross_rate"}
        if crossing:
            value = float(np.mean(np.signbit(centered[1:]) != np.signbit(centered[:-1])))
            for suffix in crossing:
                output[suffix] = value
        if "active_fraction" in suffixes:
            output["active_fraction"] = float(np.mean(np.abs(centered) > max(iqr, 1e-4)))
    missing = suffixes - set(output)
    if missing:
        raise KeyError(sorted(missing))
    return output


def _spectral_map(signal):
    low, mid, high, dominant = base.spectral(np.asarray(signal))
    return {"spec_low": low, "spec_mid": mid, "spec_high": high, "spec_dom": dominant}


def _autocorrelation_map(signal):
    peak, lag = base.autocorrelation(np.asarray(signal))
    return {"autocorr_peak": peak, "autocorr_lag": lag}


def _base_matrix_selected(channels, channel_names, requested_names):
    """Vectorized uniform Base bank; return ``None`` for a general graph."""
    supported = {
        "mean_abs",
        "std",
        "iqr",
        "vel_mean_abs",
        "vel_std",
        "acc_mean_abs",
        "zero_cross",
        "spec_low",
        "spec_mid",
        "spec_high",
        "spec_dom",
    }
    ordinary = [name for name in requested_names if not name.startswith(("corr:", "vel_corr:"))]
    suffixes = {name.rsplit(":", 1)[1] for name in ordinary}
    if not suffixes.issubset(supported):
        return None
    lookup = {name: index for index, name in enumerate(channel_names)}
    if any(name.rsplit(":", 1)[0] not in lookup for name in ordinary):
        return None
    centered = channels - np.median(channels, axis=0, keepdims=True)
    velocity = np.diff(centered, axis=0)
    arrays = {}
    if "mean_abs" in suffixes:
        # Preserve the historical 1-D reduction order. Matrix reduction can
        # differ by >2e-5 on detector-degenerate, large-magnitude channels.
        arrays["mean_abs"] = np.asarray(
            [np.mean(np.abs(centered[:, index])) for index in range(centered.shape[1])]
        )
    standard_deviation = np.std(centered, axis=0)
    if "std" in suffixes:
        arrays["std"] = standard_deviation
    if "iqr" in suffixes:
        quartiles = np.percentile(centered, (25, 75), axis=0)
        arrays["iqr"] = quartiles[1] - quartiles[0]
    if "vel_mean_abs" in suffixes:
        arrays["vel_mean_abs"] = np.mean(np.abs(velocity), axis=0)
    if "vel_std" in suffixes:
        arrays["vel_std"] = np.std(velocity, axis=0)
    if "acc_mean_abs" in suffixes:
        arrays["acc_mean_abs"] = np.mean(np.abs(np.diff(velocity, axis=0)), axis=0)
    if "zero_cross" in suffixes:
        arrays["zero_cross"] = np.mean(
            np.signbit(centered[1:]) != np.signbit(centered[:-1]), axis=0
        )
    spectral_suffixes = suffixes & {"spec_low", "spec_mid", "spec_high", "spec_dom"}
    if spectral_suffixes:
        power = np.abs(np.fft.rfft(centered, axis=0)) ** 2
        power[0] = 0.0
        total = power.sum(axis=0) + 1e-8
        count = len(power)
        first = max(2, count // 6)
        second = max(3, count // 3)
        spectral = {
            "spec_low": power[1:first].sum(axis=0) / total,
            "spec_mid": power[first:second].sum(axis=0) / total,
            "spec_high": power[second:].sum(axis=0) / total,
            "spec_dom": np.argmax(power, axis=0) / max(count - 1, 1),
        }
        constant = standard_deviation < 1e-8
        for suffix in spectral_suffixes:
            current = np.asarray(spectral[suffix]).copy()
            current[constant] = 0.0
            arrays[suffix] = current
    values = {
        name: float(arrays[name.rsplit(":", 1)[1]][lookup[name.rsplit(":", 1)[0]]])
        for name in ordinary
    }
    for name in requested_names:
        if not name.startswith(("corr:", "vel_corr:")):
            continue
        velocity_mode = name.startswith("vel_corr:")
        left, right = name.split(":")[-2:]
        matrix = velocity if velocity_mode else centered
        values[name] = base.correlation(matrix[:, lookup[left]], matrix[:, lookup[right]])
    return np.nan_to_num(
        np.asarray([values[name] for name in requested_names], dtype=np.float32)
    )


def base_signature_selected(
    points,
    requested_names,
    local=None,
    common_subexpressions=True,
    precomputed_channels=None,
):
    """Exact subset of ``evaluate_three_style_newdata_strict.signature``."""
    if precomputed_channels is not None:
        channels, channel_names = precomputed_channels
    else:
        channels, channel_names = (
            base.relational_channels(points)
            if local is None
            else base.relational_channels_from_local(local)
        )
    if common_subexpressions:
        matrix_output = _base_matrix_selected(channels, channel_names, requested_names)
        if matrix_output is not None:
            return matrix_output
    lookup = {name: index for index, name in enumerate(channel_names)}
    centered = channels - np.median(channels, axis=0, keepdims=True)
    velocity = np.diff(centered, axis=0)
    feature_values = {}
    requests = {}
    for name in requested_names:
        if name.startswith("corr:") or name.startswith("vel_corr:"):
            velocity_mode = name.startswith("vel_corr:")
            fields = name.split(":")
            left, right = fields[-2:]
            left_values = (
                velocity[:, lookup[left]] if velocity_mode else centered[:, lookup[left]]
            )
            right_values = (
                velocity[:, lookup[right]] if velocity_mode else centered[:, lookup[right]]
            )
            feature_values[name] = base.correlation(left_values, right_values)
            continue
        channel, suffix = name.rsplit(":", 1)
        requests.setdefault(channel, []).append((name, suffix))
    for channel, entries in requests.items():
        signal = centered[:, lookup[channel]]
        suffixes = {suffix for _, suffix in entries}
        direct_suffixes = {
            suffix
            for suffix in suffixes
            if not suffix.startswith(("spec_", "autocorr_")) and suffix != "zero_cross"
        }
        if direct_suffixes:
            if common_subexpressions:
                # Base ``signal`` is already median-centered exactly as in the
                # original matrix-form signature.  Do not request another
                # median merely to evaluate mean absolute magnitude.
                remaining = direct_suffixes - {"mean_abs"}
                statistics = _statistics_selected(signal, remaining) if remaining else {}
                if "mean_abs" in direct_suffixes:
                    statistics["mean_abs"] = float(np.mean(np.abs(signal)))
            else:
                statistics = _statistics_selected_unshared(signal, direct_suffixes)
            for name, suffix in entries:
                if suffix in statistics:
                    feature_values[name] = statistics[suffix]
        if "zero_cross" in suffixes:
            # Base ``signature`` already centers each channel once.  A
            # second median subtraction can flip samples exactly at the
            # median and changes the count by 1/127.
            value = float(np.mean(np.signbit(signal[1:]) != np.signbit(signal[:-1])))
            for name, suffix in entries:
                if suffix == "zero_cross":
                    feature_values[name] = value
        if any(suffix.startswith("spec_") for suffix in suffixes):
            spectral = _spectral_map(signal)
            for name, suffix in entries:
                if suffix.startswith("spec_"):
                    feature_values[name] = spectral[suffix]
        if any(suffix.startswith("autocorr_") for suffix in suffixes):
            autocorrelation = _autocorrelation_map(signal)
            for name, suffix in entries:
                if suffix.startswith("autocorr_"):
                    feature_values[name] = autocorrelation[suffix]
    return np.nan_to_num(
        np.asarray([feature_values[name] for name in requested_names], dtype=np.float32)
    )


def _aggregate_selected_unshared(values, suffixes):
    """Compute only requested event aggregates, matching ``blink.aggregate``."""
    current = np.asarray(values, dtype=np.float64)
    if not len(current):
        return {suffix: 0.0 for suffix in suffixes}
    output = {}
    if "mean" in suffixes:
        output["mean"] = float(np.mean(current))
    if "std" in suffixes:
        output["std"] = float(np.std(current))
    if "median" in suffixes:
        output["median"] = float(np.median(current))
    if "iqr" in suffixes:
        output["iqr"] = float(np.percentile(current, 75) - np.percentile(current, 25))
    return output


def _aggregate_selected(values, suffixes):
    """Event aggregates with one shared quantile request."""
    current = np.asarray(values, dtype=np.float64)
    if not len(current):
        return {suffix: 0.0 for suffix in suffixes}
    output = {}
    if "mean" in suffixes:
        output["mean"] = float(np.mean(current))
    if "std" in suffixes:
        output["std"] = float(np.std(current))
    quantiles = set()
    if "median" in suffixes:
        quantiles.add(50)
    if "iqr" in suffixes:
        quantiles.update((25, 75))
    if quantiles:
        order = sorted(quantiles)
        values = np.atleast_1d(np.percentile(current, order))
        mapped = dict(zip(order, values))
        if "median" in suffixes:
            output["median"] = float(mapped[50])
        if "iqr" in suffixes:
            output["iqr"] = float(mapped[75] - mapped[25])
    return output


def _integer_threshold_events(closure):
    """Exact paper form of the historical 0.75 closure threshold.

    Scaling closure by four changes the comparison to ``4*q > 3`` and leaves
    every event boundary unchanged while eliminating a two-decimal constant.
    """
    combined = closure.mean(axis=1)
    active = blink.bridge_short_gaps(4 * combined > 3)
    starts, stops = blink.runs(active)
    valid = (stops - starts >= 2) & (stops - starts <= 20)
    return starts[valid], stops[valid], combined


def _blink_continuous_matrix_selected(channels, requests):
    """Evaluate selected continuous Blink statistics in one matrix pass."""
    supported = {
        "median",
        "std",
        "iqr",
        "p10",
        "p90",
        "vel_mean_abs",
        "vel_std",
        "vel_p90_abs",
        "acc_mean_abs",
        "jerk_mean_abs",
        "zero_cross_rate",
    }
    suffixes = {suffix for entries in requests.values() for _, suffix in entries}
    if not suffixes.issubset(supported):
        return None
    channel_names = list(requests)
    matrix = np.stack([channels[name] for name in channel_names], axis=1)
    lookup = {name: index for index, name in enumerate(channel_names)}
    quantile_levels = set()
    if suffixes & {"median", "zero_cross_rate"}:
        quantile_levels.add(50)
    if "p10" in suffixes:
        quantile_levels.add(10)
    if "p90" in suffixes:
        quantile_levels.add(90)
    if "iqr" in suffixes:
        quantile_levels.update((25, 75))
    quantile = {}
    if quantile_levels:
        order = sorted(quantile_levels)
        values = np.atleast_2d(np.percentile(matrix, order, axis=0))
        quantile = {level: values[index] for index, level in enumerate(order)}
    arrays = {}
    if "median" in suffixes:
        arrays["median"] = quantile[50]
    if "std" in suffixes:
        arrays["std"] = np.std(matrix, axis=0)
    if "iqr" in suffixes:
        arrays["iqr"] = quantile[75] - quantile[25]
    if "p10" in suffixes:
        arrays["p10"] = quantile[10]
    if "p90" in suffixes:
        arrays["p90"] = quantile[90]
    velocity_suffixes = suffixes & {"vel_mean_abs", "vel_std", "vel_p90_abs"}
    if velocity_suffixes:
        velocity = np.diff(matrix, axis=0)
        absolute_velocity = np.abs(velocity)
        if "vel_mean_abs" in suffixes:
            arrays["vel_mean_abs"] = np.mean(absolute_velocity, axis=0)
        if "vel_std" in suffixes:
            arrays["vel_std"] = np.std(velocity, axis=0)
        if "vel_p90_abs" in suffixes:
            arrays["vel_p90_abs"] = np.percentile(absolute_velocity, 90, axis=0)
    if suffixes & {"acc_mean_abs", "jerk_mean_abs"}:
        acceleration = np.diff(np.diff(matrix, axis=0), axis=0)
        if "acc_mean_abs" in suffixes:
            arrays["acc_mean_abs"] = np.mean(np.abs(acceleration), axis=0)
        if "jerk_mean_abs" in suffixes:
            arrays["jerk_mean_abs"] = np.mean(np.abs(np.diff(acceleration, axis=0)), axis=0)
    if "zero_cross_rate" in suffixes:
        centered = matrix - quantile[50][None]
        arrays["zero_cross_rate"] = np.mean(
            np.signbit(centered[1:]) != np.signbit(centered[:-1]), axis=0
        )
    output = {}
    for channel, entries in requests.items():
        column = lookup[channel]
        for feature, suffix in entries:
            output[feature] = float(arrays[suffix][column])
    return output


def _blink_values(closure, requested_names, common_subexpressions=True):
    requested = set(requested_names)
    values = {}
    mean = closure.mean(axis=1)
    asym = closure[:, 0] - closure[:, 1]
    channels = {
        "left": closure[:, 0],
        "right": closure[:, 1],
        "bilateral_mean": mean,
        "left_right_asym": asym,
    }

    continuous_requests = {}
    for feature in requested:
        if not feature.startswith("blink_continuous_"):
            continue
        prefix, suffix = feature.rsplit(":", 1)
        channel = prefix[len("blink_continuous_") :]
        continuous_requests.setdefault(channel, []).append((feature, suffix))
    matrix_continuous = (
        _blink_continuous_matrix_selected(channels, continuous_requests)
        if common_subexpressions and continuous_requests
        else None
    )
    if matrix_continuous is not None:
        values.update(matrix_continuous)
    else:
        for channel, entries in continuous_requests.items():
            engine = (
                _statistics_selected if common_subexpressions else _statistics_selected_unshared
            )
            statistics = engine(channels[channel], {suffix for _, suffix in entries})
            for feature, suffix in entries:
                values[feature] = statistics[suffix]

    # q is scaled by four, so all threshold comparisons use integers.
    threshold_tags = {"0p5": 2, "0p75": 3, "1p0": 4, "1p5": 6}
    scaled_mean = 4 * mean
    for tag, threshold in threshold_tags.items():
        prefix = f"blink_threshold_{tag}:"
        needed = [name for name in requested if name.startswith(prefix)]
        if not needed:
            continue
        active = blink.bridge_short_gaps(scaled_mean > threshold)
        suffixes = {name.rsplit(":", 1)[1] for name in needed}
        current = {}
        if "coverage" in suffixes:
            current["coverage"] = float(np.mean(active))
        if suffixes & {"rate", "duration_mean", "duration_std"}:
            starts, stops = blink.runs(active)
            if "rate" in suffixes:
                current["rate"] = len(starts) / max(len(mean) / blink.FPS, 1e-6)
            if suffixes & {"duration_mean", "duration_std"}:
                duration = (stops - starts) / blink.FPS
                if "duration_mean" in suffixes:
                    current["duration_mean"] = (
                        float(np.mean(duration)) if len(duration) else 0.0
                    )
                if "duration_std" in suffixes:
                    current["duration_std"] = float(np.std(duration)) if len(duration) else 0.0
        for name in needed:
            values[name] = current[name.rsplit(":", 1)[1]]

    event_requested = any(
        name.startswith(("blink_event", "blink_waveform")) for name in requested
    )
    if event_requested:
        starts, stops, combined = _integer_threshold_events(closure)
        base_event = {name for name in requested if name.startswith("blink_event:")}
        if "blink_event:rate" in base_event:
            values["blink_event:rate"] = len(starts) / max(len(combined) / blink.FPS, 1e-6)
        if base_event & {"blink_event:interval_mean", "blink_event:interval_cv"}:
            intervals = np.diff(starts) / blink.FPS
            if "blink_event:interval_mean" in base_event:
                values["blink_event:interval_mean"] = (
                    float(np.mean(intervals)) if len(intervals) else 0.0
                )
            if "blink_event:interval_cv" in base_event:
                values["blink_event:interval_cv"] = (
                    float(np.std(intervals) / max(np.mean(intervals), 1e-6))
                    if len(intervals)
                    else 0.0
                )
        metric_names = (
            "duration",
            "peak",
            "area",
            "time_to_peak",
            "closing_speed",
            "opening_speed",
            "closing_opening_ratio",
            "left_peak",
            "right_peak",
            "peak_asymmetry",
            "event_eye_correlation",
        )
        requested_metrics = {
            metric: {
                feature.rsplit(":", 1)[1]
                for feature in requested
                if feature.startswith(f"blink_event_{metric}:")
            }
            for metric in metric_names
        }
        requested_metrics = {
            metric: suffixes for metric, suffixes in requested_metrics.items() if suffixes
        }
        metrics = {name: [] for name in requested_metrics}
        waveforms = []
        waveform_requested = any(name.startswith("blink_waveform_") for name in requested)
        for start, stop in zip(starts, stops):
            begin, end = max(0, start - 2), min(len(closure), stop + 3)
            segment = closure[begin:end]
            if "duration" in metrics:
                metrics["duration"].append((stop - start) / blink.FPS)
            bilateral_needed = bool(
                set(metrics)
                & {
                    "peak",
                    "area",
                    "time_to_peak",
                    "closing_speed",
                    "opening_speed",
                    "closing_opening_ratio",
                }
            )
            bilateral = segment.mean(axis=1) if bilateral_needed else None
            if "peak" in metrics:
                metrics["peak"].append(float(np.max(bilateral)))
            if "area" in metrics:
                metrics["area"].append(float(np.maximum(bilateral, 0.0).sum() / blink.FPS))
            peak_position_needed = bool(
                set(metrics)
                & {
                    "time_to_peak",
                    "closing_speed",
                    "opening_speed",
                    "closing_opening_ratio",
                }
            )
            if peak_position_needed:
                peak_position = int(np.argmax(bilateral))
            if "time_to_peak" in metrics:
                metrics["time_to_peak"].append(peak_position / max(len(segment) - 1, 1))
            speed_needed = bool(
                set(metrics) & {"closing_speed", "opening_speed", "closing_opening_ratio"}
            )
            if speed_needed:
                velocity = np.diff(bilateral, prepend=bilateral[:1]) * blink.FPS
                closing = float(np.max(velocity[: peak_position + 1]))
                opening = float(abs(np.min(velocity[peak_position:])))
                if "closing_speed" in metrics:
                    metrics["closing_speed"].append(closing)
                if "opening_speed" in metrics:
                    metrics["opening_speed"].append(opening)
                if "closing_opening_ratio" in metrics:
                    metrics["closing_opening_ratio"].append(closing / max(opening, 1e-6))
            peak_needed = bool(set(metrics) & {"left_peak", "right_peak", "peak_asymmetry"})
            if peak_needed:
                left_peak, right_peak = np.max(segment, axis=0)
                if "left_peak" in metrics:
                    metrics["left_peak"].append(float(left_peak))
                if "right_peak" in metrics:
                    metrics["right_peak"].append(float(right_peak))
                if "peak_asymmetry" in metrics:
                    metrics["peak_asymmetry"].append(
                        float(
                            (left_peak - right_peak)
                            / max(abs(left_peak) + abs(right_peak), 1e-6)
                        )
                    )
            if "event_eye_correlation" in metrics:
                metrics["event_eye_correlation"].append(
                    blink.correlation(segment[:, 0], segment[:, 1])
                )
            if waveform_requested:
                waveforms.append(blink.resample(segment))
        for metric, current in metrics.items():
            aggregate_engine = (
                _aggregate_selected if common_subexpressions else _aggregate_selected_unshared
            )
            aggregate = aggregate_engine(current, requested_metrics[metric])
            for suffix in requested_metrics[metric]:
                values[f"blink_event_{metric}:{suffix}"] = aggregate[suffix]
        if waveform_requested:
            if waveforms:
                waveform = np.stack(waveforms)
                if common_subexpressions:
                    requested_channels = {
                        feature.rsplit(":", 1)[0][len("blink_waveform_") :].rsplit("_", 1)[0]
                        for feature in requested
                        if feature.startswith("blink_waveform_")
                    }
                    channel_values = {}
                    if "left" in requested_channels:
                        channel_values["left"] = waveform[:, :, 0]
                    if "right" in requested_channels:
                        channel_values["right"] = waveform[:, :, 1]
                    if "bilateral_mean" in requested_channels:
                        channel_values["bilateral_mean"] = waveform.mean(axis=2)
                    if "left_right_asym" in requested_channels:
                        channel_values["left_right_asym"] = (
                            waveform[:, :, 0] - waveform[:, :, 1]
                        )
                    waveform_mean = {
                        name: value.mean(axis=0) for name, value in channel_values.items()
                    }
                    waveform_std = {
                        name: value.std(axis=0) for name, value in channel_values.items()
                    }
                else:
                    waveform_channels = np.stack(
                        [
                            waveform[:, :, 0],
                            waveform[:, :, 1],
                            waveform.mean(axis=2),
                            waveform[:, :, 0] - waveform[:, :, 1],
                        ],
                        axis=2,
                    )
                    waveform_mean = waveform_channels.mean(axis=0)
                    waveform_std = waveform_channels.std(axis=0)
            else:
                if common_subexpressions:
                    requested_channels = {
                        feature.rsplit(":", 1)[0][len("blink_waveform_") :].rsplit("_", 1)[0]
                        for feature in requested
                        if feature.startswith("blink_waveform_")
                    }
                    waveform_mean = {
                        name: np.zeros(blink.WAVEFORM_SAMPLES, dtype=np.float32)
                        for name in requested_channels
                    }
                    waveform_std = {
                        name: np.zeros(blink.WAVEFORM_SAMPLES, dtype=np.float32)
                        for name in requested_channels
                    }
                else:
                    waveform_mean = np.zeros((blink.WAVEFORM_SAMPLES, 4), dtype=np.float32)
                    waveform_std = np.zeros_like(waveform_mean)
            channel_index = {"left": 0, "right": 1, "bilateral_mean": 2, "left_right_asym": 3}
            for feature in requested:
                if not feature.startswith("blink_waveform_"):
                    continue
                prefix, suffix = feature.rsplit(":", 1)
                body = prefix[len("blink_waveform_") :]
                channel, sample = body.rsplit("_", 1)
                matrix = waveform_mean if suffix == "mean" else waveform_std
                values[feature] = float(
                    matrix[channel][int(sample)]
                    if common_subexpressions
                    else matrix[int(sample), channel_index[channel]]
                )

    bilateral_names = {
        "blink_bilateral:correlation_peak",
        "blink_bilateral:correlation_lag",
        "blink_bilateral:velocity_correlation_peak",
        "blink_bilateral:velocity_correlation_lag",
    }
    if requested & bilateral_names:
        velocity = np.diff(closure, axis=0)
        peak, lag = blink.lead_lag(closure[:, 0], closure[:, 1])
        velocity_peak, velocity_lag = blink.lead_lag(velocity[:, 0], velocity[:, 1])
        values.update(
            {
                "blink_bilateral:correlation_peak": peak,
                "blink_bilateral:correlation_lag": lag,
                "blink_bilateral:velocity_correlation_peak": velocity_peak,
                "blink_bilateral:velocity_correlation_lag": velocity_lag,
            }
        )

    for feature in requested:
        if feature.startswith("blink_autocorrelation:") or feature.startswith(
            "blink_speed_autocorrelation:"
        ):
            lag = int(feature.rsplit(":", 1)[1])
            speed_mode = feature.startswith("blink_speed_")
            signal = np.abs(np.diff(mean)) if speed_mode else mean
            values[feature] = (
                blink.correlation(signal[:-lag], signal[lag:]) if len(signal) > lag else 0.0
            )
    missing = [name for name in requested_names if name not in values]
    if missing:
        raise KeyError(f"unimplemented compiled blink features: {missing[:5]}")
    return np.nan_to_num(
        np.asarray([values[name] for name in requested_names], dtype=np.float32)
    )


def blink_signature_selected(
    points, requested_names, local=None, aperture=None, common_subexpressions=True,
    *, segment_frames=base.CLIP_LEN,
):
    if aperture is not None:
        closure = blink.eye_closure_from_aperture(
            aperture, common_subexpressions=common_subexpressions
        )
    elif local is not None:
        closure = blink.eye_closure_from_local(
            local, common_subexpressions=common_subexpressions
        )
    else:
        closure = blink.eye_closure(points)
    local_names = [name for name in requested_names if not name.startswith("blink_global_")]
    global_names = [name for name in requested_names if name.startswith("blink_global_")]
    global_local = ["blink_" + name[len("blink_global_") :] for name in global_names]
    global_values = (
        _blink_values(closure, global_local, common_subexpressions)
        if global_local
        else np.empty(0)
    )
    global_map = dict(zip(global_names, global_values))
    rows = []
    for window in locked.twelve_windows(closure, segment_frames):
        local_values = (
            _blink_values(window, local_names, common_subexpressions)
            if local_names
            else np.empty(0)
        )
        local_map = dict(zip(local_names, local_values))
        rows.append(
            np.asarray(
                [
                    local_map[name] if name in local_map else global_map[name]
                    for name in requested_names
                ],
                dtype=np.float32,
            )
        )
    return np.stack(rows)


def extract(points, base_names, blink_names, *, segment_frames=base.CLIP_LEN):
    """Compiled graph with one shared raw-point local-frame computation."""
    local = base.local_frame(points)
    channels, channel_names = base.relational_channels_from_local(local)
    channel_lookup = {name: index for index, name in enumerate(channel_names)}
    eye_aperture = channels[
        :,
        [
            channel_lookup["left_eye_open"],
            channel_lookup["right_eye_open"],
        ],
    ]
    eye_width = channels[
        :,
        [
            channel_lookup["left_eye_width"],
            channel_lookup["right_eye_width"],
        ],
    ]
    # Base historically floors widths at 1e-6, whereas Blink uses 1e-5.
    # Reuse the aperture only when those definitions are provably identical;
    # detector-degenerate frames take the exact legacy geometry path.
    blink_geometry = (
        {"aperture": eye_aperture} if np.all(eye_width >= 1e-5) else {"local": local}
    )
    channel_windows = locked.twelve_windows(channels, segment_frames)
    base_rows = np.stack(
        [
            base_signature_selected(
                None,
                base_names,
                precomputed_channels=(channel_window, channel_names),
            )
            for channel_window in channel_windows
        ]
    )
    return (
        base_rows.astype(np.float32),
        blink_signature_selected(
            points, blink_names, segment_frames=segment_frames, **blink_geometry
        ).astype(np.float32),
    )
