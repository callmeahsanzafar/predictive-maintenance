"""Feature engineering over sensor time series.

For each machine (in time order) and each sensor we compute the current
value, rolling mean/std over the last 6 and 24 hours, the 6-hour trend
(slope), and the deviation from that machine's own early baseline. Rolling
windows use only current and past readings, so no future information leaks
into a prediction made at that hour.
"""
from __future__ import annotations

import numpy as np

from generate_data import SENSORS

BASELINE_HOURS = 72


def _rolling(values: np.ndarray, window: int, fn) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    cumsum = np.concatenate([[0.0], np.cumsum(values)])
    cumsum_sq = np.concatenate([[0.0], np.cumsum(values ** 2)])
    for i in range(len(values)):
        start = max(0, i - window + 1)
        n = i - start + 1
        if fn == "mean":
            out[i] = (cumsum[i + 1] - cumsum[start]) / n
        else:  # std
            mean = (cumsum[i + 1] - cumsum[start]) / n
            var = max((cumsum_sq[i + 1] - cumsum_sq[start]) / n - mean ** 2, 0.0)
            out[i] = np.sqrt(var)
    return out


def _slope(values: np.ndarray, window: int = 6) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float64)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        segment = values[start:i + 1]
        if len(segment) < 2:
            continue
        x = np.arange(len(segment), dtype=np.float64)
        out[i] = np.polyfit(x, segment, 1)[0]
    return out


def build_features(rows: list[dict]) -> tuple[np.ndarray, np.ndarray,
                                               list[str], list[dict]]:
    """Return (X, y, feature_names, kept_rows).

    The first BASELINE_HOURS of each machine are used only to establish its
    baseline and are not emitted as training examples.
    """
    machines: dict[int, list[dict]] = {}
    for row in rows:
        machines.setdefault(row["machine_id"], []).append(row)

    feature_names: list[str] = []
    for sensor in SENSORS:
        feature_names += [sensor, f"{sensor}_mean6", f"{sensor}_std6",
                          f"{sensor}_mean24", f"{sensor}_slope6",
                          f"{sensor}_dev_baseline"]
    # No time-of-day feature: degradation has no causal link to the clock,
    # and including it invites the model to memorise daily-cycle artefacts.

    X_rows, y_values, kept = [], [], []
    for machine_id in sorted(machines):
        series = sorted(machines[machine_id], key=lambda r: r["hour"])
        per_sensor = {}
        for sensor in SENSORS:
            values = np.array([r[sensor] for r in series], dtype=np.float64)
            baseline = values[:BASELINE_HOURS].mean()
            per_sensor[sensor] = (
                values,
                _rolling(values, 6, "mean"),
                _rolling(values, 6, "std"),
                _rolling(values, 24, "mean"),
                _slope(values, 6),
                values - baseline,
            )
        for i, row in enumerate(series):
            if i < BASELINE_HOURS:
                continue
            feats: list[float] = []
            for sensor in SENSORS:
                feats.extend(float(col[i]) for col in per_sensor[sensor])
            X_rows.append(feats)
            y_values.append(row["label"])
            kept.append(row)
    return (np.array(X_rows, dtype=np.float64),
            np.array(y_values, dtype=np.int64), feature_names, kept)
