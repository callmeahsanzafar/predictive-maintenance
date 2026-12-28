"""Synthetic machine sensor data generator (LABELLED SYNTHETIC DATA).

Simulates hourly readings for a fleet of machines. Each machine normally
runs in a stable regime; some machines develop a degradation ramp (rising
temperature / vibration / current, falling pressure stability) in the hours
before a failure event. The label is 1 for readings within the warning
horizon before a failure, which is the prediction target.

This data is invented for development and teaching. Metrics measured on it
do not transfer to any real plant; a real deployment needs real labelled
maintenance history (see README, Evaluation plan).
"""
from __future__ import annotations

import csv
import os

import numpy as np

SENSORS = ["temperature_c", "vibration_mm_s", "pressure_bar",
           "rpm", "current_a", "humidity_pct"]
WARNING_HORIZON_HOURS = 24


def generate(n_machines: int = 20, hours: int = 720,
             seed: int = 7) -> list[dict]:
    """Return rows: machine_id, hour, sensors..., label, hours_to_failure."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for machine in range(n_machines):
        # Per-machine operating point so a model cannot memorise one baseline.
        base_temp = rng.uniform(58, 72)
        base_vib = rng.uniform(1.8, 3.2)
        base_pressure = rng.uniform(5.5, 7.5)
        base_rpm = rng.uniform(1400, 1600)
        base_current = rng.uniform(18, 26)
        # Roughly two thirds of machines fail once in the window.
        failure_hour = (int(rng.integers(300, hours - 5))
                        if rng.random() < 0.7 else None)
        # Degradation strength varies: some failures are subtle, and some
        # healthy machines run hot / rough, so classes genuinely overlap.
        wear_scale = rng.uniform(0.55, 1.25)
        wear = 0.0
        for hour in range(hours):
            daily = np.sin(2 * np.pi * (hour % 24) / 24.0)
            if failure_hour is not None:
                hours_to_failure = failure_hour - hour
                if hours_to_failure < 0:
                    break  # machine is down / removed after failure
                # Degradation accelerates inside ~72 h of failure.
                if hours_to_failure <= 72:
                    wear = (72 - hours_to_failure) / 72.0
                    wear = wear ** 1.6
            else:
                hours_to_failure = -1
                wear = 0.15 * hour / hours  # slow ageing, no failure
            # Occasional benign transients (load change, door opened, ...)
            # create false-alarm pressure for any detector.
            transient = 1.0 if rng.random() < 0.006 else 0.0
            w = wear * wear_scale
            temp = (base_temp + 3 * daily + 16 * w + 5 * transient
                    + rng.normal(0, 1.6))
            vib = (base_vib + 0.3 * daily + 4.5 * w + 1.8 * transient
                   + rng.normal(0, 0.35))
            pressure = (base_pressure - 1.1 * w
                        + rng.normal(0, 0.12 + 0.35 * w))
            rpm = base_rpm - 90 * w + rng.normal(0, 22)
            current = (base_current + 1.5 * daily + 7 * w
                       + 3 * transient + rng.normal(0, 0.8))
            humidity = 45 + 8 * np.sin(2 * np.pi * hour / (24 * 7)) \
                + rng.normal(0, 2.5)
            label = int(0 <= hours_to_failure <= WARNING_HORIZON_HOURS)
            rows.append({
                "machine_id": machine, "hour": hour,
                "temperature_c": round(float(temp), 3),
                "vibration_mm_s": round(float(max(vib, 0.05)), 3),
                "pressure_bar": round(float(pressure), 3),
                "rpm": round(float(rpm), 2),
                "current_a": round(float(current), 3),
                "humidity_pct": round(float(humidity), 2),
                "hours_to_failure": int(hours_to_failure),
                "label": label,
            })
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data = generate()
    out = os.path.join(here, "output", "synthetic_sensor_data.csv")
    write_csv(data, out)
    positives = sum(r["label"] for r in data)
    print(f"SYNTHETIC data: {len(data)} rows, {positives} positive "
          f"({positives / len(data):.1%}) -> {out}")
