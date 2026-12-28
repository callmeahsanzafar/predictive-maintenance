"""Self-contained HTML dashboard with inline SVG charts (offline, no assets)."""
from __future__ import annotations

import html


def _esc(value) -> str:
    return html.escape(str(value))


def _line_chart(series: list[tuple[str, list[float], str]], width: int = 860,
                height: int = 220, y_label: str = "") -> str:
    """series: (name, values, colour). Values are scaled per-chart."""
    all_values = [v for _, vals, _ in series for v in vals] or [0.0, 1.0]
    lo, hi = min(all_values), max(all_values)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    pad = 34
    polylines = []
    for name, vals, colour in series:
        if len(vals) < 2:
            continue
        step = max(1, len(vals) // 400)  # downsample for a light file
        sampled = vals[::step]
        points = []
        for i, v in enumerate(sampled):
            x = pad + (width - 2 * pad) * i / max(len(sampled) - 1, 1)
            y = height - pad - (height - 2 * pad) * (v - lo) / (hi - lo)
            points.append(f"{x:.1f},{y:.1f}")
        polylines.append(
            f"<polyline fill='none' stroke='{colour}' stroke-width='1.6' "
            f"points='{' '.join(points)}'><title>{_esc(name)}</title></polyline>")
    legend = " &nbsp; ".join(
        f"<span style='color:{c}'>&#9644; {_esc(n)}</span>"
        for n, _, c in series)
    return (f"<div>{legend}</div><svg width='{width}' height='{height}' "
            f"style='background:#fafafa;border:1px solid #ddd'>"
            f"<text x='4' y='14' font-size='11'>{_esc(y_label)} "
            f"[{lo:.2f} .. {hi:.2f}]</text>{''.join(polylines)}</svg>")


def render_dashboard(metrics: dict, baseline_metrics: dict,
                     top_features: list[dict], example: dict,
                     data_note: str) -> str:
    c = metrics["confusion"]
    feature_rows = "".join(
        f"<tr><td>{_esc(f['feature'])}</td><td>{f['weight']:+.3f}</td></tr>"
        for f in top_features)
    risk_chart = _line_chart(
        [("predicted failure risk (24 h horizon)", example["risk"], "#b42318"),
         ("true warning label", [float(v) for v in example["label"]], "#1a7f37")],
        y_label="risk / label")
    sensor_chart = _line_chart(
        [("temperature_c (scaled in chart)", example["temperature_c"], "#b58900"),
         ("vibration_mm_s x10", [v * 10 for v in example["vibration_mm_s"]],
          "#175cd3")],
        y_label="sensor")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Predictive Maintenance Dashboard (Synthetic Data)</title>
<style>body{{font-family:system-ui,Arial,sans-serif;margin:2rem;color:#1c1c1c}}
table{{border-collapse:collapse;margin:1rem 0}}th,td{{border:1px solid #ccc;
padding:.45rem .7rem;text-align:left}}th{{background:#f0f0f0}}
.note{{background:#fff8e1;border:1px solid #e0c36a;padding:.8rem;
border-radius:6px}}</style></head><body>
<h1>Predictive Maintenance Dashboard</h1>
<p class="note"><b>Data honesty:</b> {_esc(data_note)}</p>
<h2>Held-out evaluation (machines never seen in training)</h2>
<table>
<tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th>
<th>Accuracy</th><th>ROC-AUC</th></tr>
<tr><td>Logistic regression (NumPy)</td><td>{metrics['precision']:.3f}</td>
<td>{metrics['recall']:.3f}</td><td>{metrics['f1']:.3f}</td>
<td>{metrics['accuracy']:.3f}</td><td>{metrics.get('roc_auc', 0):.3f}</td></tr>
<tr><td>Rule baseline (vibration &gt; 5 mm/s)</td>
<td>{baseline_metrics['precision']:.3f}</td>
<td>{baseline_metrics['recall']:.3f}</td><td>{baseline_metrics['f1']:.3f}</td>
<td>{baseline_metrics['accuracy']:.3f}</td><td>-</td></tr>
</table>
<p>Confusion matrix (learned model): TP={c['tp']}, FP={c['fp']},
TN={c['tn']}, FN={c['fn']}. Accuracy alone is misleading here because
warning hours are rare; precision/recall/F1 are the headline metrics.</p>
<h2>Example held-out machine {_esc(example['machine_id'])}: risk over time</h2>
{risk_chart}
<h2>Same machine: temperature and vibration</h2>
{sensor_chart}
<h2>Strongest model features (standardised weights)</h2>
<table><tr><th>Feature</th><th>Weight</th></tr>{feature_rows}</table>
<p>Positive weight = higher feature value raises predicted failure risk.
Weights describe this synthetic dataset, not physics.</p>
</body></html>
"""
