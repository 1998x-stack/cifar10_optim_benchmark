"""
HTML report generator for both optimizer comparison and ablation study.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Union


def _fmt_lr(val: Union[float, str]) -> str:
    """Format LR value, handling both float and string fallback."""
    if isinstance(val, (int, float)):
        return f"{val:.2e}"
    return str(val)

from .figures import (
    build_val_acc_figure,
    build_train_loss_figure,
    build_best_acc_bar,
    build_throughput_chart,
    build_ranking_table,
    build_batch_size_vs_accuracy,
    build_batch_size_vs_accuracy_grouped_by_warmup,
    build_accuracy_gap_chart,
    build_warmup_lr_curves,
    build_ablation_heatmap,
    build_convergence_speed_comparison,
    build_ablation_comparison_dashboard,
)


def generate_report(snapshot: dict, output_path: str, report_type: str = "auto") -> None:
    """
    Generate a standalone HTML report.

    Args:
        snapshot: MetricsStore snapshot dict.
        output_path: Where to write the HTML file.
        report_type: 'optimizer', 'ablation', or 'auto' (auto-detect based on metadata).
    """
    if report_type == "auto":
        # Check if any entries have ablation metadata
        has_ablation_meta = any(
            data.get("metadata", {}) for data in snapshot.values()
        )
        report_type = "ablation" if has_ablation_meta else "optimizer"

    if report_type == "ablation":
        _generate_ablation_report(snapshot, output_path)
    else:
        _generate_optimizer_report(snapshot, output_path)


def _generate_optimizer_report(snapshot: dict, output_path: str) -> None:
    """Standard optimizer comparison report."""
    sections = []
    for fig_fn in [
        build_val_acc_figure,
        build_train_loss_figure,
        build_best_acc_bar,
        build_throughput_chart,
        build_ranking_table,
    ]:
        fig = fig_fn(snapshot)
        sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    body = "\n".join(f'<div class="chart">{s}</div>' for s in sections)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CIFAR-10 Optimizer Benchmark Report</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 1200px; margin: 0 auto; padding: 20px; background: #f8f9fa; }}
  h1 {{ color: #333; }}
  .chart {{ margin-bottom: 40px; background: white; padding: 20px; border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
</style>
</head>
<body>
<h1>CIFAR-10 Optimizer Benchmark</h1>
<p>Generated: {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>
{body}
</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(html)
    print(f"Report saved: {output_path}")


def _generate_ablation_report(snapshot: dict, output_path: str) -> None:
    """Ablation study report with paper-contextual charts."""
    sections = []

    # 1. Overview dashboard (4-panel)
    fig = build_ablation_comparison_dashboard(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 2. Batch size vs accuracy (by scaling strategy)
    fig = build_batch_size_vs_accuracy(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 3. Batch size vs accuracy (grouped by warmup)
    fig = build_batch_size_vs_accuracy_grouped_by_warmup(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 4. Accuracy gap
    fig = build_accuracy_gap_chart(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 5. Convergence speed
    fig = build_convergence_speed_comparison(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 6. Heatmap
    fig = build_ablation_heatmap(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 7. Warmup curves
    fig = build_warmup_lr_curves(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # 8. Standard val/train curves
    fig = build_val_acc_figure(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    fig = build_train_loss_figure(snapshot)
    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    # Build ablation summary table from metadata
    summary_rows = []
    for name, data in snapshot.items():
        meta = data.get("metadata", {})
        val_entries = data.get("val", [])
        best_val = max((e.get("acc", 0) for e in val_entries), default=0.0)
        train_entries = data.get("train", [])
        epochs_trained = len(train_entries)

        summary_rows.append(f"""<tr>
            <td>{name}</td>
            <td>{meta.get('batch_size', '?')}</td>
            <td>{_fmt_lr(meta.get('effective_lr', '?'))}</td>
            <td>{meta.get('lr_scaling', '?')}</td>
            <td>{meta.get('warmup', '?')}</td>
            <td>{meta.get('warmup_steps', 0)}</td>
            <td>{best_val:.2f}%</td>
            <td>{epochs_trained}</td>
        </tr>""")

    summary_table = """
    <h2>Ablation Configurations & Results</h2>
    <table>
        <tr>
            <th>Name</th><th>Batch Size</th><th>Effective LR</th>
            <th>LR Scaling</th><th>Warmup</th><th>Warmup Steps</th>
            <th>Best Val Acc</th><th>Epochs</th>
        </tr>
    """ + "\n".join(summary_rows) + "</table>"

    body = "\n".join(f'<div class="chart">{s}</div>' for s in sections)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ablation Study Report — Accurate, Large Minibatch SGD</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 1400px; margin: 0 auto; padding: 20px; background: #f8f9fa; }}
  h1, h2 {{ color: #333; }}
  h2 {{ border-bottom: 2px solid #ddd; padding-bottom: 8px; margin-top: 40px; }}
  .chart {{ margin-bottom: 40px; background: white; padding: 20px; border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  table {{ width: 100%; border-collapse: collapse; margin: 20px 0; background: white;
           border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  th {{ background: #4a5568; color: white; padding: 12px; text-align: left; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; }}
  tr:hover {{ background: #f7fafc; }}
  .intro {{ background: #ebf4ff; padding: 20px; border-radius: 8px; margin: 20px 0;
            border-left: 4px solid #4299e1; }}
  .intro code {{ background: #e2e8f0; padding: 2px 6px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Ablation Study — Accurate, Large Minibatch SGD</h1>
<p><em>Goyal et al., CVPR 2017 — Replicated on CIFAR-10</em></p>
<p>Generated: {datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")}</p>

<div class="intro">
<h3>🔬 What This Ablation Study Tests</h3>
<p>This study validates three core findings from the paper:</p>
<ol>
  <li><strong>Linear Scaling Rule:</strong> When batch size increases by k×, LR should increase by k× (vs. keeping LR constant)</li>
  <li><strong>LR Warmup:</strong> A linear warmup phase prevents early divergence at large batch sizes</li>
  <li><strong>Combined Effect:</strong> Linear scaling + warmup achieves the same accuracy as small-batch training</li>
</ol>
<p><strong>Baseline:</strong> batch_size=128, LR=0.001, CosineAnnealingLR, SGD+Momentum</p>
</div>

{body}
{summary_table}
</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(html)
    print(f"Ablation report saved: {output_path}")
