"""
Plotly visualization figures for both optimizer comparison and ablation study.

Includes:
  - Standard: val accuracy, train loss, best acc bar, throughput, ranking
  - Ablation: batch size vs final accuracy (with/without scaling), warmup LR curves,
              convergence speed comparison, batch size + scaling interaction heatmap
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
]

_OPT_COLOR_MAP: dict[str, str] = {}
_color_idx = 0


def _color_for(name: str) -> str:
    global _color_idx
    if name not in _OPT_COLOR_MAP:
        _OPT_COLOR_MAP[name] = COLORS[_color_idx % len(COLORS)]
        _color_idx += 1
    return _OPT_COLOR_MAP[name]


def _reset_colors():
    global _color_idx, _OPT_COLOR_MAP
    _color_idx = 0
    _OPT_COLOR_MAP = {}


def _get_metadata(data: dict, key: str, default=None):
    """Safely get metadata from a snapshot entry."""
    meta = data.get("metadata", {})
    if meta:
        return meta.get(key, default)
    return default


# ═══════════════════════════════════════════════════════════════
# STANDARD CHARTS (from original benchmark)
# ═══════════════════════════════════════════════════════════════

def build_val_acc_figure(snapshot: dict, title: str = "Validation Accuracy") -> go.Figure:
    fig = go.Figure()
    for opt_name, data in snapshot.items():
        val_entries = data.get("val", [])
        if not val_entries:
            continue
        epochs = [e["epoch"] for e in val_entries]
        accs = [e["acc"] for e in val_entries]
        fig.add_trace(go.Scatter(
            x=epochs, y=accs, mode="lines+markers",
            name=opt_name, line=dict(color=_color_for(opt_name)),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Epoch",
        yaxis_title="Accuracy (%)",
        hovermode="x unified",
    )
    return fig


def build_train_loss_figure(snapshot: dict, title: str = "Training Loss") -> go.Figure:
    fig = go.Figure()
    for opt_name, data in snapshot.items():
        train_entries = data.get("train", [])
        if not train_entries:
            continue
        epochs = [e["epoch"] for e in train_entries]
        losses = [e["loss"] for e in train_entries]
        fig.add_trace(go.Scatter(
            x=epochs, y=losses, mode="lines+markers",
            name=opt_name, line=dict(color=_color_for(opt_name)),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Epoch",
        yaxis_title="Loss",
        hovermode="x unified",
    )
    return fig


def build_best_acc_bar(snapshot: dict, title: str = "Best Validation Accuracy") -> go.Figure:
    names = []
    best_vals = []
    for opt_name, data in snapshot.items():
        val_entries = data.get("val", [])
        best = max((e["acc"] for e in val_entries), default=0.0)
        names.append(opt_name)
        best_vals.append(round(best, 2))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=best_vals,
        marker_color=[_color_for(n) for n in names],
        text=best_vals, textposition="outside",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Experiment",
        yaxis_title="Accuracy (%)",
    )
    return fig


def build_throughput_chart(snapshot: dict, title: str = "Training Throughput") -> go.Figure:
    names = []
    throughputs = []
    for opt_name, data in snapshot.items():
        train_entries = data.get("train", [])
        avg = 0.0
        if train_entries:
            avg = sum(e.get("throughput", 0.0) for e in train_entries) / len(train_entries)
        names.append(opt_name)
        throughputs.append(round(avg, 1))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=throughputs, orientation="h",
        marker_color=[_color_for(n) for n in names],
        text=throughputs, textposition="outside",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Throughput (batches/sec)",
    )
    return fig


def build_ranking_table(snapshot: dict) -> go.Figure:
    rows = []
    for opt_name, data in snapshot.items():
        val_entries = data.get("val", [])
        best_val = max((e["acc"] for e in val_entries), default=0.0)
        test_acc = data.get("test_acc", "N/A")
        rows.append((opt_name, round(best_val, 2), test_acc))

    rows.sort(key=lambda r: r[1], reverse=True)
    for i, row in enumerate(rows):
        rows[i] = (i + 1,) + row

    fig = go.Figure()
    fig.add_trace(go.Table(
        header=dict(values=["Rank", "Experiment", "Best Val Acc (%)", "Test Acc (%)"]),
        cells=dict(values=[[r[0] for r in rows], [r[1] for r in rows],
                           [r[2] for r in rows], [r[3] for r in rows]]),
    ))
    fig.update_layout(title="Ranking Table")
    return fig


# ═══════════════════════════════════════════════════════════════
# ABLATION-SPECIFIC CHARTS — Goyal et al. study
# ═══════════════════════════════════════════════════════════════

def build_batch_size_vs_accuracy(
    snapshot: dict,
    title: str = "Batch Size vs Final Accuracy (by LR Scaling Strategy)",
) -> go.Figure:
    """
    For each ablation cell, extract batch_size and best_val_acc.
    Group by LR scaling strategy (scaled, unscaled, sqrt).
    Markers show warmup vs no-warmup.
    """
    fig = go.Figure()

    # Parse data: organize by scaling strategy
    groups: dict[str, list] = {}
    for opt_name, data in snapshot.items():
        meta = data.get("metadata", {})
        batch_size = meta.get("batch_size")
        if batch_size is None:
            continue
        lr_scaling = meta.get("lr_scaling", "unknown")
        warmup = meta.get("warmup", "unknown")
        val_entries = data.get("val", [])
        best_val = max((e.get("acc", 0) for e in val_entries), default=0.0)

        key = f"{lr_scaling}"
        if key not in groups:
            groups[key] = {"x": [], "y": [], "text": [], "warmup_types": set()}
        groups[key]["x"].append(batch_size)
        groups[key]["y"].append(best_val)
        groups[key]["text"].append(warmup)
        groups[key]["warmup_types"].add(warmup)

    # Sort by batch size for line chart
    for g in groups.values():
        zipped = sorted(zip(g["x"], g["y"], g["text"]))
        g["x"], g["y"], g["text"] = zip(*zipped) if zipped else ([], [], [])

    # Plot one line per scaling strategy
    markers = ["circle", "diamond", "square", "x"]
    for i, (strategy, g) in enumerate(sorted(groups.items())):
        color = _color_for(f"lr={strategy}")
        fig.add_trace(go.Scatter(
            x=list(g["x"]), y=list(g["y"]),
            mode="lines+markers",
            name=f"LR: {strategy}",
            line=dict(color=color, dash="dash" if "unscaled" in strategy else "solid"),
            marker=dict(
                symbol=markers[i % len(markers)],
                size=10,
                color=color,
            ),
            text=[f"bs={x}<br>wu={t}<br>acc={y:.2f}%"
                  for x, y, t in zip(g["x"], g["y"], g["text"])],
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Batch Size",
        yaxis_title="Best Validation Accuracy (%)",
        xaxis=dict(type="log", tickvals=[128, 256, 512, 1024]),
        hovermode="x unified",
    )
    return fig


def build_batch_size_vs_accuracy_grouped_by_warmup(
    snapshot: dict,
    title: str = "Batch Size vs Accuracy (by Warmup Strategy)",
) -> go.Figure:
    """Group by warmup strategy, color by scaling rule."""
    fig = go.Figure()

    groups: dict[str, list] = {}
    for opt_name, data in snapshot.items():
        meta = data.get("metadata", {})
        batch_size = meta.get("batch_size")
        if batch_size is None:
            continue
        warmup = meta.get("warmup", "unknown")
        lr_scaling = meta.get("lr_scaling", "unknown")
        val_entries = data.get("val", [])
        best_val = max((e.get("acc", 0) for e in val_entries), default=0.0)

        key = f"wu={warmup}|lr={lr_scaling}"
        if key not in groups:
            groups[key] = {"x": [], "y": [], "label": f"{warmup} / {lr_scaling}", "wu": warmup}
        groups[key]["x"].append(batch_size)
        groups[key]["y"].append(best_val)

    for g in groups.values():
        zipped = sorted(zip(g["x"], g["y"]))
        g["x"], g["y"] = zip(*zipped) if zipped else ([], [])

    markers = ["circle", "diamond", "square", "triangle-up", "x"]
    for i, (key, g) in enumerate(sorted(groups.items())):
        color = _color_for(g["label"])
        fig.add_trace(go.Scatter(
            x=list(g["x"]), y=list(g["y"]),
            mode="lines+markers",
            name=g["label"],
            line=dict(color=color, dash="dash" if "unscaled" in g.get("wu", "") else "solid"),
            marker=dict(symbol=markers[i % len(markers)], size=9, color=color),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Batch Size",
        yaxis_title="Best Validation Accuracy (%)",
        xaxis=dict(type="log", tickvals=[128, 256, 512, 1024]),
        hovermode="x unified",
    )
    return fig


def build_accuracy_gap_chart(
    snapshot: dict,
    baseline_name: str = "bs128_scaled_no_wu",
    title: str = "Accuracy Gap vs Baseline (bs=128, scaled LR, no warmup)",
) -> go.Figure:
    """
    Show Δaccuracy relative to a baseline configuration.
    This directly visualizes the "no loss of accuracy at larger batch sizes" claim.
    """
    baseline_acc = 0.0
    baseline_data = snapshot.get(baseline_name, {})
    val_entries = baseline_data.get("val", [])
    if val_entries:
        baseline_acc = max((e.get("acc", 0) for e in val_entries), default=0.0)

    if baseline_acc == 0.0:
        # Try to find any baseline with bs=128
        for name, data in snapshot.items():
            meta = data.get("metadata", {})
            if meta.get("batch_size") == 128:
                val_entries = data.get("val", [])
                if val_entries:
                    baseline_acc = max((e.get("acc", 0) for e in val_entries), default=0.0)
                    break

    fig = go.Figure()
    names, gaps, colors = [], [], []

    for opt_name, data in snapshot.items():
        meta = data.get("metadata", {})
        batch_size = meta.get("batch_size")
        lr_scaling = meta.get("lr_scaling", "unknown")
        warmup = meta.get("warmup", "unknown")
        val_entries = data.get("val", [])
        best_val = max((e.get("acc", 0) for e in val_entries), default=0.0)
        gap = best_val - baseline_acc

        short_name = f"bs={batch_size} lr={lr_scaling} wu={warmup}"
        names.append(short_name)
        gaps.append(round(gap, 2))
        colors.append(_color_for(f"{batch_size}"))

    fig.add_trace(go.Bar(
        x=names, y=gaps,
        marker_color=["#4CAF50" if g >= 0 else "#f44336" for g in gaps],
        text=[f"{g:+.2f}%" for g in gaps],
        textposition="outside",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=title,
        xaxis_title="Configuration",
        yaxis_title="Δ Accuracy (%)",
        xaxis_tickangle=-45,
    )
    return fig


def build_warmup_lr_curves(snapshot: dict) -> go.Figure:
    """
    Show LR schedule during warmup for ablation cells that use warmup.
    """
    fig = go.Figure()

    for opt_name, data in snapshot.items():
        meta = data.get("metadata", {})
        warmup_steps = meta.get("warmup_steps", 0) or 0
        if warmup_steps == 0:
            continue

        batch_size = meta.get("batch_size", "?")
        lr_scaling = meta.get("lr_scaling", "?")
        warmup_strat = meta.get("warmup", "?")

        # Construct ideal warmup curve (0 → effective_lr over warmup_steps)
        effective_lr = meta.get("effective_lr", 0.001)
        xs = list(range(min(warmup_steps, 2000)))  # cap display
        if not xs:
            continue

        # Simpler approach: show the theoretical warmup curve
        from ablations import LinearWarmup, GradualWarmup, NoWarmup
        strat_name = meta.get("warmup_strategy", warmup_strat)

        if "linear" in strat_name or "wu" in strat_name:
            ys = [effective_lr * (s / warmup_steps) for s in xs]
        elif "gradual" in strat_name:
            ys = [effective_lr * (s / warmup_steps) ** 2 for s in xs]
        elif "constant" in strat_name:
            ratio = meta.get("warmup_lr_ratio", 0.1)
            ys = [effective_lr * ratio for _ in xs]
        else:
            ys = [effective_lr for _ in xs]

        label = f"bs={batch_size} lr={lr_scaling} wu={warmup_strat}"
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            name=label,
            line=dict(color=_color_for(label)),
        ))

    fig.update_layout(
        title="LR Warmup Schedule",
        xaxis_title="Training Step",
        yaxis_title="Learning Rate",
        hovermode="x unified",
    )
    return fig


def build_ablation_heatmap(
    snapshot: dict,
    title: str = "Batch Size vs LR Scaling — Best Val Accuracy",
) -> go.Figure:
    """
    2D heatmap: batch_size × lr_scaling_strategy → best_val_acc.
    """
    batch_sizes = sorted(set(
        data.get("metadata", {}).get("batch_size")
        for data in snapshot.values()
        if data.get("metadata", {}).get("batch_size") is not None
    ))
    scaling_strategies = sorted(set(
        data.get("metadata", {}).get("lr_scaling")
        for data in snapshot.values()
        if data.get("metadata", {}).get("lr_scaling") is not None
    ))

    if not batch_sizes or not scaling_strategies:
        fig = go.Figure()
        fig.update_layout(title=title, annotations=[
            dict(text="Not enough data for heatmap", showarrow=False)
        ])
        return fig

    heat_data: list[list[float]] = []
    for bs in batch_sizes:
        row = []
        for scaling in scaling_strategies:
            # Find matching ablation cell (prefer one with warmup)
            matching = []
            for name, d in snapshot.items():
                meta = d.get("metadata", {})
                if meta.get("batch_size") == bs and meta.get("lr_scaling") == scaling:
                    val_entries = d.get("val", [])
                    best = max((e.get("acc", 0) for e in val_entries), default=0.0)
                    matching.append(best)
            row.append(max(matching) if matching else 0.0)
        heat_data.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=heat_data,
        x=scaling_strategies,
        y=[str(bs) for bs in batch_sizes],
        colorscale="RdYlGn",
        texttemplate="%{z:.2f}%",
        hovertemplate="Batch Size: %{y}<br>LR Scaling: %{x}<br>Best Val: %{z:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="LR Scaling Strategy",
        yaxis_title="Batch Size",
    )
    return fig


def build_convergence_speed_comparison(
    snapshot: dict,
    target_acc: float = 70.0,
    title: str = "Epochs to Reach Target Accuracy",
) -> go.Figure:
    """
    For each ablation cell, find the first epoch where val_acc ≥ target_acc.
    This measures convergence speed.
    """
    fig = go.Figure()
    names, epochs_to_target, colors_list = [], [], []

    for opt_name, data in snapshot.items():
        meta = data.get("metadata", {})
        val_entries = data.get("val", [])
        if not val_entries:
            continue

        first_epoch = None
        for entry in val_entries:
            if entry.get("acc", 0) >= target_acc:
                first_epoch = entry["epoch"]
                break

        batch_size = meta.get("batch_size", "?")
        lr_scaling = meta.get("lr_scaling", "?")
        warmup = meta.get("warmup", "?")

        short_name = f"bs={batch_size} lr={lr_scaling} wu={warmup}"
        names.append(short_name)
        epochs_to_target.append(first_epoch if first_epoch else None)
        colors_list.append(_color_for(short_name))

    fig.add_trace(go.Bar(
        x=names, y=epochs_to_target,
        marker_color=colors_list,
        text=epochs_to_target,
        textposition="outside",
    ))
    fig.update_layout(
        title=f"{title} (≥{target_acc}%)",
        xaxis_title="Configuration",
        yaxis_title=f"First Epoch with ≥{target_acc}% Val Acc",
        xaxis_tickangle=-45,
    )
    return fig


def build_ablation_comparison_dashboard(snapshot: dict) -> go.Figure:
    """
    Build a comprehensive multi-panel figure for the ablation study.
    Shows: accuracy gap, batch size vs accuracy, convergence speed.
    """
    _reset_colors()

    baseline = None
    for name, data in snapshot.items():
        meta = data.get("metadata", {})
        if meta.get("batch_size") == 128 and "scaled" in meta.get("lr_scaling", ""):
            baseline = name
            break

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Accuracy Gap vs Baseline",
            "Batch Size vs Best Val Acc",
            "Convergence Speed",
            "Training Loss (final epoch)",
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.12,
    )

    # 1. Accuracy gap bar
    _add_accuracy_gap_to_subplot(fig, snapshot, baseline, row=1, col=1)

    # 2. Batch size vs acc
    _add_batch_size_curve_to_subplot(fig, snapshot, row=1, col=2)

    # 3. Convergence speed
    _add_convergence_to_subplot(fig, snapshot, target_acc=70.0, row=2, col=1)

    # 4. Final loss
    _add_final_loss_to_subplot(fig, snapshot, row=2, col=2)

    fig.update_layout(
        title_text="Ablation Study Overview — Accurate Large Minibatch SGD",
        height=800,
        showlegend=True,
    )
    return fig


def _add_accuracy_gap_to_subplot(fig, snapshot, baseline_name, row, col):
    """Add accuracy gap subplot."""
    baseline_acc = 0.0
    if baseline_name and baseline_name in snapshot:
        val_entries = snapshot[baseline_name].get("val", [])
        baseline_acc = max((e.get("acc", 0) for e in val_entries), default=0.0)
    elif baseline_name is None:
        for name, data in snapshot.items():
            meta = data.get("metadata", {})
            if meta.get("batch_size") == 128:
                val_entries = data.get("val", [])
                baseline_acc = max((e.get("acc", 0) for e in val_entries), default=0.0)
                baseline_name = name
                break

    x_vals, y_vals, colors_vals = [], [], []
    for name, data in snapshot.items():
        val_entries = data.get("val", [])
        best = max((e.get("acc", 0) for e in val_entries), default=0.0)
        gap = best - baseline_acc
        short = name[:25]
        x_vals.append(short)
        y_vals.append(round(gap, 2))
        colors_vals.append("#4CAF50" if gap >= 0 else "#f44336")

    fig.add_trace(go.Bar(
        x=x_vals, y=y_vals,
        marker_color=colors_vals,
        text=[f"{g:+.1f}%" for g in y_vals],
        textposition="outside",
        showlegend=False,
        name="Δ Acc",
    ), row=row, col=col)
    fig.add_hline(y=0, line_dash="dash", line_color="gray",
                  row=row, col=col)
    fig.update_xaxes(tickangle=-45, row=row, col=col)


def _add_batch_size_curve_to_subplot(fig, snapshot, row, col):
    """Add batch size vs accuracy lines grouped by scaling strategy."""
    groups = {}
    for name, data in snapshot.items():
        meta = data.get("metadata", {})
        bs = meta.get("batch_size")
        if bs is None:
            continue
        scaling = meta.get("lr_scaling", "unknown")
        warmup = meta.get("warmup", "unknown")
        val_entries = data.get("val", [])
        best = max((e.get("acc", 0) for e in val_entries), default=0.0)

        key = f"{scaling}|{warmup}"
        if key not in groups:
            groups[key] = {"x": [], "y": [], "name": f"{scaling}/{warmup[:8]}"}
        groups[key]["x"].append(bs)
        groups[key]["y"].append(best)

    for key, g in sorted(groups.items()):
        z = sorted(zip(g["x"], g["y"]))
        if not z:
            continue
        xs, ys = zip(*z)
        color = _color_for(key)
        fig.add_trace(go.Scatter(
            x=list(xs), y=list(ys), mode="lines+markers",
            name=g["name"],
            line=dict(color=color),
            marker=dict(size=8, color=color),
            showlegend=True,
        ), row=row, col=col)
    fig.update_xaxes(type="log", tickvals=[128, 256, 512, 1024],
                     row=row, col=col)


def _add_convergence_to_subplot(fig, snapshot, target_acc, row, col):
    """Add convergence speed bar."""
    names, epochs = [], []
    for name, data in snapshot.items():
        meta = data.get("metadata", {})
        val_entries = data.get("val", [])
        first = None
        for e in val_entries:
            if e.get("acc", 0) >= target_acc:
                first = e["epoch"]
                break
        short = name[:25]
        names.append(short)
        epochs.append(first or 999)

    fig.add_trace(go.Bar(
        x=names, y=epochs,
        marker_color=[_color_for(n) for n in names],
        text=epochs,
        textposition="outside",
        showlegend=False,
    ), row=row, col=col)
    fig.update_xaxes(tickangle=-45, row=row, col=col)
    fig.add_hline(y=target_acc, line_dash="dash", line_color="gray",
                  row=row, col=col)


def _add_final_loss_to_subplot(fig, snapshot, row, col):
    """Add final training loss comparison."""
    names, losses = [], []
    for name, data in snapshot.items():
        train_entries = data.get("train", [])
        if not train_entries:
            continue
        final_loss = train_entries[-1].get("loss", 0.0)
        short = name[:25]
        names.append(short)
        losses.append(round(final_loss, 4))

    fig.add_trace(go.Bar(
        x=names, y=losses,
        marker_color=[_color_for(n) for n in names],
        text=losses, textposition="outside",
        showlegend=False,
    ), row=row, col=col)
    fig.update_xaxes(tickangle=-45, row=row, col=col)
