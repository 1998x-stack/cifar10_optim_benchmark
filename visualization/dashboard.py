"""
Dash dashboard for both optimizer comparison and ablation study.

Mode detection:
  - 'optimizer': standard optimzer comparison (existing charts)
  - 'ablation': ablation study charts (batch size, LR scaling, warmup)
"""

import threading
import webbrowser
import time
from typing import Optional

from .store import MetricsStore
from .figures import (
    # Standard
    build_val_acc_figure,
    build_train_loss_figure,
    build_best_acc_bar,
    build_throughput_chart,
    build_ranking_table,
    # Ablation
    build_batch_size_vs_accuracy,
    build_batch_size_vs_accuracy_grouped_by_warmup,
    build_accuracy_gap_chart,
    build_warmup_lr_curves,
    build_ablation_heatmap,
    build_convergence_speed_comparison,
    build_ablation_comparison_dashboard,
)

_dash_thread: threading.Thread | None = None
_store: MetricsStore | None = None
_dashboard_mode: str = "optimizer"


def start_dashboard(
    store: MetricsStore,
    port: int = 8050,
    open_browser: bool = True,
    mode: str = "optimizer",
) -> int:
    """
    Start Dash dashboard in a background daemon thread.

    Args:
        store: MetricsStore instance (shared with training).
        port: Starting port (auto-increments if occupied).
        open_browser: Open browser on start.
        mode: 'optimizer' for standard comparison, 'ablation' for ablation study.

    Returns:
        Actual port the dashboard is running on.
    """
    global _dash_thread, _store, _dashboard_mode
    _store = store
    _dashboard_mode = mode

    from dash import Dash, dcc, html, Input, Output
    import socket

    # Auto-increment port if occupied
    while True:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        result = sock.connect_ex(("127.0.0.1", port))
        sock.close()
        if result != 0:
            break
        port += 1

    app = Dash(__name__)

    if mode == "ablation":
        app.layout = _build_ablation_layout()
    else:
        app.layout = _build_optimizer_layout()

    app = _register_callbacks(app)

    def _run():
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)

    _dash_thread = threading.Thread(target=_run, daemon=True)
    _dash_thread.start()

    time.sleep(0.5)

    url = f"http://127.0.0.1:{port}"
    if open_browser:
        webbrowser.open(url)

    title = "Ablation Study" if mode == "ablation" else "Optimizer Comparison"
    print(f"\n  Dashboard ({title}): {url}\n")

    return port


def stop_dashboard():
    """Signal shutdown. Daemon thread exits when main process exits."""
    pass


def _build_optimizer_layout():
    """Standard optimizer comparison layout."""
    from dash import dcc, html
    return html.Div([
        html.H1("CIFAR-10 Optimizer Benchmark", style={"textAlign": "center"}),
        dcc.Interval(id="poll", interval=2000),
        html.Div(id="status-bar"),
        html.Div([
            dcc.Graph(id="val-acc-chart"),
            dcc.Graph(id="train-loss-chart"),
        ]),
        html.Div([
            dcc.Graph(id="best-acc-bar"),
            dcc.Graph(id="throughput-chart"),
        ]),
        html.Div([
            dcc.Graph(id="ranking-table"),
        ]),
    ], style={"maxWidth": "1200px", "margin": "0 auto", "fontFamily": "sans-serif"})


def _build_ablation_layout():
    """Ablation study dashboard layout with dedicated charts."""
    from dash import dcc, html
    return html.Div([
        html.H1(
            "Ablation Study — Accurate, Large Minibatch SGD",
            style={"textAlign": "center"},
        ),
        html.P(
            "Goyal et al. CVPR 2017 | CIFAR-10 with SGD+Momentum",
            style={"textAlign": "center", "color": "#666"},
        ),
        dcc.Interval(id="poll", interval=2000),

        # Status bar
        html.Div(id="status-bar", style={"margin": "10px 0"}),

        # Overview panel
        html.Div([
            dcc.Graph(id="overview-dashboard"),
        ]),

        # Row 1: Batch size vs accuracy
        html.Div([
            dcc.Graph(id="batch-size-acc"),
            dcc.Graph(id="batch-size-acc-by-warmup"),
        ]),

        # Row 2: Accuracy gap + convergence
        html.Div([
            dcc.Graph(id="accuracy-gap"),
            dcc.Graph(id="convergence-speed"),
        ]),

        # Row 3: Heatmap + LR curves
        html.Div([
            dcc.Graph(id="ablation-heatmap"),
            dcc.Graph(id="warmup-lr"),
        ]),

        # Classic charts too
        html.H2("Standard Charts", style={"marginTop": "40px"}),
        html.Div([
            dcc.Graph(id="val-acc-chart"),
            dcc.Graph(id="train-loss-chart"),
        ]),

    ], style={"maxWidth": "1400px", "margin": "0 auto", "fontFamily": "sans-serif"})


def _register_callbacks(app):
    """Register all dashboard callbacks."""
    from dash.dependencies import Input, Output

    if _dashboard_mode == "ablation":
        _register_ablation_callbacks(app, Input, Output)
    else:
        _register_optimizer_callbacks(app, Input, Output)
    return app


def _register_optimizer_callbacks(app, Input, Output):
    @app.callback(
        [Output("val-acc-chart", "figure"),
         Output("train-loss-chart", "figure"),
         Output("best-acc-bar", "figure"),
         Output("throughput-chart", "figure"),
         Output("ranking-table", "figure"),
         Output("status-bar", "children")],
        [Input("poll", "n_intervals")],
    )
    def refresh(_n):
        snap = _store.get_all()
        status_parts = _build_status_cards(snap)
        return (
            build_val_acc_figure(snap),
            build_train_loss_figure(snap),
            build_best_acc_bar(snap),
            build_throughput_chart(snap),
            build_ranking_table(snap),
            status_parts,
        )


def _register_ablation_callbacks(app, Input, Output):
    @app.callback(
        [Output("overview-dashboard", "figure"),
         Output("batch-size-acc", "figure"),
         Output("batch-size-acc-by-warmup", "figure"),
         Output("accuracy-gap", "figure"),
         Output("convergence-speed", "figure"),
         Output("ablation-heatmap", "figure"),
         Output("warmup-lr", "figure"),
         Output("val-acc-chart", "figure"),
         Output("train-loss-chart", "figure"),
         Output("status-bar", "children")],
        [Input("poll", "n_intervals")],
    )
    def refresh(_n):
        snap = _store.get_all()
        status_parts = _build_status_cards(snap)
        return (
            build_ablation_comparison_dashboard(snap),
            build_batch_size_vs_accuracy(snap),
            build_batch_size_vs_accuracy_grouped_by_warmup(snap),
            build_accuracy_gap_chart(snap),
            build_convergence_speed_comparison(snap),
            build_ablation_heatmap(snap),
            build_warmup_lr_curves(snap),
            build_val_acc_figure(snap),
            build_train_loss_figure(snap),
            status_parts,
        )


def _build_status_cards(snap: dict):
    """Build status card HTML for each experiment."""
    from dash import html
    status_parts = []
    for opt_name, data in snap.items():
        s = data.get("status", "?")
        color_map = {"running": "#2196F3", "done": "#4CAF50", "error": "#f44336", "pending": "#999"}
        color = color_map.get(s, "#999")

        meta = data.get("metadata", {})
        batch_size = meta.get("batch_size", "")
        lr_scaling = meta.get("lr_scaling", "")
        warmup = meta.get("warmup", "")

        train_entries = data.get("train", [])
        val_entries = data.get("val", [])
        best_val = max((e.get("acc", 0) for e in val_entries), default=0)

        meta_info = ""
        if batch_size:
            meta_info = f" bs={batch_size} lr={lr_scaling} wu={warmup}"

        status_parts.append(
            html.Div([
                html.Strong(f"{opt_name}{meta_info} "),
                html.Span(s, style={"color": color, "fontWeight": "bold"}),
                html.Span(f" | Epochs: {len(train_entries)} | Best: {best_val:.1f}%"),
            ], style={"display": "inline-block", "margin": "5px 20px 5px 0",
                      "fontSize": "13px"})
        )
    return status_parts


