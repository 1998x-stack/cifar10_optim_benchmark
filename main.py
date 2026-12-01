"""
CIFAR-10 Optimizer Benchmark + Ablation Study (Goyal et al. CVPR 2017)

Usage:
    # ── Optimizer Comparison ──
    python main.py optimizer.name=Adam                      # Single optimizer
    python main.py optimizer.name=Adam --visualize           # Single + dashboard
    python main.py --compare                                 # Compare all optimizers
    python main.py --compare --optimizers Adam SGD           # Compare specific
    python main.py --report logs/ResNet18_Adam/              # Backfill report

    # ── Ablation Study (Goyal et al.) ──
    python main.py --ablate                                  # Default ablation grid
    python main.py --ablate --batch-sizes 128 256 512        # Specific batch sizes
    python main.py --ablate --quick                          # Quick test (2 batch sizes)
    python main.py --ablate-report logs/ablation/            # Generate report from results
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json

from core.config_loader import ConfigLoader
from experiments.run_single import run_single_experiment
from experiments.run_comparison import run_comparison
from visualization.store import MetricsStore
from visualization.dashboard import start_dashboard
from visualization.report import generate_report


def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 Optimizer Benchmark + Ablation Study"
    )

    # ── General ──
    parser.add_argument("--config", type=str, default=None, help="Config YAML path")
    parser.add_argument("overrides", nargs="*", help="CLI overrides: optimizer.name=Adam")

    # ── Optimizer Comparison ──
    parser.add_argument("--compare", action="store_true",
                        help="Run comparison across optimizers")
    parser.add_argument("--optimizers", type=str, nargs="+", default=None,
                        help="Optimizers to compare (default: Adam AdamW SGD RMSprop)")
    parser.add_argument("--visualize", action="store_true",
                        help="Enable live Dash dashboard")
    parser.add_argument("--no-visualize", action="store_true",
                        help="Disable dashboard")
    parser.add_argument("--report", type=str, default=None,
                        help="Generate static HTML report from existing log dir")

    # ── Ablation Study ──
    parser.add_argument("--ablate", action="store_true",
                        help="Run ablation study (Goyal et al. linear scaling + warmup)")
    parser.add_argument("--ablate-report", type=str, default=None,
                        help="Generate ablation study report from existing results")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None,
                        help="Batch sizes for ablation study (default: 128 256 512 1024)")
    parser.add_argument("--quick", "--ablate-quick", action="store_true",
                        help="Quick ablation test with 2 batch sizes (128, 512)")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Skip warmup strategies in ablation")
    parser.add_argument("--no-scaling", action="store_true",
                        help="Skip no-scaling baseline in ablation")
    parser.add_argument("--ablation-epochs", type=int, default=None,
                        help="Epochs per ablation cell (default: same as config)")

    args = parser.parse_args()

    # ── Ablation Report (backfill) ──
    if args.ablate_report:
        _generate_ablation_report(args.ablate_report)
        return

    # ── Standard Report (backfill) ──
    if args.report:
        _generate_backfill_report(args.report)
        return

    # Parse CLI overrides
    cli_overrides = {}
    for item in args.overrides:
        if "=" in item:
            key, value = item.split("=", 1)
            cli_overrides[key] = value

    # Load config
    loader = ConfigLoader(args.config)
    config = loader.load(cli_overrides)

    # ── Ablation Mode ──
    if args.ablate:
        _run_ablation_study(config, args)
        return

    # ── Standard Optimizer Mode ──
    use_dashboard = (args.compare or args.visualize) and not args.no_visualize

    # Print config
    print("=" * 60)
    print("  CIFAR-10 Optimizer Benchmark")
    print("=" * 60)
    opt_name = config.get("optimizer", {}).get("name", "Adam")
    model_name = config.get("model", {}).get("name", "ResNet18")
    epochs = config.get("training", {}).get("epochs", 50)
    print(f"  Model:    {model_name}")
    print(f"  Optimizer: {opt_name if not args.compare else 'COMPARISON'}")
    print(f"  Epochs:   {epochs}")
    print(f"  Device:   {config.get('experiment', {}).get('device', 'auto')}")
    print(f"  Dashboard: {'Yes' if use_dashboard else 'No'}")
    print("=" * 60)

    store = None
    dashboard_port = None
    if use_dashboard:
        store = MetricsStore()
        dashboard_port = start_dashboard(store, open_browser=True)

    if args.compare:
        optimizers = args.optimizers or ["Adam", "AdamW", "SGD", "RMSprop"]
        print(f"\n  Comparing optimizers: {', '.join(optimizers)}")
        results = run_comparison(config, optimizers=optimizers, store=store)
        if store is not None:
            log_dir = Path(config.get("logging", {}).get("log_dir", "./logs"))
            report_path = log_dir / "comparison" / "dashboard.html"
            snap = store.snapshot()
            for opt_name, summary in results.items():
                if opt_name in snap:
                    snap[opt_name]["test_acc"] = summary.get("test_acc", "N/A")
            generate_report(snap, str(report_path))
            print(f"\n  Report saved: {report_path}")
    else:
        summary = run_single_experiment(config, store=store)
        print(f"\n  Single run complete: {summary.get('experiment', '?')}")
        print(f"  Best Val Acc: {summary.get('best_val_acc', 0):.2f}%")
        print(f"  Test Acc:     {summary.get('test_acc', 0):.2f}%")
        if store is not None:
            log_dir = Path(config.get("logging", {}).get("log_dir", "./logs"))
            exp_name = f"{model_name}_{opt_name}"
            report_path = log_dir / exp_name / "report.html"
            snap = store.snapshot()
            if exp_name in snap:
                snap[exp_name]["test_acc"] = summary.get("test_acc", "N/A")
            generate_report(snap, str(report_path))
            print(f"  Report saved: {report_path}")

    if dashboard_port is not None:
        print(f"\n  Dashboard running at http://127.0.0.1:{dashboard_port}")
        print("  Press Ctrl+C to exit.\n")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n  Shutting down.")


# ═══════════════════════════════════════════════════════════════
# Ablation Study Entry Point
# ═══════════════════════════════════════════════════════════════

def _run_ablation_study(config: dict, args):
    """Run the full ablation study for Goyal et al. linear scaling + warmup."""
    from visualization.store import MetricsStore
    from visualization.dashboard import start_dashboard
    from visualization.report import generate_report as generate_std_report
    from ablations import AblationRunner, build_ablation_configs
    from ablations.ablation_config import build_focused_ablation_grid
    from ablations.strategies import (
        LinearScalingRule, NoScalingRule,
        LinearWarmup, NoWarmup,
        BNDefaultStrategy,
    )

    # Determine batch sizes
    if args.batch_sizes:
        batch_sizes = args.batch_sizes
    elif args.quick:
        batch_sizes = [128, 512]
    else:
        batch_sizes = [128, 256, 512, 1024]

    # Determine epochs
    epochs = args.ablation_epochs or config.get("training", {}).get("epochs", 50)

    # Force SGD with momentum, as used in the paper
    config["optimizer"]["name"] = "SGD"

    # Build store and dashboard
    store = MetricsStore()
    dashboard_port = start_dashboard(store, open_browser=True, mode="ablation")

    # Build ablation configs
    print(f"\n{'='*70}")
    print(f"  ABLATION STUDY — Accurate, Large Minibatch SGD")
    print(f"  Goyal et al. CVPR 2017")
    print(f"{'='*70}")
    print(f"  Batch sizes:     {batch_sizes}")
    print(f"  Epochs per cell: {epochs}")
    print(f"  Optimizer:       SGD+Momentum")

    scaling_strategies = [("scaled", LinearScalingRule())]
    if not args.no_scaling:
        scaling_strategies.append(("unscaled", NoScalingRule()))

    warmup_strategies = [("wu", LinearWarmup())]
    if not args.no_warmup:
        warmup_strategies.append(("no_wu", NoWarmup()))

    # Use focused grid builder for cleaner configs
    configs = build_ablation_configs(
        base_config=config,
        batch_sizes=batch_sizes,
        lr_scaling_strategies=scaling_strategies,
        warmup_strategies=warmup_strategies,
        bn_strategies=[("bn_default", BNDefaultStrategy())],
        warmup_steps_config=[(0, 0)],  # Let runner compute warmup steps
        base_batch_size=128,
    )

    # Override warmup steps for each config: proportional to batch size
    for ac in configs:
        if "wu" in ac.warmup.name or "linear" in ac.warmup.name:
            ratio = ac.batch_size / 128
            ac.warmup_steps = int(5 * ratio * (50000 / ac.batch_size))
            if "wu" in ac.name:
                ac.name = ac.name.replace("_wu0", f"_wu{ac.warmup_steps}")

    # Run
    runner = AblationRunner(config, store=store, log_dir="./logs/ablation", epochs=epochs)
    results = runner.run_all(configs)

    # Generate report
    snap = store.snapshot()
    report_path = Path("./logs/ablation") / "ablation_report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    generate_std_report(snap, str(report_path))
    print(f"\n  Ablation report saved: {report_path}")

    # Keep dashboard alive
    if dashboard_port is not None:
        print(f"\n  Dashboard: http://127.0.0.1:{dashboard_port}")
        print("  Press Ctrl+C to exit.\n")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n  Shutting down.")


def _generate_ablation_report(log_dir: str):
    """Generate an ablation report from saved results."""
    from pathlib import Path
    import json
    from visualization.store import MetricsStore
    from visualization.report import generate_report as gen_report

    log_path = Path(log_dir)
    results_file = log_path / "ablation_results.json"
    if not results_file.exists():
        print(f"Error: {results_file} not found")
        sys.exit(1)

    with open(results_file) as f:
        report_data = json.load(f)

    store = MetricsStore()
    results = report_data.get("results", {})

    for name, summary in results.items():
        store.ensure_optimizer(name)
        if "error" in summary and summary.get("error"):
            store.set_status(name, "error")
            continue

        # Set metadata
        meta = summary.get("ablation_config", {})
        meta = {
            "batch_size": summary.get("batch_size", meta.get("batch_size", "?")),
            "lr_scaling": summary.get("lr_scaling", meta.get("lr_scaling", "?")),
            "warmup": summary.get("warmup", meta.get("warmup", "?")),
            "warmup_steps": summary.get("warmup_steps", meta.get("warmup_steps", 0)),
            "effective_lr": summary.get("effective_lr", 0.001),
        }
        store.set_metadata(name, meta)
        store.set_status(name, "done")

    report_path = log_path / "ablation_report.html"
    gen_report(store.snapshot(), str(report_path))
    print(f"Ablation report: {report_path}")


def _generate_backfill_report(log_dir: str):
    """Generate a standard report from existing JSON metrics file."""
    from pathlib import Path
    import json
    from visualization.store import MetricsStore

    p = Path(log_dir)
    metrics_file = p / "metrics_history.json"
    if not metrics_file.exists():
        print(f"Error: {metrics_file} not found")
        sys.exit(1)
    metrics = json.loads(metrics_file.read_text())
    store = MetricsStore()
    exp_name = p.name
    store.ensure_optimizer(exp_name)
    for entry in metrics:
        epoch = entry.get("step", 0)
        store.update(exp_name, epoch=epoch, **{k: v for k, v in entry.items() if k != "step"})
    store.set_status(exp_name, "done")
    report_path = p / "report.html"
    generate_report(store.snapshot(), str(report_path))
    print(f"Report saved: {report_path}")
    sys.exit(0)


if __name__ == "__main__":
    main()
