"""
AblationRunner: orchestrates the full ablation experiment.

Responsibilities:
  1. Build the ablation config grid
  2. Register all experiment configs in the AblationStore
  3. Run each ablation cell (train + evaluate)
  4. Record results in the AblationStore
  5. Trigger visualization on completion or live
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from core.config_loader import ConfigLoader
from core.logger import ExperimentLogger
from core.registry import Registry
from models import get_model
from optimizers import get_optimizer
from trainers import CIFARTrainer
from .ablation_config import AblationConfig, build_ablation_configs, build_focused_ablation_grid
from .strategies import (
    BaseLRScaling, BaseWarmup, BaseBNStrategy,
    LinearScalingRule, LinearWarmup, BNDefaultStrategy,
)


def _get_cifar_loaders(config: dict, device: torch.device):
    """Prepare CIFAR-10 train/val/test data loaders."""
    data_cfg = config.get("data", {})
    data_dir = data_cfg.get("data_dir", "./data")

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    from torchvision import datasets, transforms
    from torch.utils.data import random_split, DataLoader

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    full_train = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=data_cfg.get("download", True),
        transform=train_transform,
    )
    val_split = 1.0 - data_cfg.get("train_val_split", 0.9)
    val_len = int(len(full_train) * val_split)
    train_len = len(full_train) - val_len
    generator = torch.Generator().manual_seed(data_cfg.get("val_seed", 42))
    train_dataset, val_dataset = random_split(full_train, [train_len, val_len], generator=generator)
    val_dataset.dataset.transform = eval_transform

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=data_cfg.get("download", True),
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg.get("batch_size", 128),
        shuffle=True,
        num_workers=config.get("experiment", {}).get("num_workers", 4),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_cfg.get("test_batch_size", 256),
        shuffle=False,
        num_workers=config.get("experiment", {}).get("num_workers", 4),
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=data_cfg.get("test_batch_size", 256),
        shuffle=False,
        num_workers=config.get("experiment", {}).get("num_workers", 4),
        pin_memory=(device.type == "cuda"),
    )
    return train_loader, val_loader, test_loader


def _get_scheduler(optimizer_wrapper, config: dict):
    """Build learning rate scheduler — same as run_single.py."""
    sch_cfg = config.get("scheduler", {})
    name = sch_cfg.get("name", "CosineAnnealingLR")
    opt = optimizer_wrapper.optimizer

    if name == "CosineAnnealingLR":
        from torch.optim.lr_scheduler import CosineAnnealingLR
        return CosineAnnealingLR(
            opt,
            T_max=sch_cfg.get("T_max", 200),
            eta_min=sch_cfg.get("eta_min", 0.0),
        )
    elif name == "StepLR":
        from torch.optim.lr_scheduler import StepLR
        return StepLR(opt, step_size=sch_cfg.get("step_size", 30), gamma=sch_cfg.get("gamma", 0.1))
    elif name == "MultiStepLR":
        from torch.optim.lr_scheduler import MultiStepLR
        return MultiStepLR(opt, milestones=sch_cfg.get("milestones", [60, 120, 160]), gamma=sch_cfg.get("gamma", 0.1))
    elif name == "ReduceLROnPlateau":
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        return ReduceLROnPlateau(opt, mode="max", patience=10, factor=0.5)
    else:
        return None


class AblationRunner:
    """
    Runs the full ablation study matrix.

    Usage:
        runner = AblationRunner(base_config, store=metrics_store)
        results = runner.run_all()

    Or for a quick test:
        runner.run_batch_sizes(batch_sizes=[128, 256])
    """

    def __init__(
        self,
        base_config: dict,
        store=None,
        log_dir: str = "./logs/ablation",
        epochs: int = 50,
    ):
        self.base_config = base_config
        self.store = store
        self.log_dir = Path(log_dir)
        self.epochs = epochs
        self.results: Dict[str, dict] = {}

    def run_all(
        self,
        configs: Optional[List[AblationConfig]] = None,
    ) -> Dict[str, dict]:
        """
        Run all ablation configs.

        Args:
            configs: Ablation config list. If None, builds focused grid.

        Returns:
            Dict mapping ablation name → summary dict.
        """
        if configs is None:
            configs = build_focused_ablation_grid(self.base_config)

        print(f"\n{'='*70}")
        print(f"  ABLATION STUDY: Accurate Large Minibatch SGD")
        print(f"  {len(configs)} ablation configs")
        print(f"{'='*70}\n")

        for i, ac in enumerate(configs):
            effective_lr = ac.compute_effective_lr()
            print(f"\n{'─'*70}")
            print(f"  [{i+1}/{len(configs)}] {ac.name}")
            print(f"  batch_size={ac.batch_size}, "
                  f"lr_scaling={ac.lr_scaling.name}, "
                  f"warmup={ac.warmup.name}, "
                  f"warmup_steps={ac.warmup_steps}")
            print(f"  effective_lr={effective_lr:.6f}, "
                  f"base_lr={ac.base_lr}")
            print(f"{'─'*70}")

            # Build config for this cell
            config = ac.to_config(self.base_config)

            # Register in store
            if self.store is not None:
                self.store.ensure_optimizer(ac.name)
                self.store.set_status(ac.name, "running")

            try:
                summary = self._run_single_ablation(config, ac)
                self.results[ac.name] = summary
                if self.store is not None:
                    self.store.set_status(ac.name, "done")
                print(f"  ✓ {ac.name}: Best Val={summary.get('best_val_acc', 0):.2f}%, "
                      f"Test={summary.get('test_acc', 0):.2f}%")
            except Exception as e:
                print(f"  ✗ {ac.name} FAILED: {e}")
                import traceback
                traceback.print_exc()
                if self.store is not None:
                    self.store.set_status(ac.name, "error")
                self.results[ac.name] = {
                    "experiment": ac.name,
                    "error": str(e),
                    "best_val_acc": 0.0,
                    "test_acc": 0.0,
                    "epochs_trained": 0,
                }

            # Clean GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Save full results
        self._save_results()

        # Print summary table
        self._print_summary()

        return self.results

    def run_batch_sizes(
        self,
        batch_sizes: List[int] = [128, 256, 512, 1024],
        lr_scaling_strategies: Optional[List[Tuple[str, BaseLRScaling]]] = None,
        warmup_strategies: Optional[List[Tuple[str, BaseWarmup]]] = None,
    ) -> Dict[str, dict]:
        """Convenience: run ablation over specific batch sizes."""
        if lr_scaling_strategies is None:
            lr_scaling_strategies = [
                ("scaled", LinearScalingRule()),
                ("unscaled", NoScalingRule()),
            ]
        if warmup_strategies is None:
            warmup_strategies = [
                ("wu", LinearWarmup()),
                ("no_wu", NoWarmup()),
            ]

        configs = build_ablation_configs(
            self.base_config,
            batch_sizes=batch_sizes,
            lr_scaling_strategies=lr_scaling_strategies,
            warmup_strategies=warmup_strategies,
            base_lr=self.base_config.get("optimizer", {}).get("lr", 0.001),
        )
        return self.run_all(configs)

    def run_by_tags(self, tags: List[str]) -> Dict[str, dict]:
        """Run only configs matching all given tags."""
        all_configs = build_focused_ablation_grid(self.base_config)
        filtered = [c for c in all_configs if all(t in c.tags for t in tags)]
        return self.run_all(filtered)

    def _run_single_ablation(self, config: dict, ac: AblationConfig) -> dict:
        """Run one ablation cell. Similar to run_single_experiment but with warmup."""
        seed = config.get("experiment", {}).get("seed", 42)
        torch.manual_seed(seed)

        device_name = config.get("experiment", {}).get("device", "cuda")
        device = torch.device(device_name)

        exp_name = ac.name
        log_dir = self.log_dir / exp_name
        log_dir.mkdir(parents=True, exist_ok=True)
        config["logging"]["log_dir"] = str(log_dir)

        exp_logger = ExperimentLogger(
            log_dir=log_dir,
            experiment_name=exp_name,
            level=config.get("experiment", {}).get("log_level", "INFO"),
            console=config.get("logging", {}).get("console", True),
            tensorboard=config.get("logging", {}).get("tensorboard", True),
            wandb=config.get("logging", {}).get("wandb", False),
        )

        exp_logger.info(f"Ablation: {ac.name}")
        exp_logger.info(f"  batch_size={ac.batch_size}")
        exp_logger.info(f"  lr_scaling={ac.lr_scaling.name}")
        exp_logger.info(f"  effective_lr={ac.compute_effective_lr():.6f}")
        exp_logger.info(f"  warmup={ac.warmup.name}")
        exp_logger.info(f"  warmup_steps={ac.warmup_steps}")
        exp_logger.info(f"  Config:\n{json.dumps(config, indent=2)}")

        # Data
        train_loader, val_loader, test_loader = _get_cifar_loaders(config, device)
        num_train_batches = len(train_loader)
        exp_logger.info(f"  Train batches/epoch: {num_train_batches}")

        # Model
        model_cfg = config.get("model", {})
        model = get_model(
            name=model_cfg.get("name", "ResNet18"),
            num_classes=model_cfg.get("num_classes", 10),
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        exp_logger.info(f"  Model: {model_cfg.get('name')} | Params: {total_params:,}")

        # Apply BN strategy
        model = ac.bn_strategy.modify_model(model, config)

        # Optimizer (SGD with momentum, as in the paper)
        opt_name = config.get("optimizer", {}).get("name", "SGD")
        optimizer_wrapper = get_optimizer(opt_name, model.parameters(), config)
        exp_logger.info(f"  Optimizer: {optimizer_wrapper}")

        # Scheduler
        scheduler = _get_scheduler(optimizer_wrapper, config)

        # Trainer with warmup support
        from trainers.cifar_trainer import CIFARTrainer

        trainer = AblationTrainer(
            model=model,
            optimizer_wrapper=optimizer_wrapper,
            scheduler=scheduler,
            device=device,
            exp_logger=exp_logger,
            config=config,
            ablation_cfg=ac,
            store=self.store,
            experiment_name=exp_name,
        )

        # Train
        metrics = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            num_epochs=self.epochs,
        )

        # Save metrics
        if config.get("logging", {}).get("metrics_history", True):
            exp_logger.save_metrics_history()

        # Summary
        best_val_acc = max(
            (m.get("acc", 0.0) for m in metrics.get("val", []) if "acc" in m),
            default=0.0,
        )
        test_acc = metrics.get("test", {}).get("acc", 0.0)

        summary = {
            "experiment": exp_name,
            "ablation_name": ac.name,
            "batch_size": ac.batch_size,
            "effective_lr": ac.compute_effective_lr(),
            "lr_scaling": ac.lr_scaling.name,
            "warmup": ac.warmup.name,
            "warmup_steps": ac.warmup_steps,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
            "epochs_trained": len(metrics.get("train", [])),
            "tags": ac.tags,
            "ablation_config": {
                "name": ac.name,
                "batch_size": ac.batch_size,
                "lr_scaling": ac.lr_scaling.name,
                "warmup": ac.warmup.name,
                "warmup_steps": ac.warmup_steps,
            },
        }

        # Save summary
        summary_path = log_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        exp_logger.info(f"Summary saved to {summary_path}")
        exp_logger.close()

        return summary

    def _save_results(self) -> None:
        """Save full ablation results."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "num_cells": len(self.results),
            "results": self.results,
        }
        path = self.log_dir / "ablation_results.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n  Ablation results saved: {path}")

    def _print_summary(self) -> None:
        """Print comparison table."""
        print("\n")
        print("=" * 100)
        print("  ABLATION STUDY SUMMARY — Accurate Large Minibatch SGD")
        print("=" * 100)
        header = f"  {'Ablation':<40} {'BS':<6} {'LR':<12} {'LR Scale':<10} {'Warmup':<14} {'Best Val':<10} {'Test':<8}"
        print(header)
        print(f"  {'─'*40} {'─'*6} {'─'*12} {'─'*10} {'─'*14} {'─'*10} {'─'*8}")

        for name, summary in sorted(self.results.items()):
            if "error" in summary and summary.get("error"):
                print(f"  {name:<40} {'ERROR':<58} {summary.get('error', '')[:30]}")
                continue
            print(
                f"  {summary.get('ablation_name', name):<40} "
                f"{summary.get('batch_size', '?'):<6} "
                f"{summary.get('effective_lr', 0):<12.6f} "
                f"{summary.get('lr_scaling', '?'):<10} "
                f"{summary.get('warmup', '?'):<14} "
                f"{summary.get('best_val_acc', 0):>6.2f}%   "
                f"{summary.get('test_acc', 0):>5.2f}%"
            )
        print("=" * 100)


class AblationTrainer(CIFARTrainer):
    """
    Extension of CIFARTrainer that supports warmup strategies.

    During warmup, the effective LR is computed by the warmup strategy
    and applied to the optimizer at each batch step.
    """

    def __init__(
        self,
        model,
        optimizer_wrapper,
        scheduler,
        device,
        exp_logger,
        config,
        ablation_cfg: AblationConfig,
        store=None,
        experiment_name=None,
    ):
        super().__init__(
            model=model,
            optimizer_wrapper=optimizer_wrapper,
            scheduler=scheduler,
            device=device,
            exp_logger=exp_logger,
            config=config,
            store=store,
            experiment_name=experiment_name,
        )
        self.ablation_cfg = ablation_cfg
        self.warmup_strategy = ablation_cfg.warmup
        self.warmup_steps_total = ablation_cfg.warmup_steps
        self.base_lr = ablation_cfg.compute_effective_lr()

        # If warmup epochs is specified, convert to steps
        if ablation_cfg.warmup_epochs > 0 and hasattr(self, 'train_loader'):
            pass  # will be set when fit() is called

        # Track LR for visualization
        self.lr_history: list = []

    def train_epoch(self) -> dict:
        """Override train_epoch to apply warmup LR."""
        from core.metrics import MetricsTracker
        import math

        tracker = MetricsTracker()
        effective_warmup_steps = self.warmup_steps_total

        # If warmup_epochs > 0, compute steps from loader
        ab_epochs = self.ablation_cfg.warmup_epochs
        if ab_epochs > 0 and len(self.train_loader) > 0:
            effective_warmup_steps = ab_epochs * len(self.train_loader)

        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            tracker.tick()

            # ── Apply warmup LR before forward pass ──
            global_step = self.global_step
            if effective_warmup_steps > 0 and global_step < effective_warmup_steps:
                warmup_lr = self.warmup_strategy.compute_warmup_lr(
                    base_lr=self.base_lr,
                    current_step=global_step,
                    warmup_steps=effective_warmup_steps,
                    total_steps=effective_warmup_steps,  # warmup_total = warmup_steps
                )
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = warmup_lr
                self.lr_history.append({
                    "step": global_step,
                    "lr": warmup_lr,
                    "phase": "warmup",
                })
            elif self.lr_history and self.lr_history[-1].get("phase") == "warmup":
                # Record transition to base LR
                self.lr_history.append({
                    "step": global_step,
                    "lr": self.base_lr,
                    "phase": "post_warmup",
                })

            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            if self.amp_enabled:
                from torch.amp import autocast
                with autocast(self.device.type):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    import torch.nn as nn
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                if self.grad_clip > 0:
                    import torch.nn as nn
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            acc = (outputs.argmax(dim=1) == targets).float().mean().item() * 100.0
            tracker.tock()
            tracker.update(loss=loss.item(), acc=acc)
            self.global_step += 1

        # Step scheduler
        if self.scheduler is not None:
            current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, "get_last_lr") else 0.0
            self.log.debug(f"LR after epoch {self.current_epoch}: {current_lr:.6f}")
            self.scheduler.step()

        metrics = tracker.epoch_averages()

        # Log LR history to store
        if self.store is not None and self.lr_history:
            # Only log warmup summary to store
            warmup_steps_used = sum(1 for e in self.lr_history if e.get("phase") == "warmup")
            self.store.set_metadata(self.experiment_name, {
                "warmup_lr_steps": warmup_steps_used,
                "warmup_strategy": self.ablation_cfg.warmup.name,
            })

        return metrics
