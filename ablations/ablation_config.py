"""
AblationConfig: declarative description of one ablation cell in the experiment matrix.

Each AblationConfig specifies:
  - name: unique label for this ablation condition
  - base_config: the base training config to start from
  - batch_size: the batch size for this condition
  - lr_scaling_strategy: how LR is derived from batch size
  - warmup_strategy: how warmup is applied
  - bn_strategy: BN handling strategy
  - extra_overrides: any additional config overrides

build_ablation_configs() generates a full factorial matrix or a custom grid.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.config_loader import ConfigLoader
from .strategies import (
    BaseLRScaling,
    BaseWarmup,
    BaseBNStrategy,
    LinearScalingRule,
    NoScalingRule,
    LinearWarmup,
    NoWarmup,
    BNDefaultStrategy,
)


@dataclass
class AblationConfig:
    """
    One ablation cell — a specific combination of hyperparameter choices.

    Example:
        AblationConfig(
            name="batch128_lr_scaled_warmup",
            batch_size=128,
            lr_scaling=LinearScalingRule(),
            warmup=LinearWarmup(),
            bn_strategy=BNDefaultStrategy(),
        )
    """

    name: str
    batch_size: int
    lr_scaling: BaseLRScaling = field(default_factory=LinearScalingRule)
    warmup: BaseWarmup = field(default_factory=NoWarmup)
    bn_strategy: BaseBNStrategy = field(default_factory=BNDefaultStrategy)
    base_lr: float = 0.001
    warmup_steps: int = 0
    warmup_epochs: int = 0       # alternative: specify warmup in epochs
    extra_overrides: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)

    def compute_effective_lr(self, base_batch_size: int = 128) -> float:
        """Compute LR after applying scaling rule."""
        return self.lr_scaling.compute_lr(
            self.base_lr, self.batch_size, base_batch_size
        )

    def to_config(self, base_config: dict) -> dict:
        """
        Apply this ablation cell's overrides to a base config dict.
        Returns a new config dict.
        """
        config = ConfigLoader.merge_configs(base_config, {})

        # Apply batch size
        if "data" not in config:
            config["data"] = {}
        config["data"]["batch_size"] = self.batch_size

        # Apply effective LR
        if "optimizer" not in config:
            config["optimizer"] = {}
        config["optimizer"]["lr"] = self.compute_effective_lr()
        config["optimizer"]["name"] = "SGD"  # Paper uses SGD

        # Apply warmup settings
        if "training" not in config:
            config["training"] = {}
        config["training"]["warmup_steps"] = self.warmup_steps
        config["training"]["warmup_epochs"] = self.warmup_epochs

        # Apply extra overrides
        for key, value in self.extra_overrides.items():
            parts = key.split(".")
            target = config
            for p in parts[:-1]:
                if p not in target:
                    target[p] = {}
                target = target[p]
            target[parts[-1]] = value

        # Annotate config with ablation metadata
        if "ablation" not in config:
            config["ablation"] = {}
        config["ablation"]["name"] = self.name
        config["ablation"]["batch_size"] = self.batch_size
        config["ablation"]["effective_lr"] = self.compute_effective_lr()
        config["ablation"]["lr_scaling"] = self.lr_scaling.name
        config["ablation"]["warmup"] = self.warmup.name
        config["ablation"]["bn_strategy"] = self.bn_strategy.name
        config["ablation"]["warmup_steps"] = self.warmup_steps
        config["ablation"]["tags"] = self.tags

        return config


def build_ablation_configs(
    base_config: dict,
    batch_sizes: Optional[List[int]] = None,
    lr_scaling_strategies: Optional[List[Tuple[str, BaseLRScaling]]] = None,
    warmup_strategies: Optional[List[Tuple[str, BaseWarmup]]] = None,
    bn_strategies: Optional[List[Tuple[str, BaseBNStrategy]]] = None,
    base_lr: float = 0.001,
    warmup_steps_config: Optional[List[Tuple[int, int]]] = None,
    base_batch_size: int = 128,
) -> List[AblationConfig]:
    """
    Build a full-factorial ablation grid.

    Args:
        base_config: Base YAML config dict.
        batch_sizes: List of batch sizes to test. Default: [128, 256, 512, 1024].
        lr_scaling_strategies: List of (name, strategy) pairs.
        warmup_strategies: List of (name, strategy) pairs.
        bn_strategies: List of (name, strategy) pairs.
        base_lr: The base LR for a batch size of base_batch_size.
        warmup_steps_config: List of (steps, epochs) tuples for warmup.
        base_batch_size: Reference batch size for LR scaling.

    Returns:
        List[AblationConfig] — one per cell in the ablation grid.
    """
    if batch_sizes is None:
        batch_sizes = [128, 256, 512, 1024]
    if lr_scaling_strategies is None:
        lr_scaling_strategies = [
            ("scaled", LinearScalingRule()),
            ("constant", NoScalingRule()),
            ("sqrt", __import__("math").sqrt),
        ]
    if warmup_strategies is None:
        warmup_strategies = [
            ("no_warmup", NoWarmup()),
            ("linear_warmup", LinearWarmup()),
        ]
    if bn_strategies is None:
        bn_strategies = [
            ("bn_default", BNDefaultStrategy()),
        ]
    if warmup_steps_config is None:
        warmup_steps_config = [(0, 0), (100, 0), (500, 0), (0, 5)]

    configs: List[AblationConfig] = []
    for bs in batch_sizes:
        for ls_name, ls_strat in lr_scaling_strategies:
            for wu_name, wu_strat in warmup_strategies:
                for bn_name, bn_strat in bn_strategies:
                    for wu_steps, wu_epochs in warmup_steps_config:
                        # Skip no_warmup with warmup steps > 0 (meaningless combo)
                        if wu_name == "no_warmup" and (wu_steps > 0 or wu_epochs > 0):
                            continue
                        # Skip no_warmup variant names with warmup steps > 0
                        if wu_name == "no_wu" and (wu_steps > 0 or wu_epochs > 0):
                            continue

                        tags = [f"bs={bs}", f"lr={ls_name}", f"wu={wu_name}"]
                        name = f"bs{bs}_{ls_name}_{wu_name}_{bn_name}"
                        if wu_steps > 0:
                            name += f"_wu{wu_steps}"
                            tags.append(f"wu_steps={wu_steps}")
                        if wu_epochs > 0:
                            name += f"_wue{wu_epochs}"
                            tags.append(f"wu_epochs={wu_epochs}")

                        configs.append(AblationConfig(
                            name=name,
                            batch_size=bs,
                            lr_scaling=ls_strat,
                            warmup=wu_strat,
                            bn_strategy=bn_strat,
                            base_lr=base_lr,
                            warmup_steps=wu_steps,
                            warmup_epochs=wu_epochs,
                            tags=tags,
                        ))

    return configs


def build_focused_ablation_grid(
    base_config: dict,
    base_lr: float = 0.001,
    base_batch_size: int = 128,
) -> List[AblationConfig]:
    """
    Build a focused ablation grid that specifically targets:
      1. Linear Scaling Rule validation (vary batch size, LR scaled vs unscaled)
      2. Warmup effect (with and without warmup at large batch sizes)
      3. Combined scaling + warmup (the winning combination from the paper)

    This produces fewer cells than a full factorial but covers the
    key ablation questions.
    """
    configs = []

    # Dimensions
    batch_sizes = [128, 256, 512, 1024]
    scaling_strategies: List[Tuple[str, BaseLRScaling]] = [
        ("scaled", LinearScalingRule()),
        ("unscaled", NoScalingRule()),
    ]
    warmup_strategies: List[Tuple[str, BaseWarmup]] = [
        ("wu", LinearWarmup()),
        ("no_wu", NoWarmup()),
    ]

    for bs in batch_sizes:
        for ls_name, ls_strat in scaling_strategies:
            for wu_name, wu_strat in warmup_strategies:
                # Determine warmup steps proportional to batch size
                # Paper: warmup 5 epochs at batch=8192, proportionally less here
                wu_steps = 0
                if "wu" in wu_name:
                    # Scale warmup steps with batch size
                    wu_steps = int(5 * (bs / base_batch_size) * 391)  # ~391 batches/epoch CIFAR-10

                tags = [f"bs={bs}", f"lr={ls_name}", f"wu={wu_name}"]
                name = f"bs{bs}_{ls_name}_{wu_name}"

                configs.append(AblationConfig(
                    name=name,
                    batch_size=bs,
                    lr_scaling=ls_strat,
                    warmup=wu_strat,
                    bn_strategy=BNDefaultStrategy(),
                    base_lr=base_lr,
                    warmup_steps=wu_steps,
                    tags=tags,
                ))

    return configs
