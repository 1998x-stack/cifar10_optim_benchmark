"""
Ablation Study: Accurate, Large Minibatch SGD (Goyal et al. CVPR 2017)

Pluggable factory-driven ablation framework for:
  - Linear Scaling Rule (batch_size × k → LR × k)
  - LR warmup strategies (linear, gradual, constant, none)
  - Batch size sweeps
  - Learning rate sweeps (constant vs scaled)
  - Warmup duration sweeps
  - BN stat synchronization effects

All ablations use the existing Registry pattern.
New ablation dimensions can be added by decorating a Strategy class.
"""

from .ablation_config import AblationConfig, build_ablation_configs
from .ablation_runner import AblationRunner
from .strategies import (
    LinearScalingRule,
    NoScalingRule,
    SqrtScalingRule,
    LinearWarmup,
    GradualWarmup,
    ConstantWarmup,
    NoWarmup,
    BNDefaultStrategy,
    BNFreezeStrategy,
    BNGlobalStatsStrategy,
)

__all__ = [
    "AblationConfig",
    "build_ablation_configs",
    "AblationRunner",
    "LinearScalingRule",
    "NoScalingRule",
    "SqrtScalingRule",
    "LinearWarmup",
    "GradualWarmup",
    "ConstantWarmup",
    "NoWarmup",
    "BNDefaultStrategy",
    "BNFreezeStrategy",
    "BNGlobalStatsStrategy",
]
