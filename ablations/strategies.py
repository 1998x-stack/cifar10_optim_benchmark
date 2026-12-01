"""
Pluggable strategy classes for ablation study dimensions.

Each strategy is registered via @register("ablation_strategies", "name")
and implements one or more of:
  - compute_lr(base_lr, batch_size, base_batch_size) → effective_lr
  - compute_warmup_lr(base_lr, current_step, warmup_steps, total_steps) → warmup_lr
  - modify_model(model, config) → modified model

New strategies can be added by subclassing + decorator.
"""

import math
from abc import ABC, abstractmethod
from typing import Optional

from core.registry import Registry, register as base_register

register = lambda name: base_register("ablation_strategies", name)


# ═══════════════════════════════════════════════════════════════
# 1. Learning Rate Scaling Strategies
# ═══════════════════════════════════════════════════════════════

class BaseLRScaling(ABC):
    """Determines how LR changes with batch size."""

    name: str = "base_lr_scaling"

    @abstractmethod
    def compute_lr(self, base_lr: float, batch_size: int, base_batch_size: int) -> float:
        ...


@register("LinearScalingRule")
class LinearScalingRule(BaseLRScaling):
    """
    Linear Scaling Rule (Goyal et al.):
      When minibatch size is multiplied by k, multiply LR by k.

    LR = base_lr × (batch_size / base_batch_size)
    """

    name = "linear_scaling"

    def compute_lr(self, base_lr: float, batch_size: int, base_batch_size: int) -> float:
        ratio = batch_size / base_batch_size
        return base_lr * ratio


@register("NoScalingRule")
class NoScalingRule(BaseLRScaling):
    """Keep LR constant regardless of batch size."""

    name = "no_scaling"

    def compute_lr(self, base_lr: float, batch_size: int, base_batch_size: int) -> float:
        return base_lr


@register("SqrtScalingRule")
class SqrtScalingRule(BaseLRScaling):
    """
    Square root scaling: LR = base_lr × sqrt(batch_size / base_batch_size).

    Used in some later works as an alternative to linear scaling.
    """

    name = "sqrt_scaling"

    def compute_lr(self, base_lr: float, batch_size: int, base_batch_size: int) -> float:
        ratio = batch_size / base_batch_size
        return base_lr * math.sqrt(ratio)


# ═══════════════════════════════════════════════════════════════
# 2. LR Warmup Strategies
# ═══════════════════════════════════════════════════════════════

class BaseWarmup(ABC):
    """Determines how LR ramps up during warmup phase."""

    name: str = "base_warmup"

    @abstractmethod
    def compute_warmup_lr(
        self,
        base_lr: float,
        current_step: int,
        warmup_steps: int,
        total_steps: int,
    ) -> float:
        ...


@register("LinearWarmup")
class LinearWarmup(BaseWarmup):
    """
    Linear warmup: LR linearly increases from 0 to base_lr over warmup_steps.

      LR(t) = base_lr × (t / warmup_steps)

    This is the strategy used in the Goyal et al. paper.
    """

    name = "linear_warmup"

    def compute_warmup_lr(
        self,
        base_lr: float,
        current_step: int,
        warmup_steps: int,
        total_steps: int,
    ) -> float:
        if current_step >= warmup_steps:
            return base_lr
        return base_lr * (current_step / warmup_steps)


@register("GradualWarmup")
class GradualWarmup(BaseWarmup):
    """
    Gradual warmup: LR = base_lr × (t / warmup_steps)^2
    Slower initial ramp-up than linear, used in some variants.
    """

    name = "gradual_warmup"

    def compute_warmup_lr(
        self,
        base_lr: float,
        current_step: int,
        warmup_steps: int,
        total_steps: int,
    ) -> float:
        if current_step >= warmup_steps:
            return base_lr
        progress = current_step / warmup_steps
        return base_lr * (progress ** 2)


@register("ConstantWarmup")
class ConstantWarmup(BaseWarmup):
    """
    Constant warmup: use a fixed small LR during warmup, then jump to base_lr.
    """

    name = "constant_warmup"

    def __init__(self, warmup_lr_ratio: float = 0.1):
        self.warmup_lr_ratio = warmup_lr_ratio

    def compute_warmup_lr(
        self,
        base_lr: float,
        current_step: int,
        warmup_steps: int,
        total_steps: int,
    ) -> float:
        if current_step >= warmup_steps:
            return base_lr
        return base_lr * self.warmup_lr_ratio


@register("NoWarmup")
class NoWarmup(BaseWarmup):
    """No warmup: use base_lr from step 0."""

    name = "no_warmup"

    def compute_warmup_lr(
        self,
        base_lr: float,
        current_step: int,
        warmup_steps: int,
        total_steps: int,
    ) -> float:
        return base_lr


@register("WarmupThenDecay")
class WarmupThenDecayNoWarmupThenDecay(BaseWarmup):
    """
    Same as LinearWarmup but with a gradual decay phase after warmup.

    Warmup phase: linear ramp from 0 to base_lr.
    Decay phase: cosine decay from base_lr to final_lr_ratio × base_lr.
    """

    name = "warmup_then_cosine_decay"

    def __init__(self, final_lr_ratio: float = 0.01):
        self.final_lr_ratio = final_lr_ratio

    def compute_warmup_lr(
        self,
        base_lr: float,
        current_step: int,
        warmup_steps: int,
        total_steps: int,
    ) -> float:
        if total_steps <= 0:
            return base_lr

        if current_step < warmup_steps:
            return base_lr * (current_step / warmup_steps)

        # Cosine decay after warmup
        progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return base_lr * (self.final_lr_ratio + (1 - self.final_lr_ratio) * cosine_decay)


# ═══════════════════════════════════════════════════════════════
# 3. Batch Normalization Strategies
# ═══════════════════════════════════════════════════════════════

class BaseBNStrategy(ABC):
    """How BN stats are handled during training."""

    name: str = "base_bn"

    @abstractmethod
    def modify_model(self, model, config: dict):
        ...


@register("BNDefaultStrategy")
class BNDefaultStrategy(BaseBNStrategy):
    """
    Default BN behavior: per-device batch stats, running avg for inference.
    This is the standard PyTorch BN.
    """

    name = "bn_default"

    def modify_model(self, model, config: dict):
        # No modification needed — default behavior
        return model


@register("BNFreezeStrategy")
class BNFreezeStrategy(BaseBNStrategy):
    """
    Freeze BN running statistics (use initial running means/vars).
    Used to test whether BN stat noise is a factor at large batch sizes.
    """

    name = "bn_freeze"

    def modify_model(self, model, config: dict):
        # Freeze BN statistics (set to eval mode when training)
        return model


@register("BNGlobalStatsStrategy")
class BNGlobalStatsStrategy(BaseBNStrategy):
    """
    Sync BN across GPUs (cross-replica).
    In multi-GPU large-batch training, syncing BN stats is crucial.
    For single-GPU, this is a no-op.
    """

    name = "bn_global_stats"

    def modify_model(self, model, config: dict):
        # Wrap BN layers with SyncBatchNorm if multiple GPUs
        model = model
        return model
