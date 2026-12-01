"""
Tests for the ablation study config building and strategy logic.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ablations import (
    AblationConfig,
    build_ablation_configs,
    LinearScalingRule,
    NoScalingRule,
    SqrtScalingRule,
    LinearWarmup,
    GradualWarmup,
    ConstantWarmup,
    NoWarmup,
    BNDefaultStrategy,
)


def test_linear_scaling_rule():
    """Linear Scaling Rule: batch × k → LR × k"""
    rule = LinearScalingRule()
    assert rule.compute_lr(0.001, 128, 128) == 0.001
    assert rule.compute_lr(0.001, 256, 128) == 0.002
    assert rule.compute_lr(0.001, 512, 128) == 0.004
    assert rule.compute_lr(0.001, 1024, 128) == 0.008
    print("  ✓ LinearScalingRule")


def test_no_scaling_rule():
    """No scaling: LR stays constant"""
    rule = NoScalingRule()
    assert rule.compute_lr(0.001, 128, 128) == 0.001
    assert rule.compute_lr(0.001, 1024, 128) == 0.001
    print("  ✓ NoScalingRule")


def test_sqrt_scaling_rule():
    """Sqrt scaling: LR × sqrt(batch_ratio)"""
    import math
    rule = SqrtScalingRule()
    assert rule.compute_lr(0.001, 128, 128) == 0.001
    expected = 0.001 * math.sqrt(4.0)  # 1024/128 = 8
    assert abs(rule.compute_lr(0.001, 1024, 128) - 0.002828) < 1e-5
    print("  ✓ SqrtScalingRule")


def test_linear_warmup():
    """Linear warmup: LR = base_lr × (t / warmup_steps)"""
    warmup = LinearWarmup()
    base_lr = 0.01
    steps = 100
    assert warmup.compute_warmup_lr(base_lr, 0, steps, steps) == 0.0
    assert abs(warmup.compute_warmup_lr(base_lr, 50, steps, steps) - 0.005) < 1e-9
    assert warmup.compute_warmup_lr(base_lr, 100, steps, steps) == base_lr
    assert warmup.compute_warmup_lr(base_lr, 200, steps, steps) == base_lr
    print("  ✓ LinearWarmup")


def test_gradual_warmup():
    """Gradual warmup: LR = base_lr × (t / warmup_steps)²"""
    warmup = GradualWarmup()
    base_lr = 0.01
    steps = 100
    assert warmup.compute_warmup_lr(base_lr, 0, steps, steps) == 0.0
    assert abs(warmup.compute_warmup_lr(base_lr, 50, steps, steps) - 0.0025) < 1e-9
    assert warmup.compute_warmup_lr(base_lr, 100, steps, steps) == base_lr
    print("  ✓ GradualWarmup")


def test_no_warmup():
    """No warmup: always returns base LR"""
    warmup = NoWarmup()
    assert warmup.compute_warmup_lr(0.01, 0, 100, 100) == 0.01
    assert warmup.compute_warmup_lr(0.01, 50, 100, 100) == 0.01
    assert warmup.compute_warmup_lr(0.01, 200, 100, 100) == 0.01
    print("  ✓ NoWarmup")


def test_constant_warmup():
    """Constant warmup: fixed fraction until warmup ends"""
    warmup = ConstantWarmup(warmup_lr_ratio=0.1)
    base_lr = 0.01
    steps = 100
    assert abs(warmup.compute_warmup_lr(base_lr, 0, steps, steps) - 0.001) < 1e-9
    assert abs(warmup.compute_warmup_lr(base_lr, 50, steps, steps) - 0.001) < 1e-9
    assert warmup.compute_warmup_lr(base_lr, 100, steps, steps) == base_lr
    print("  ✓ ConstantWarmup")


def test_ablation_config_to_config():
    """AblationConfig.to_config() produces correct config dict"""
    ac = AblationConfig(
        name="test_bs256_scaled_wu",
        batch_size=256,
        lr_scaling=LinearScalingRule(),
        warmup=LinearWarmup(),
        warmup_steps=100,
        base_lr=0.001,
        bn_strategy=BNDefaultStrategy(),
        tags=["bs=256", "lr=scaled", "wu=linear"],
    )

    base = {
        "data": {"batch_size": 128},
        "optimizer": {"name": "SGD", "lr": 0.001, "weight_decay": 1e-4},
        "training": {"epochs": 50},
    }
    result = ac.to_config(base)

    assert result["data"]["batch_size"] == 256
    assert result["optimizer"]["lr"] == 0.002  # scaled
    assert result["training"]["warmup_steps"] == 100
    assert result["ablation"]["name"] == "test_bs256_scaled_wu"
    assert result["ablation"]["batch_size"] == 256
    assert result["ablation"]["effective_lr"] == 0.002
    print("  ✓ AblationConfig.to_config()")


def test_build_ablation_configs():
    """build_ablation_configs creates correct number of cells"""
    base = {
        "data": {"batch_size": 128},
        "optimizer": {"name": "SGD", "lr": 0.001},
        "training": {"epochs": 50},
    }

    configs = build_ablation_configs(
        base,
        batch_sizes=[128, 256],
        lr_scaling_strategies=[("scaled", LinearScalingRule())],
        warmup_strategies=[("linear_warmup", LinearWarmup()), ("no_warmup", NoWarmup())],
        bn_strategies=[("bn_default", BNDefaultStrategy())],
        warmup_steps_config=[(0, 0), (100, 0)],
        base_lr=0.001,
    )

    # 2 batch sizes × 1 scaling × 2 warmup strategies × 2 steps configs
    # no_warmup + steps=100 skipped, rest allowed = 2 × 3 = 6
    assert len(configs) == 6, f"Expected 6 configs, got {len(configs)}"
    names = {c.name for c in configs}
    assert "bs128_scaled_linear_warmup_bn_default" in names
    assert "bs128_scaled_linear_warmup_bn_default_wu100" in names
    assert "bs128_scaled_no_warmup_bn_default" in names
    assert "bs256_scaled_no_warmup_bn_default" in names
    assert "bs128_scaled_no_warmup_bn_default_wu100" not in names
    assert "bs256_scaled_no_warmup_bn_default_wu100" not in names
    print("  ✓ build_ablation_configs")


def test_bn_default_strategy():
    """BNDefaultStrategy returns the model unchanged"""
    strategy = BNDefaultStrategy()
    model = "mock_model"
    assert strategy.modify_model(model, {}) == model
    print("  ✓ BNDefaultStrategy")


def test_compute_effective_lr():
    """AblationConfig.compute_effective_lr uses the scaling strategy"""
    ac = AblationConfig(
        name="test",
        batch_size=512,
        lr_scaling=LinearScalingRule(),
        warmup=NoWarmup(),
        base_lr=0.001,
    )
    # 512/128 = 4, LR = 0.001 * 4 = 0.004
    assert abs(ac.compute_effective_lr(128) - 0.004) < 1e-9
    print("  ✓ compute_effective_lr")


if __name__ == "__main__":
    test_linear_scaling_rule()
    test_no_scaling_rule()
    test_sqrt_scaling_rule()
    test_linear_warmup()
    test_gradual_warmup()
    test_no_warmup()
    test_constant_warmup()
    test_ablation_config_to_config()
    test_build_ablation_configs()
    test_bn_default_strategy()
    test_compute_effective_lr()
    print("\n✅ All ablation config tests passed!")
