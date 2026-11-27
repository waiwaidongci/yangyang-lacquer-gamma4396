"""Shapley allocation of extra rework waiting hours.

补漆返工的多等工时按膜厚、温度、湿度三项实测条件分摊。从预设工况出发，
用同一份冻结的 Gamma 模型，遍历三个因子的全部代入顺序（3! 种排列），
每个因子分得它在各顺序下带来的工时增减的平均值，即 Shapley 值。
"""

from dataclasses import dataclass
from itertools import permutations
from math import exp, fsum, isfinite

from .model import Fit
from .records import BOUNDS, FEATURES, FIELDS

FACTOR_ORDER: tuple[str, ...] = FEATURES
FACTOR_LABELS = {key: FIELDS[key] for key in FACTOR_ORDER}
ORDER_COUNT = 6  # 3!


@dataclass(frozen=True)
class FrozenModel:
    """签收后不可变的 Gamma 对数链接模型参数，晚到实测仍按原模型重算。"""

    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefs: tuple[float, ...]
    intercept: float

    def predict_conditions(self, conditions: dict[str, float]) -> float:
        score = self.intercept
        for index, key in enumerate(FACTOR_ORDER):
            standardized = (conditions[key] - self.means[index]) / self.scales[index]
            score += self.coefs[index] * standardized
        return exp(score)


def snapshot_fit(fit: Fit) -> dict:
    """把一次拟合的模型冻结成可入库的 JSON 快照。"""
    return {
        "means": [float(value) for value in fit.scaler.mean_],
        "scales": [float(value) for value in fit.scaler.scale_],
        "coefs": [float(value) for value in fit.model.coef_],
        "intercept": float(fit.model.intercept_),
    }


def freeze(snapshot: dict) -> FrozenModel:
    return FrozenModel(
        means=tuple(snapshot["means"]),
        scales=tuple(snapshot["scales"]),
        coefs=tuple(snapshot["coefs"]),
        intercept=float(snapshot["intercept"]),
    )


def _bounded(value: object, key: str) -> float:
    low, high = BOUNDS[key]
    try:
        valid_type = isinstance(value, (str, int, float)) and not isinstance(value, bool)
        number = float(value) if valid_type else float("nan")
    except (ValueError, OverflowError):
        number = float("nan")
    if not isfinite(number) or not low <= number <= high:
        raise ValueError(f"{FIELDS[key]}须为 {low:g} 至 {high:g} 之间的有限数字。")
    return number


def _condition(values: object, label: str, complete: bool) -> dict[str, float]:
    if not isinstance(values, dict):
        raise ValueError(f"{label}须为工艺条件到数值的映射。")
    unknown = set(values) - set(FACTOR_ORDER)
    if unknown:
        raise ValueError(f"{label}包含未定义的工艺条件：{'、'.join(sorted(unknown))}。")
    if complete and set(values) != set(FACTOR_ORDER):
        missing = "、".join(FIELDS[key] for key in FACTOR_ORDER if key not in values)
        raise ValueError(f"{label}缺少工艺条件：{missing}。")
    return {key: _bounded(values[key], key) for key in values if key in FACTOR_ORDER}


def validate_preset(preset: object) -> dict[str, float]:
    return _condition(preset, "预设工况", complete=True)


def validate_updates(updates: object) -> dict[str, float]:
    checked = _condition(updates, "实测工况", complete=False)
    if not checked:
        raise ValueError("至少补录一项膜厚、温度或湿度实测值。")
    return checked


def _coalition_hours(preset: dict[str, float], measured: dict[str, float],
                     coalition: frozenset[str], model: FrozenModel) -> float:
    conditions = {key: (measured[key] if key in coalition else preset[key]) for key in FACTOR_ORDER}
    return model.predict_conditions(conditions)


def _round_shares(raw_shares: dict[str, float], extra_hours: float) -> dict[str, float]:
    rounded = {key: round(raw_shares[key], 2) for key in FACTOR_ORDER}
    residual = round(extra_hours, 2) - fsum(rounded.values())
    if residual:
        # 尾差并入绝对份额最大的因子，并列时按膜厚、温度、湿度的固定次序确定。
        target = max(FACTOR_ORDER, key=lambda key: (abs(raw_shares[key]), -FACTOR_ORDER.index(key)))
        rounded[target] = round(rounded[target] + residual, 2)
    return rounded


def allocate(preset: dict[str, float], measured_updates: dict[str, float],
             model: FrozenModel) -> dict:
    """按全排列边际均值（Shapley）分摊实测相对预设的工时增减。

    预设工况给出 v(∅)，实测逐项代入；未补录实测的因子沿用预设值，其份额为 0。
    """

    preset = validate_preset(preset)
    updates = _condition(measured_updates, "实测工况", complete=False)
    measured = {**preset, **updates}

    base_hours = _coalition_hours(preset, measured, frozenset(), model)
    actual_hours = _coalition_hours(preset, measured, frozenset(FACTOR_ORDER), model)
    extra_hours = actual_hours - base_hours

    marginals = {key: [] for key in FACTOR_ORDER}
    for order in permutations(FACTOR_ORDER):
        coalition: set[str] = set()
        previous = base_hours
        for key in order:
            coalition.add(key)
            current = _coalition_hours(preset, measured, frozenset(coalition), model)
            marginals[key].append(current - previous)
            previous = current

    raw_shares = {
        key: fsum(marginals[key]) / ORDER_COUNT for key in FACTOR_ORDER
    }
    rounded_shares = _round_shares(raw_shares, extra_hours)
    factors = [
        {
            "feature": key,
            "label": FACTOR_LABELS[key],
            "marginals": [round(value, 6) for value in marginals[key]],
            "share_hours": raw_shares[key],
            "share_rounded": rounded_shares[key],
        }
        for key in FACTOR_ORDER
    ]
    return {
        "preset": preset,
        "measured": measured,
        "measured_updates": updates,
        "base_hours": base_hours,
        "actual_hours": actual_hours,
        "extra_hours": extra_hours,
        "factors": factors,
    }


def adjustment_deltas(new_result: dict, cumulative_signed: dict[str, float]) -> dict[str, float]:
    """已签单遇晚到实测：新份额与累计签收份额的差额，即本单补扣（负值为冲回）。"""
    new_shares = {item["feature"]: item["share_rounded"] for item in new_result["factors"]}
    return {
        key: round(new_shares[key] - cumulative_signed.get(key, 0.0), 2)
        for key in FACTOR_ORDER
    }
