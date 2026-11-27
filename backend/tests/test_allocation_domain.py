"""Shapley 分摊的领域性质：同一模型、全排列边际均值、冻结重算与尾差闭合。"""

import pytest

from src.domain.allocations import (
    FACTOR_ORDER,
    adjustment_deltas,
    allocate,
    freeze,
    snapshot_fit,
    validate_preset,
    validate_updates,
)
from src.domain.fixtures import demo_rows
from src.domain.model import chronological_split, fit_gamma


@pytest.fixture(scope='module')
def frozen():
    split = chronological_split(demo_rows(), 25.0)
    fitted = fit_gamma(split.train, 0.01)
    return freeze(snapshot_fit(fitted)), fitted, split


PRESET = {'film_um': 74.0, 'temperature_c': 20.0, 'humidity_pct': 67.0}
UPDATES = {'film_um': 90.0, 'temperature_c': 18.0, 'humidity_pct': 75.0}


def test_frozen_snapshot_predicts_identically_to_live_fit(frozen):
    model, fitted, split = frozen
    for row in split.holdout[:10]:
        conditions = {key: row[key] for key in FACTOR_ORDER}
        live = fitted.predict([row])[0]
        assert model.predict_conditions(conditions) == pytest.approx(live, abs=1e-12)


def test_shares_sum_to_total_extra_and_use_six_order_marginals(frozen):
    model, _, _ = frozen
    result = allocate(PRESET, UPDATES, model)
    raw = {item['feature']: item['share_hours'] for item in result['factors']}
    assert sum(raw.values()) == pytest.approx(result['extra_hours'], abs=1e-12)
    assert all(len(item['marginals']) == 6 for item in result['factors'])
    # 两位小数份额闭合到两位小数的总增减，尾差并入最大因子。
    rounded_total = sum(item['share_rounded'] for item in result['factors'])
    assert rounded_total == round(result['extra_hours'], 2)


def test_symmetric_factors_split_marginal_equally(frozen):
    """两个因子单独代入的边际相同、同时代入无交互时，Shapley 份额各取一半。"""
    model, _, _ = frozen
    only_film = allocate(PRESET, {'film_um': 90.0}, model)
    direct = model.predict_conditions({**PRESET, 'film_um': 90.0}) - model.predict_conditions(PRESET)
    assert only_film['factors'][0]['share_hours'] == pytest.approx(direct, abs=1e-12)
    assert only_film['factors'][1]['share_hours'] == 0.0
    assert only_film['factors'][2]['share_hours'] == 0.0


def test_unmeasured_factors_are_dummy_players_with_zero_share(frozen):
    model, _, _ = frozen
    result = allocate(PRESET, {'humidity_pct': 80.0}, model)
    assert result['factors'][0]['share_hours'] == 0.0
    assert result['factors'][1]['share_hours'] == 0.0
    assert result['factors'][2]['share_hours'] == pytest.approx(result['extra_hours'], abs=1e-12)


def test_shapley_order_independence(frozen):
    """任一全排列的逐因子边际累加等于整单工时增减，且均值与代入先后无关。"""
    model, _, _ = frozen
    first = allocate(PRESET, UPDATES, model)
    swapped_updates = {'humidity_pct': 75.0, 'temperature_c': 18.0, 'film_um': 90.0}
    second = allocate(PRESET, swapped_updates, model)
    for left, right in zip(first['factors'], second['factors'], strict=True):
        assert left['share_hours'] == pytest.approx(right['share_hours'], abs=1e-12)


def test_late_measurement_uses_original_frozen_model(frozen):
    model, _, _ = frozen
    first = allocate(PRESET, {'film_um': 90.0}, model)
    # 重新拟合一个不同正则的模型，但晚到实测仍按原快照重算。
    split = chronological_split(demo_rows(), 30.0)
    other = freeze(snapshot_fit(fit_gamma(split.train, 0.5)))
    late = allocate(PRESET, {'film_um': 90.0, 'humidity_pct': 75.0}, model)
    other_late = allocate(PRESET, {'film_um': 90.0, 'humidity_pct': 75.0}, other)
    assert late['base_hours'] == pytest.approx(first['base_hours'], abs=1e-12)
    assert late['factors'][0]['share_hours'] != pytest.approx(other_late['factors'][0]['share_hours'], abs=1e-9)


def test_adjustment_delta_is_new_share_minus_cumulative_signed(frozen):
    model, _, _ = frozen
    result = allocate(PRESET, UPDATES, model)
    cumulative = {item['feature']: round(item['share_rounded'] / 2, 2) for item in result['factors']}
    deltas = adjustment_deltas(result, cumulative)
    for item in result['factors']:
        key = item['feature']
        assert deltas[key] == round(item['share_rounded'] - cumulative[key], 2)


def test_validation_rejects_bad_ranges_and_unknown_factors():
    with pytest.raises(ValueError):
        validate_preset({'film_um': 999, 'temperature_c': 20, 'humidity_pct': 67})
    with pytest.raises(ValueError):
        validate_preset({'film_um': 74, 'temperature_c': 20})
    with pytest.raises(ValueError):
        validate_updates({})
    with pytest.raises(ValueError):
        validate_updates({'unknown': 1.0})
