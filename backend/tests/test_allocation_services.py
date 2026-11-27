"""分摊单生命周期：草稿升版、签收留证、补扣差额、并发与结算幂等。"""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import Role, SheetKind, SheetStatus
from src.domain.allocations import FACTOR_ORDER
from src.models.allocation import AllocationSheet, SettlementBill
from src.services import allocations as svc

PRESET = {'film_um': 74.0, 'temperature_c': 20.0, 'humidity_pct': 67.0}


def _payload(rework_id, run_id, measured=None):
    return SimpleNamespace(rework_id=rework_id, run_id=run_id, preset=PRESET, measured=measured)


def _backfill(measured):
    return SimpleNamespace(measured=measured)


def _note(text='签收确认1234'):
    return SimpleNamespace(note=text)


@pytest.fixture()
def actors(session, seed):
    return {
        'admin': SimpleNamespace(id=seed['accounts'][Role.ADMIN.value], role=Role.ADMIN.value),
        'analyst': SimpleNamespace(id=seed['accounts'][Role.ANALYST.value], role=Role.ANALYST.value),
    }


def test_backfill_on_unsigned_draft_replaces_sheet(session, seed, actors):
    rework = 'RW-DRAFT-REPLACE'
    first = svc.create_sheet(session, _payload(rework, seed['run_id'], {'film_um': 90.0}), actors['analyst'])
    second = svc.backfill(session, rework, _backfill({'humidity_pct': 75.0}), actors['analyst'])
    assert second['version'] == 2 and second['status'] == SheetStatus.DRAFT
    old = session.get(AllocationSheet, first['id'])
    assert old.superseded == 1
    # 同一返工单至多一张未作废草稿（部分唯一索引保证）。
    assert session.scalar(
        select(AllocationSheet).where(AllocationSheet.rework_id == rework,
                                      AllocationSheet.status == SheetStatus.DRAFT,
                                      AllocationSheet.superseded == 0)
    ).id == second['id']
    # 整单按原模型重算：两位小数份额闭合到两位小数总增减（原始 Shapley 份额由领域测试保证精确闭合）。
    assert sum(f['share_hours'] for f in second['factors']) == pytest.approx(
        round(second['extra_hours'], 2), abs=1e-9)


def test_signed_sheet_is_immutable_evidence_and_late_backfill_creates_adjustment(session, seed, actors):
    rework = 'RW-SIGNED-ADJ'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id'],
                                               {'film_um': 90.0, 'temperature_c': 18.0}), actors['analyst'])
    signed = svc.sign_sheet(session, draft['id'], _note(), actors['admin'])
    assert signed['status'] == SheetStatus.SIGNED and signed['signed_at']
    with pytest.raises(HTTPException) as conflict:
        svc.sign_sheet(session, draft['id'], _note('再次签收1234'), actors['admin'])
    assert conflict.value.status_code == 409

    adjustment = svc.backfill(session, rework, _backfill({'film_um': 100.0}), actors['analyst'])
    assert adjustment['kind'] == SheetKind.ADJUSTMENT and adjustment['status'] == SheetStatus.DRAFT
    for factor in adjustment['factors']:
        assert factor['delta_hours'] == round(
            factor['new_share_hours'] - factor['cumulative_signed_hours'], 2)
    # 原已签单保留且未作废，仍是凭据。
    original = session.get(AllocationSheet, draft['id'])
    assert original.status == SheetStatus.SIGNED and original.superseded == 0


def test_pending_adjustment_must_be_signed_before_more_backfill(session, seed, actors):
    rework = 'RW-PENDING-ADJ'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id'], {'film_um': 90.0}), actors['analyst'])
    svc.sign_sheet(session, draft['id'], _note(), actors['admin'])
    svc.backfill(session, rework, _backfill({'humidity_pct': 75.0}), actors['analyst'])
    with pytest.raises(HTTPException) as conflict:
        svc.backfill(session, rework, _backfill({'temperature_c': 18.0}), actors['analyst'])
    assert conflict.value.status_code == 409


def test_cumulative_signed_chains_share_and_adjustments(session, seed, actors):
    rework = 'RW-CHAIN'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id'],
                                               {'film_um': 90.0, 'temperature_c': 18.0, 'humidity_pct': 75.0}),
                             actors['analyst'])
    svc.sign_sheet(session, draft['id'], _note(), actors['admin'])
    first_adjustment = svc.backfill(session, rework, _backfill({'film_um': 100.0}), actors['analyst'])
    svc.sign_sheet(session, first_adjustment['id'], _note('补扣签收1234'), actors['admin'])
    second = svc.backfill(session, rework, _backfill({'humidity_pct': 80.0}), actors['analyst'])
    # 累计签收 = 首张分摊份额 + 第一张补扣差额。
    for factor in second['factors']:
        expected = round(
            draft['factors'][FACTOR_ORDER.index(factor['feature'])]['share_hours']
            + first_adjustment['factors'][FACTOR_ORDER.index(factor['feature'])]['delta_hours'], 2)
        assert factor['cumulative_signed_hours'] == expected


def test_duplicate_open_sheet_is_rejected_even_under_concurrent_insert(session, seed, actors):
    rework = 'RW-CONCURRENT'
    svc.create_sheet(session, _payload(rework, seed['run_id'], {'film_um': 90.0}), actors['analyst'])
    session.commit()
    # 绕过服务直接插入第二张未作废草稿，部分唯一索引必须拦截。
    rogue = AllocationSheet(
        rework_id=rework, version=9, kind=SheetKind.SHARE, run_id=seed['run_id'],
        created_by=actors['analyst'].id, created_at='2026-11-27T00:00:00+00:00',
        status=SheetStatus.DRAFT, superseded=0, model_snapshot={}, preset=PRESET,
        measured=PRESET, result={'factors': [], 'extra_hours': 0.0})
    session.add(rogue)
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_settlement_exports_only_signed_live_sheets_and_is_idempotent(session, seed, actors):
    rework = 'RW-SETTLE-ISOLATED'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id'], {'film_um': 90.0}), actors['analyst'])
    # 该返工单只有草稿：没有待开票的已签单时拒绝。
    with pytest.raises(HTTPException) as conflict:
        svc.settle(session, f'K-EMPTY-{rework}', actors['admin'])
    assert conflict.value.status_code == 409
    svc.sign_sheet(session, draft['id'], _note(), actors['admin'])

    key = f'K-{rework}'
    first = svc.settle(session, key, actors['admin'])
    assert first['retry'] is False and first['bill_no'] == f'BILL-{key}'
    retry = svc.settle(session, key, actors['admin'])
    assert retry['retry'] is True and retry['bill_no'] == first['bill_no']
    assert session.scalar(select(SettlementBill).where(SettlementBill.idempotency_key == key)) is not None
    assert session.query(SettlementBill).filter(SettlementBill.idempotency_key == key).count() == 1

    # 已全部开票，换新键不开空票。
    with pytest.raises(HTTPException) as conflict:
        svc.settle(session, f'K2-{rework}', actors['admin'])
    assert conflict.value.status_code == 409

    # 再补录签收后二次结算，新票只挂新单；旧凭据票据不变。
    adjustment = svc.backfill(session, rework, _backfill({'humidity_pct': 80.0}), actors['analyst'])
    svc.sign_sheet(session, adjustment['id'], _note('补扣签收1234'), actors['admin'])
    second = svc.settle(session, f'K2-{rework}', actors['admin'])
    assert second['retry'] is False
    old = session.get(AllocationSheet, draft['id'])
    new = session.get(AllocationSheet, adjustment['id'])
    assert svc.bill_number(session, old.bill_id) == first['bill_no']
    assert svc.bill_number(session, new.bill_id) == second['bill_no']


def test_viewer_only_sees_signed_live_sheets(session, seed, actors):
    rework = 'RW-VIEWER'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id'], {'film_um': 90.0}), actors['analyst'])
    viewer = SimpleNamespace(role=Role.VIEWER.value)
    assert all(sheet['rework_id'] != rework for sheet in svc.list_sheets(session, viewer))
    svc.sign_sheet(session, draft['id'], _note(), actors['admin'])
    visible = [sheet for sheet in svc.list_sheets(session, viewer) if sheet['rework_id'] == rework]
    assert len(visible) == 1 and visible[0]['status'] == SheetStatus.SIGNED


def test_no_measurement_draft_has_zero_shares(session, seed, actors):
    rework = 'RW-ZERO'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id']), actors['analyst'])
    assert draft['extra_hours'] == 0.0
    assert all(factor['share_hours'] == 0.0 for factor in draft['factors'])


def test_backfill_toward_preset_produces_negative_reversal_delta(session, seed, actors):
    rework = 'RW-REVERSAL'
    draft = svc.create_sheet(session, _payload(rework, seed['run_id'], {'film_um': 120.0}), actors['analyst'])
    svc.sign_sheet(session, draft['id'], _note(), actors['admin'])
    adjustment = svc.backfill(session, rework, _backfill({'film_um': 75.0}), actors['analyst'])
    film_delta = next(f['delta_hours'] for f in adjustment['factors'] if f['feature'] == 'film_um')
    assert film_delta < 0
    signed_share = next(f['share_hours'] for f in draft['factors'] if f['feature'] == 'film_um')
    new_share = next(f['new_share_hours'] for f in adjustment['factors'] if f['feature'] == 'film_um')
    assert film_delta == round(new_share - signed_share, 2)


def test_out_of_range_conditions_are_rejected(session, seed, actors):
    with pytest.raises(ValueError):
        svc.create_sheet(
            session,
            SimpleNamespace(rework_id='RW-RANGE', run_id=seed['run_id'],
                            preset={'film_um': 5.0, 'temperature_c': 20.0, 'humidity_pct': 67.0},
                            measured=None),
            actors['analyst'])
    draft = svc.create_sheet(session, _payload('RW-RANGE-2', seed['run_id']), actors['analyst'])
    svc.sign_sheet(session, draft['id'], _note(), actors['admin'])
    with pytest.raises(ValueError):
        svc.backfill(session, 'RW-RANGE-2', _backfill({'temperature_c': 99.0}), actors['analyst'])
