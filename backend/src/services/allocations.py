"""返工多等工时分摊单的创建、补录、签收与结算。

并发口径：补录与签收针对同一张当前单互斥执行——补录先到则草稿升版为新草稿，
签收先到则补录只能生成已签收份额的补扣单。SQLite 写事务串行化配合行锁保证。
"""

import re

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import RunStatus, SheetKind, SheetStatus
from src.domain.allocations import (
    FACTOR_ORDER,
    FACTOR_LABELS,
    adjustment_deltas,
    allocate,
    freeze,
    snapshot_fit,
    validate_preset,
    validate_updates,
)
from src.domain.model import chronological_split, fit_gamma
from src.models.allocation import AllocationSheet, SettlementBill
from src.models.dataset import Dataset
from src.models.run import Run
from src.utils.time import utc_stamp

REWORK_PATTERN = re.compile(r'[^\W_][\w.-]{0,63}')


def _as_dict(value) -> dict:
    if hasattr(value, 'model_dump'):
        return {key: item for key, item in value.model_dump().items() if item is not None}
    if isinstance(value, dict):
        return value
    return value


def _rework_identifier(value: object) -> str:
    if isinstance(value, str) and REWORK_PATTERN.fullmatch(value.strip()):
        return value.strip()
    raise ValueError('返工工单号须以字母或数字开头，且只可使用字母、数字、下划线、点或连字符，最多 64 字符。')


def _fit_for_run(session, run: Run):
    dataset = session.get(Dataset, run.dataset_id)
    if dataset is None:
        raise LookupError('分摊所依据的来源台账已不存在')
    split = chronological_split(dataset.rows, run.settings['holdout_percent'])
    return fit_gamma(split.train, run.settings['alpha'])


def _completed_run(session, run_id: int) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise LookupError('找不到用于分摊的估时运行')
    if run.status != RunStatus.COMPLETED or run.result is None:
        raise HTTPException(409, '仅可基于成功完成的估时运行冻结分摊模型')
    return run


def _active_sheet(session, rework_id: str) -> AllocationSheet | None:
    return session.scalar(
        select(AllocationSheet)
        .where(AllocationSheet.rework_id == rework_id, AllocationSheet.superseded == 0)
        .order_by(AllocationSheet.version.desc())
    )


def _next_version(session, rework_id: str) -> int:
    latest = session.scalar(
        select(AllocationSheet.version)
        .where(AllocationSheet.rework_id == rework_id)
        .order_by(AllocationSheet.version.desc()).limit(1)
    )
    return 1 if latest is None else latest + 1


def _factor_rows(sheet: AllocationSheet) -> list[dict]:
    if sheet.kind == SheetKind.ADJUSTMENT:
        return [
            {
                'feature': key,
                'label': FACTOR_LABELS[key],
                'new_share_hours': sheet.result['factors'][index]['share_rounded'],
                'cumulative_signed_hours': sheet.cumulative_signed.get(key, 0.0),
                'delta_hours': sheet.deltas.get(key, 0.0),
            }
            for index, key in enumerate(FACTOR_ORDER)
        ]
    return [
        {
            'feature': key,
            'label': FACTOR_LABELS[key],
            'share_hours': sheet.result['factors'][index]['share_rounded'],
        }
        for index, key in enumerate(FACTOR_ORDER)
    ]


def sheet_info(sheet: AllocationSheet) -> dict:
    return {
        'id': sheet.id,
        'rework_id': sheet.rework_id,
        'version': sheet.version,
        'kind': sheet.kind,
        'run_id': sheet.run_id,
        'status': sheet.status,
        'superseded': bool(sheet.superseded),
        'created_at': sheet.created_at,
        'signed_at': sheet.signed_at,
        'note': sheet.note,
        'preset': sheet.preset,
        'measured': sheet.measured,
        'base_hours': sheet.result['base_hours'],
        'actual_hours': sheet.result['actual_hours'],
        'extra_hours': sheet.result['extra_hours'],
        'factors': _factor_rows(sheet),
        'marginals': [
            {'feature': item['feature'], 'label': item['label'], 'marginals': item['marginals']}
            for item in sheet.result['factors']
        ],
        'bill_id': sheet.bill_id,
    }


def create_sheet(session, payload, actor) -> dict:
    rework_id = _rework_identifier(payload.rework_id)
    preset = validate_preset(_as_dict(payload.preset))
    updates = validate_updates(_as_dict(payload.measured)) if payload.measured else {}
    run = _completed_run(session, payload.run_id)
    if _active_sheet(session, rework_id) is not None:
        raise HTTPException(409, '该返工单已有未作废分摊单，请通过补录更新实测或先处理当前单。')
    fitted = _fit_for_run(session, run)
    model = freeze(snapshot_fit(fitted))
    result = allocate(preset, updates, model)
    sheet = AllocationSheet(
        rework_id=rework_id, version=1, kind=SheetKind.SHARE, run_id=run.id,
        created_by=actor.id, created_at=utc_stamp(), status=SheetStatus.DRAFT, superseded=0,
        model_snapshot=snapshot_fit(fitted), preset=preset, measured=result['measured'], result=result,
    )
    session.add(sheet)
    try:
        session.commit()
    except IntegrityError as error:
        session.rollback()
        raise HTTPException(409, '该返工单已有未作废分摊单，并发请求未生效。') from error
    return sheet_info(sheet)


def backfill(session, rework_id: str, payload, actor) -> dict:
    rework_id = _rework_identifier(rework_id)
    updates = validate_updates(_as_dict(payload.measured))
    # 对当前单加锁，使补录与同单签收在写事务层面串行。
    sheet = session.scalar(
        select(AllocationSheet)
        .where(AllocationSheet.rework_id == rework_id, AllocationSheet.superseded == 0)
        .order_by(AllocationSheet.version.desc()).with_for_update()
    )
    if sheet is None:
        raise LookupError('找不到该返工单的当前分摊单')
    if sheet.kind == SheetKind.ADJUSTMENT and sheet.status == SheetStatus.DRAFT:
        raise HTTPException(409, '补扣单须先签收留证，再继续补录实测。')

    measured = {**sheet.measured, **updates}
    model = freeze(sheet.model_snapshot)  # 晚到实测：仍按原模型重算整单份额。
    # 与预设不同的条件即当前已知实测，未补录的因子沿用预设值、份额自然为 0。
    changed = {key: measured[key] for key in FACTOR_ORDER if measured[key] != sheet.preset[key]}
    result = allocate(sheet.preset, changed, model)

    if sheet.status == SheetStatus.DRAFT:
        # 未签收：作废旧草稿，升版换新单，旧草稿仅作审计痕迹保留。
        sheet.superseded = 1
        sheet.note = f'补录作废，由版本 {sheet.version + 1} 接续。'
        replacement = AllocationSheet(
            rework_id=rework_id, version=sheet.version + 1, kind=SheetKind.SHARE, run_id=sheet.run_id,
            created_by=actor.id, created_at=utc_stamp(), status=SheetStatus.DRAFT, superseded=0,
            model_snapshot=sheet.model_snapshot, preset=sheet.preset,
            measured=result['measured'], result=result,
        )
        session.add(replacement)
        session.commit()
        return sheet_info(replacement)

    # 已签收：旧单留作凭据，按新份额与累计签收份额的差额开补扣单。
    cumulative = _cumulative_signed(session, rework_id)
    deltas = adjustment_deltas(result, cumulative)
    adjustment = AllocationSheet(
        rework_id=rework_id, version=_next_version(session, rework_id),
        kind=SheetKind.ADJUSTMENT, run_id=sheet.run_id, created_by=actor.id,
        created_at=utc_stamp(), status=SheetStatus.DRAFT, superseded=0,
        model_snapshot=sheet.model_snapshot, preset=sheet.preset,
        measured=result['measured'], result=result,
        cumulative_signed=cumulative, deltas=deltas,
    )
    session.add(adjustment)
    try:
        session.commit()
    except IntegrityError as error:
        session.rollback()
        raise HTTPException(409, '该返工单存在未处理的草稿，请先签收或作废后再补录。') from error
    return sheet_info(adjustment)


def _cumulative_signed(session, rework_id: str) -> dict[str, float]:
    statement = select(AllocationSheet).where(
        AllocationSheet.rework_id == rework_id,
        AllocationSheet.status == SheetStatus.SIGNED,
        AllocationSheet.superseded == 0,
    )
    total = {key: 0.0 for key in FACTOR_ORDER}
    for signed in session.scalars(statement):
        if signed.kind == SheetKind.ADJUSTMENT:
            for key in FACTOR_ORDER:
                total[key] += signed.deltas.get(key, 0.0)
        else:
            for index, key in enumerate(FACTOR_ORDER):
                total[key] += signed.result['factors'][index]['share_rounded']
    return {key: round(total[key], 2) for key in FACTOR_ORDER}


def sign_sheet(session, sheet_id: int, payload, actor) -> dict:
    sheet = session.get(AllocationSheet, sheet_id, with_for_update=True)
    if sheet is None or sheet.superseded == 1:
        raise LookupError('找不到可签收的当前分摊单')
    if sheet.status != SheetStatus.DRAFT:
        raise HTTPException(409, '分摊单仅可签收一次，已签单据留作凭据不可改动')
    sheet.status = SheetStatus.SIGNED
    sheet.signed_by = actor.id
    sheet.signed_at = utc_stamp()
    sheet.note = payload.note
    session.commit()
    return sheet_info(sheet)


def list_sheets(session, actor) -> list[dict]:
    statement = select(AllocationSheet).order_by(
        AllocationSheet.rework_id, AllocationSheet.version, AllocationSheet.id)
    if actor.role == 'viewer':
        statement = statement.where(AllocationSheet.status == SheetStatus.SIGNED,
                                    AllocationSheet.superseded == 0)
    return [sheet_info(sheet) for sheet in session.scalars(statement)]


def get_sheet(session, sheet_id: int, actor) -> dict:
    sheet = session.get(AllocationSheet, sheet_id)
    if sheet is None:
        raise LookupError('找不到分摊单')
    if actor.role == 'viewer' and (sheet.status != SheetStatus.SIGNED or sheet.superseded == 1):
        raise LookupError('找不到可查看的已签收分摊单')
    return sheet_info(sheet)


def settlement_sheets(session) -> list[AllocationSheet]:
    return list(session.scalars(
        select(AllocationSheet)
        .where(AllocationSheet.status == SheetStatus.SIGNED, AllocationSheet.superseded == 0)
        .order_by(AllocationSheet.rework_id, AllocationSheet.version, AllocationSheet.id)
    ))


def _pending_sheets(session) -> list[AllocationSheet]:
    return list(session.scalars(
        select(AllocationSheet)
        .where(AllocationSheet.status == SheetStatus.SIGNED,
               AllocationSheet.superseded == 0,
               AllocationSheet.bill_id.is_(None))
        .order_by(AllocationSheet.rework_id, AllocationSheet.version, AllocationSheet.id)
    ))


def settle(session, idempotency_key: str, actor) -> dict:
    """结算只导出已签且未作废的单；重试同一幂等键不重复开单。"""
    existing = session.scalar(
        select(SettlementBill).where(SettlementBill.idempotency_key == idempotency_key))
    if existing is not None:
        return {'bill_no': existing.bill_no, 'retry': True,
                'sheets': [sheet_info(sheet) for sheet in settlement_sheets(session)]}
    pending = _pending_sheets(session)
    if not pending:
        raise HTTPException(409, '没有待结算的已签收分摊单，重试请沿用原幂等键。')
    bill = SettlementBill(bill_no=f'BILL-{idempotency_key}', idempotency_key=idempotency_key,
                          created_by=actor.id, created_at=utc_stamp())
    session.add(bill)
    session.flush()
    for sheet in pending:
        sheet.bill_id = bill.id
    try:
        session.commit()
    except IntegrityError as error:
        session.rollback()
        existing = session.scalar(
            select(SettlementBill).where(SettlementBill.idempotency_key == idempotency_key))
        if existing is not None:
            return {'bill_no': existing.bill_no, 'retry': True,
                    'sheets': [sheet_info(sheet) for sheet in settlement_sheets(session)]}
        raise HTTPException(409, '结算单号冲突，请更换幂等键后重试。') from error
    return {'bill_no': bill.bill_no, 'retry': False,
            'sheets': [sheet_info(sheet) for sheet in settlement_sheets(session)]}


def bill_number(session, bill_id: int | None) -> str | None:
    if bill_id is None:
        return None
    bill = session.get(SettlementBill, bill_id)
    return bill.bill_no if bill else None
