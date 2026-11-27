from fastapi import APIRouter, Query, Response
from fastapi.responses import JSONResponse

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.allocations import AllocationCreate, BackfillCreate, SignCreate, SettleCreate
from src.services import allocations
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/allocations')

SHARE_COLUMNS = {
    'rework_id': '返工工单号',
    'version': '单据版本',
    'kind': '单据类型',
    'feature': '工艺条件',
    'amount_hours': '结算金额（小时）',
    'extra_hours': '本单多等工时（小时）',
    'signed_at': '签收时间',
    'bill_no': '结算单号',
}


def _settlement_rows(session, sheets: list) -> list[dict]:
    rows = []
    for sheet in sheets:
        info = allocations.sheet_info(sheet)
        bill_no = allocations.bill_number(session, sheet.bill_id) or '未开单'
        for factor in info['factors']:
            amount = factor['delta_hours'] if sheet.kind == 'adjustment' else factor['share_hours']
            rows.append({
                'rework_id': sheet.rework_id,
                'version': sheet.version,
                'kind': '补扣单' if sheet.kind == 'adjustment' else '分摊单',
                'feature': factor['label'],
                'amount_hours': amount,
                'extra_hours': round(sheet.result['extra_hours'], 2),
                'signed_at': sheet.signed_at,
                'bill_no': bill_no,
            })
    return rows


@router.get('')
def list_all(session: Db, actor: Actor):
    return allocations.list_sheets(session, actor)


@router.post('', status_code=201)
def create(payload: AllocationCreate, session: Db, actor: Writer):
    return allocations.create_sheet(session, payload, actor)


@router.post('/settle', status_code=201)
def settle(payload: SettleCreate, session: Db, actor: Admin):
    return allocations.settle(session, payload.idempotency_key, actor)


@router.get('/settlement/export')
def settlement_export(session: Db, actor: Admin, bill_no: str | None = Query(default=None, max_length=64)):
    sheets = [sheet for sheet in allocations.settlement_sheets(session) if sheet.bill_id is not None]
    if bill_no is not None:
        sheets = [sheet for sheet in sheets
                  if allocations.bill_number(session, sheet.bill_id) == bill_no]
    if not sheets:
        return JSONResponse({'detail': '没有可导出的已签收结算单'}, status_code=409)
    rows = _settlement_rows(session, sheets)
    suffix = f'-{bill_no}' if bill_no else ''
    return Response(
        write_rows(list(SHARE_COLUMNS), rows), media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="settlement{suffix}.csv"'},
    )


@router.get('/{sheet_id}')
def detail(sheet_id: int, session: Db, actor: Actor):
    return allocations.get_sheet(session, sheet_id, actor)


@router.post('/{rework_id}/backfill', status_code=201)
def backfill(rework_id: str, payload: BackfillCreate, session: Db, actor: Writer):
    return allocations.backfill(session, rework_id, payload, actor)


@router.post('/{sheet_id}/sign', status_code=201)
def sign(sheet_id: int, payload: SignCreate, session: Db, actor: Admin):
    return allocations.sign_sheet(session, sheet_id, payload, actor)
