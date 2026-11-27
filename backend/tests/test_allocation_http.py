"""分摊接口的角色权限、请求校验与结算 CSV 契约。"""

import csv
import io

import pytest

from src.routes.allocations import SHARE_COLUMNS


@pytest.fixture()
def rework_id():
    return 'RW-HTTP-LIFECYCLE'


def _create_body(rework_id, run_id):
    return {
        'rework_id': rework_id,
        'run_id': run_id,
        'preset': {'film_um': 74, 'temperature_c': 20, 'humidity_pct': 67},
        'measured': {'film_um': 90, 'temperature_c': 18, 'humidity_pct': 75},
    }


def test_role_permissions_and_full_flow(client, tokens, seed, rework_id):
    # 未登录拒绝。
    assert client.get('/api/allocations').status_code == 401
    # 读者不能开单。
    response = client.post('/api/allocations', json=_create_body(rework_id, seed['run_id']),
                           headers=tokens['viewer'])
    assert response.status_code == 403

    response = client.post('/api/allocations', json=_create_body(rework_id, seed['run_id']),
                           headers=tokens['analyst'])
    assert response.status_code == 201
    sheet = response.json()
    assert [f['feature'] for f in sheet['factors']] == ['film_um', 'temperature_c', 'humidity_pct']
    assert all(len(m['marginals']) == 6 for m in sheet['marginals'])

    # 重复开单冲突。
    conflict = client.post('/api/allocations', json=_create_body(rework_id, seed['run_id']),
                           headers=tokens['analyst'])
    assert conflict.status_code == 409

    # 分析员不能签收。
    assert client.post(f"/api/allocations/{sheet['id']}/sign",
                       json={'note': '签收确认1234'}, headers=tokens['analyst']).status_code == 403
    signed = client.post(f"/api/allocations/{sheet['id']}/sign",
                         json={'note': '签收确认1234'}, headers=tokens['admin'])
    assert signed.status_code == 201 and signed.json()['status'] == 'signed'

    # 晚到实测：补扣单。
    backfill = client.post(f'/api/allocations/{rework_id}/backfill',
                           json={'measured': {'film_um': 100}}, headers=tokens['analyst'])
    assert backfill.status_code == 201
    adjustment = backfill.json()
    assert adjustment['kind'] == 'adjustment'
    client.post(f"/api/allocations/{adjustment['id']}/sign",
                json={'note': '补扣签收1234'}, headers=tokens['admin'])

    # 结算幂等。
    key = f'HTTP-{rework_id}'
    first = client.post('/api/allocations/settle', json={'idempotency_key': key},
                        headers=tokens['admin'])
    assert first.status_code == 201 and first.json()['retry'] is False
    retry = client.post('/api/allocations/settle', json={'idempotency_key': key},
                        headers=tokens['admin'])
    assert retry.json()['retry'] is True and retry.json()['bill_no'] == first.json()['bill_no']
    # 分析员不能结算。
    assert client.post('/api/allocations/settle', json={'idempotency_key': f'X-{rework_id}'},
                       headers=tokens['analyst']).status_code == 403


def test_request_validation(client, tokens, seed):
    body = _create_body('RW-VALIDATION', seed['run_id'])
    body['preset']['film_um'] = 999
    assert client.post('/api/allocations', json=body, headers=tokens['analyst']).status_code == 422
    body = _create_body('RW-VALIDATION-2', seed['run_id'])
    body['preset']['unknown'] = 1
    assert client.post('/api/allocations', json=body, headers=tokens['analyst']).status_code == 422
    missing = {'rework_id': 'RW-VALIDATION-3', 'run_id': seed['run_id'],
               'preset': {'film_um': 74, 'temperature_c': 20}}
    assert client.post('/api/allocations', json=missing, headers=tokens['analyst']).status_code == 422


def test_settlement_csv_contract(client, tokens, seed):
    rework_id = 'RW-HTTP-CSV'
    created = client.post('/api/allocations', json=_create_body(rework_id, seed['run_id']),
                          headers=tokens['analyst'])
    assert created.status_code == 201
    client.post(f"/api/allocations/{created.json()['id']}/sign",
                json={'note': '签收确认1234'}, headers=tokens['admin'])
    key = f'HTTP-{rework_id}'
    settled = client.post('/api/allocations/settle', json={'idempotency_key': key},
                          headers=tokens['admin'])
    assert settled.status_code == 201
    ticket = settled.json()['bill_no']

    response = client.get('/api/allocations/settlement/export', headers=tokens['admin'])
    assert response.status_code == 200
    reader = csv.DictReader(io.StringIO(response.text.lstrip('﻿')))
    assert reader.fieldnames == list(SHARE_COLUMNS)
    rows = list(reader)
    mine = [row for row in rows if row['rework_id'] == rework_id]
    assert mine and all(row['bill_no'] == ticket for row in mine)
    assert {row['kind'] for row in mine} == {'分摊单'}
    # 按票过滤。
    filtered = client.get(f'/api/allocations/settlement/export?bill_no={ticket}',
                          headers=tokens['admin'])
    filtered_rows = list(csv.DictReader(io.StringIO(filtered.text.lstrip('﻿'))))
    assert {row['bill_no'] for row in filtered_rows} == {ticket}
    # 读者不能导出结算（仅负责人）。
    assert client.get('/api/allocations/settlement/export', headers=tokens['viewer']).status_code == 403


def test_unknown_sheet_returns_404(client, tokens):
    response = client.get('/api/allocations/999999', headers=tokens['admin'])
    assert response.status_code == 404
