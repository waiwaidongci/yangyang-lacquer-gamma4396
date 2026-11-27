"""pytest fixtures：共享内存 SQLite，每个测试重建 schema，单据与票据互不污染。"""

import os
import tempfile

import pytest

_tmp = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
_tmp.close()
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_tmp.name}')
os.environ['SEED_DEMO'] = 'false'
os.environ['JWT_SECRET'] = 'test-secret'

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from src.config.database import Base  # noqa: E402
from src.constants.workflow import Role, RunStatus  # noqa: E402
from src.domain.fixtures import demo_rows  # noqa: E402
from src.domain.project import SPEC  # noqa: E402
from src.main import app  # noqa: E402
from src.models import Account  # noqa: E402
from src.models.run import Run  # noqa: E402
from src.services.catalog import add_dataset  # noqa: E402
from src.services.execution import calculate  # noqa: E402
from src.utils.security import hash_password  # noqa: E402

engine = create_engine(
    'sqlite:///:memory:',
    connect_args={'check_same_thread': False},
    poolclass=StaticPool,
)


@event.listens_for(engine, 'connect')
def _pragma(connection, _):
    connection.execute('PRAGMA foreign_keys = ON')


SessionFactory = sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture()
def fresh_schema():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture()
def session(fresh_schema):
    with SessionFactory() as db:
        yield db


@pytest.fixture()
def seed(fresh_schema):
    with SessionFactory() as db:
        accounts = {}
        for role in Role:
            account = Account(email=f'{role.value}@test.local', role=role,
                              password_hash=hash_password('pw-12345'))
            db.add(account)
            db.flush()
            accounts[role.value] = account.id
        dataset = add_dataset(db, SPEC['dataset_name'], demo_rows(), accounts[Role.ADMIN.value])
        result, error = calculate(dataset.rows, {'holdout_percent': 25, 'alpha': 0.01})
        assert error is None
        run = Run(label='验收运行', dataset_id=dataset.id,
                  created_by=accounts[Role.ANALYST.value],
                  created_at='2026-11-27T00:00:00+00:00',
                  settings={'holdout_percent': 25, 'alpha': 0.01},
                  result=result, error=None, status=RunStatus.COMPLETED)
        db.add(run)
        db.commit()
        return {'accounts': accounts, 'run_id': run.id}


@pytest.fixture()
def client(fresh_schema):
    import src.config.database as database

    original_engine, original_session = database.engine, database.Session
    database.engine, database.Session = engine, SessionFactory
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        database.engine, database.Session = original_engine, original_session


@pytest.fixture()
def tokens(client, seed):
    def token(role: str) -> dict:
        response = client.post('/api/auth/login',
                               json={'email': f'{role}@test.local', 'password': 'pw-12345'})
        assert response.status_code == 200
        return {'Authorization': f"Bearer {response.json()['access_token']}"}
    return {role: token(role) for role in ('admin', 'analyst', 'viewer')}
