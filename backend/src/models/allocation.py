from sqlalchemy import JSON, ForeignKey, Index, Integer, String, Text, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class AllocationSheet(Base):
    """补漆返工多等工时分摊单。

    kind='share' 为分摊单，kind='adjustment' 为已签单遇晚到实测后产生的补扣单；
    草稿被新版本替换时 superseded 置 1，签收过的单据始终留作凭据。
    """

    __tablename__ = 'allocation_sheets'
    __table_args__ = (
        UniqueConstraint('rework_id', 'version', name='uq_allocation_rework_version'),
        Index('ux_allocation_open_draft', 'rework_id',
              unique=True, sqlite_where=text('status = "draft" AND superseded = 0')),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    rework_id: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16), index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'))
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), index=True)
    superseded: Mapped[int] = mapped_column(Integer, default=0, index=True)
    signed_by: Mapped[int | None] = mapped_column(ForeignKey('accounts.id'), nullable=True)
    signed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    # 冻结的模型快照与分摊结果，保证晚到实测按原模型重算、单据可独立复核。
    model_snapshot: Mapped[dict] = mapped_column(JSON)
    preset: Mapped[dict] = mapped_column(JSON)
    measured: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict] = mapped_column(JSON)
    # 补扣单专用：上一累计签收份额与本次差额。
    cumulative_signed: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    deltas: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    bill_id: Mapped[int | None] = mapped_column(ForeignKey('settlement_bills.id'), nullable=True, index=True)


class SettlementBill(Base):
    """结算单：一次结算开一张票，幂等键保证重试不重复开单。"""

    __tablename__ = 'settlement_bills'

    id: Mapped[int] = mapped_column(primary_key=True)
    bill_no: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    idempotency_key: Mapped[str] = mapped_column(String(64), unique=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
