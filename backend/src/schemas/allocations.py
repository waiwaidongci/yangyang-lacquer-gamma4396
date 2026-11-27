from pydantic import BaseModel, ConfigDict, Field


class Conditions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    film_um: float | None = Field(default=None, ge=10, le=250)
    temperature_c: float | None = Field(default=None, ge=5, le=40)
    humidity_pct: float | None = Field(default=None, ge=15, le=95)


class AllocationCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    rework_id: str = Field(min_length=1, max_length=64)
    run_id: int = Field(gt=0)
    preset: Conditions
    measured: Conditions | None = None


class BackfillCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    measured: Conditions


class SignCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    note: str = Field(min_length=4, max_length=1000)


class SettleCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    idempotency_key: str = Field(min_length=4, max_length=64)
