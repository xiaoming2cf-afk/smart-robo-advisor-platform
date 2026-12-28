"""One authoritative run per student. Each mutation includes its expected revision."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import Field
from sqlalchemy import update
from sqlalchemy.orm import Session

from . import engine
from .accounts import DB, Body, Student, commit, record
from .database import Account, Experiment, now

router = APIRouter()
STALE = "另一页面已更新实验，请刷新后核对最新进度。"


class Start(Body):
    roleId: str = Field(min_length=1, max_length=32)


class Advance(Body):
    revision: int = Field(ge=0)


class Trade(Advance):
    assetId: str = Field(min_length=1, max_length=32)
    side: Literal["buy", "sell"]
    quantity: int = Field(ge=1, le=10_000_000)


@router.post("/start")
def start(data: Start, db: DB, user: Student):
    try:
        state = engine.start(data.roleId)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    db.add(Experiment(student_id=user.id, revision=0, snapshot=state))
    record(db, user, "start", roleId=data.roleId, score=state["score"])
    commit(db, "已选择投资角色，请刷新查看现有实验。")
    return state


def apply(db: Session, user: Account, data: Advance):
    run = db.get(Experiment, user.id)
    if not run:
        raise HTTPException(409, "请先选择角色。")
    if data.revision != run.revision:
        raise HTTPException(409, STALE)
    stamp = now()
    try:
        if isinstance(data, Trade):
            state = engine.trade(run.snapshot, data.model_dump())
            state["trades"][-1]["createdAt"] = stamp
            action = "trade"
        else:
            state = engine.advance(run.snapshot)
            state["reports"][-1]["createdAt"] = stamp
            action = "advance"
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    result = db.execute(update(Experiment).where(
        Experiment.student_id == user.id, Experiment.revision == data.revision,
    ).values(snapshot=state, revision=state["revision"], updated_at=stamp))
    if result.rowcount != 1:
        raise HTTPException(409, STALE)
    record(db, user, action, **data.model_dump(), score=state["score"], profit=state["profit"])
    db.commit()
    return state


@router.post("/trade")
def trade(data: Trade, db: DB, user: Student):
    return apply(db, user, data)


@router.post("/advance")
def advance(data: Advance, db: DB, user: Student):
    return apply(db, user, data)
