"""Account, session and owner-only authorization endpoints."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import OrderedDict, deque
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import archive, cutover, engine
from .database import (
    USERNAME, Account, Classroom, Event, Experiment, Login, Member, hash_password, verify_password,
)

router = APIRouter()
COOKIE = "advisor_lab"
SESSION_SECONDS = 12 * 3600


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Credentials(Body):
    username: Annotated[str, StringConstraints(strip_whitespace=True, pattern=f"^{USERNAME}$")]
    password: str = Field(min_length=1, max_length=128)


class Registration(Credentials):
    password: str = Field(min_length=8, max_length=128)
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]
    role: Literal["student", "teacher"]
    studentNo: str | None = Field(default=None, max_length=40)


class PasswordChange(Body):
    oldPassword: str = Field(min_length=1, max_length=128)
    newPassword: str = Field(min_length=8, max_length=128)


class BackupRequest(Body):
    password: str = Field(min_length=1, max_length=128)


class Review(Body):
    action: Literal["approve", "reject"]


class Grant(Body):
    enabled: bool


class Throttle:
    """Per-process sliding window, with a separate allowance for a class sharing an IP."""
    def __init__(self):
        self.lock = threading.Lock()
        self.hits: OrderedDict[str, deque] = OrderedDict()

    def check(self, key: str, limit: int) -> None:
        with self.lock:
            now = time.monotonic()
            hits = self.hits.setdefault(key, deque())
            self.hits.move_to_end(key)
            if len(self.hits) > 8192:
                self.hits.popitem(last=False)
            while hits and hits[0] <= now - 60:
                hits.popleft()
            if len(hits) >= limit:
                raise HTTPException(429, "操作过于频繁，请稍后再试。")
            hits.append(now)


def throttle(request: Request, username: str) -> None:
    ip = request.client.host if request.client else "local"
    request.app.state.throttle.check(f"ip:{ip}", 240)
    request.app.state.throttle.check(f"login:{ip}:{username.lower()}", 12)


def connection(request: Request):
    with Session(request.app.state.db, expire_on_commit=False) as db:
        if (request.app.state.legacy and request.method not in ("GET", "HEAD")
                and db.scalar(cutover.WRITE_CHECK) != "live"):
            raise HTTPException(503, "平台正在切换数据库，请稍后刷新再试。")
        yield db


DB = Annotated[Session, Depends(connection)]


def digest(request: Request) -> str:
    return hashlib.sha256(request.cookies.get(COOKIE, "").encode()).hexdigest()


def current(request: Request, db: DB) -> Account:
    if not request.cookies.get(COOKIE):
        # A visit to the public login page shouldn't wake sleeping database compute.
        raise HTTPException(401, "登录已过期，请重新登录。")
    user = db.scalar(select(Account).join(Login).where(
        Login.digest == digest(request), Login.expires > int(time.time())))
    if not user:
        raise HTTPException(401, "登录已过期，请重新登录。")
    return user


Current = Annotated[Account, Depends(current)]


def teacher(user: Current) -> Account:
    if user.role not in ("teacher", "admin") or user.status != "approved":
        raise HTTPException(403, "需要已获批准的教师或管理员账号。")
    return user


def student(user: Current) -> Account:
    if user.role != "student":
        raise HTTPException(403, "请使用学生账号参加实验。")
    return user


def owner(user: Current) -> Account:
    if not user.owner:
        raise HTTPException(403, "仅主管理员可以审批教师及变更管理员权限。")
    return user


Teacher = Annotated[Account, Depends(teacher)]
Student = Annotated[Account, Depends(student)]
Owner = Annotated[Account, Depends(owner)]


def record(db: Session, user: Account, action: str, **details) -> None:
    db.add(Event(actor_id=user.id, action=action, detail=details))


def commit(db: Session, conflict: str) -> None:
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, conflict) from exc


def issue(request: Request, response: Response, db: Session, user: Account) -> None:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    db.execute(delete(Login).where((Login.expires <= now) | (Login.digest == digest(request))))
    db.add(Login(digest=hashlib.sha256(token.encode()).hexdigest(), account_id=user.id,
                 expires=now + SESSION_SECONDS))
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
                        secure=request.app.state.secure or request.url.scheme == "https", path="/")


@router.get("/me")
def me(request: Request, db: DB, user: Current):
    memberships, simulation = [], None
    if user.role == "student":
        rows = db.execute(select(Classroom.id, Classroom.name, Account.name, Member.status)
                          .join(Member, Member.class_id == Classroom.id)
                          .join(Account, Account.id == Classroom.teacher_id)
                          .where(Member.student_id == user.id).order_by(Classroom.id))
        memberships = [dict(classId=cid, name=name, teacherName=teacher_name, status=status)
                       for cid, name, teacher_name, status in rows]
        simulation = db.scalar(select(Experiment.snapshot).where(Experiment.student_id == user.id))
    return dict(user=user.public(), memberships=memberships, catalog=engine.catalog(), simulation=simulation,
                research=request.app.state.research and user.owner)


@router.post("/register")
def register(data: Registration, request: Request, response: Response, db: DB):
    throttle(request, data.username)
    number = (data.studentNo or "").strip().upper()
    if data.role == "student" and not number:
        raise HTTPException(422, "请填写学号。")
    if data.role == "teacher" and number:
        raise HTTPException(422, "教师申请无需填写学号。")
    if not data.name.isprintable() or (number and (not number.isprintable() or " " in number)):
        raise HTTPException(422, "请检查姓名和学号，学号不能含空格。")
    if len(data.password.strip()) < 8:
        raise HTTPException(422, "去除首尾空格后，密码至少需要 8 位。")
    user = Account(username=data.username.lower(), password_hash=hash_password(data.password),
                   name=data.name, student_no=number or None, role=data.role,
                   status="approved" if data.role == "student" else "pending")
    db.add(user)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "登录账号或学号已被使用。") from exc
    record(db, user, "register", role=user.role)
    issue(request, response, db, user)
    db.commit()
    return me(request, db, user)


@router.post("/login")
def login(data: Credentials, request: Request, response: Response, db: DB):
    throttle(request, data.username)
    user = db.scalar(select(Account).where(Account.username == data.username.lower()))
    encoded = user.password_hash if user else request.app.state.dummy_hash
    if not verify_password(encoded, data.password) or not user:
        raise HTTPException(401, "登录账号或密码不正确。")
    issue(request, response, db, user)
    db.commit()
    return me(request, db, user)


@router.post("/logout")
def logout(request: Request, response: Response, db: DB):
    db.execute(delete(Login).where(Login.digest == digest(request)))
    db.commit()
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict", secure=request.app.state.secure)
    return {"ok": True}


@router.post("/password")
def change_password(data: PasswordChange, request: Request, response: Response, db: DB, user: Current):
    throttle(request, user.username)
    if not verify_password(user.password_hash, data.oldPassword):
        raise HTTPException(400, "当前密码不正确。")
    if len(data.newPassword.strip()) < 8 or data.newPassword == data.oldPassword:
        raise HTTPException(422, "请使用至少 8 位且与原密码不同的新密码。")
    changed = db.execute(update(Account).where(Account.id == user.id, Account.password_hash == user.password_hash)
                         .values(password_hash=hash_password(data.newPassword)))
    if not changed.rowcount:
        raise HTTPException(409, "密码已被修改，请重新登录。")
    db.execute(delete(Login).where(Login.account_id == user.id))
    record(db, user, "password_changed")
    issue(request, response, db, user)
    db.commit()
    return me(request, db, user)


@router.get("/accounts")
def accounts(db: DB, user: Teacher):
    if not user.admin:
        raise HTTPException(403, "需要管理员权限。")
    return [account.public() for account in db.scalars(select(Account).order_by(Account.id.desc()))]


@router.post("/backup")
def backup(data: BackupRequest, request: Request, db: DB, user: Owner):
    throttle(request, user.username)
    if not verify_password(user.password_hash, data.password):
        raise HTTPException(403, "当前密码不正确。")
    request.app.state.throttle.check(f"backup:{user.id}", 3)
    db.rollback()  # Release the authentication connection before opening a consistent snapshot.

    def download():
        with request.app.state.db.connect() as conn:
            if conn.dialect.name == "postgresql":
                conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            else:
                conn.exec_driver_sql("BEGIN")
            yield from archive.export_data(conn)

    return StreamingResponse(download(), media_type="application/octet-stream", headers={
        "Content-Disposition": 'attachment; filename="advisor-lab.jsonl"',
        "Cache-Control": "private, no-store",
    })


def get_teacher(db: Session, account_id: int) -> Account:
    target = db.get(Account, account_id)
    if not target or target.role != "teacher":
        raise HTTPException(400, "请选择教师账号。")
    return target


@router.post("/accounts/{account_id}/review")
def review(account_id: int, data: Review, db: DB, user: Owner):
    target = get_teacher(db, account_id)
    status = "approved" if data.action == "approve" else "rejected"
    if target.status == "approved" or target.status == status:
        raise HTTPException(409, "该申请已处理。")
    result = db.execute(update(Account).where(Account.id == account_id, Account.status == target.status)
                        .values(status=status))
    if not result.rowcount:
        raise HTTPException(409, "申请状态已更新，请刷新。")
    record(db, user, "review", accountId=account_id, status=status)
    db.commit()
    return target.public()


@router.post("/accounts/{account_id}/admin")
def grant(account_id: int, data: Grant, db: DB, user: Owner):
    target = get_teacher(db, account_id)
    if target.status != "approved":
        raise HTTPException(409, "请先审批教师申请。")
    target.delegated = data.enabled
    record(db, user, "delegation", accountId=account_id, enabled=data.enabled)
    db.commit()
    return target.public()
