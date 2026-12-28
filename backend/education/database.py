"""Teaching data store. Local SQLite or persistent PostgreSQL."""

from __future__ import annotations

import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from sqlalchemy import (
    JSON, CheckConstraint, ForeignKey, Index, String, UniqueConstraint,
    create_engine, event, select, text,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

LOCAL_DIR = Path(__file__).resolve().parents[1] / "data_store" / "education"
USERNAME = r"[A-Za-z0-9._-]{3,40}"
_hasher = PasswordHasher(time_cost=3, memory_cost=24576, parallelism=1)
# Bound peak memory even when a classroom signs in at once.
_password_slots = threading.BoundedSemaphore(3)


def hash_password(value: str) -> str:
    with _password_slots:
        return _hasher.hash(value)


def verify_password(encoded: str, value: str) -> bool:
    try:
        with _password_slots:
            return _hasher.verify(encoded, value)
    except (VerificationError, ValueError):
        return False


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Base(DeclarativeBase):
    pass


class Account(Base):
    __tablename__ = "lab_accounts"
    __table_args__ = (
        CheckConstraint("role IN ('student','teacher','admin')"),
        CheckConstraint("status IN ('pending','approved','rejected')"),
        CheckConstraint("NOT delegated OR (role = 'teacher' AND status = 'approved')"),
        CheckConstraint("(role = 'student') = (student_no IS NOT NULL)"),
        Index("lab_one_owner", "role", unique=True,
              sqlite_where=text("role = 'admin'"), postgresql_where=text("role = 'admin'")),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(40), unique=True)
    password_hash: Mapped[str] = mapped_column(String(256))
    name: Mapped[str] = mapped_column(String(48))
    student_no: Mapped[str | None] = mapped_column(String(40), unique=True)
    role: Mapped[str] = mapped_column(String(12))
    status: Mapped[str] = mapped_column(String(12))
    delegated: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[str] = mapped_column(String(32), default=now)

    @property
    def owner(self) -> bool:
        return self.role == "admin"

    @property
    def admin(self) -> bool:
        return self.owner or (self.delegated and self.status == "approved")

    def public(self) -> dict:
        return dict(id=self.id, username=self.username, name=self.name, studentNo=self.student_no,
                    role=self.role, isOwner=self.owner, isAdmin=self.admin, status=self.status,
                    createdAt=self.created_at)


class Login(Base):
    __tablename__ = "lab_sessions"
    digest: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey(Account.id), index=True)
    expires: Mapped[int] = mapped_column(index=True)


class Classroom(Base):
    __tablename__ = "lab_classes"
    __table_args__ = (UniqueConstraint("teacher_id", "name"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    teacher_id: Mapped[int] = mapped_column(ForeignKey(Account.id), index=True)
    name: Mapped[str] = mapped_column(String(48))
    code: Mapped[str] = mapped_column(String(10), unique=True)


class Member(Base):
    __tablename__ = "lab_members"
    class_id: Mapped[int] = mapped_column(ForeignKey(Classroom.id), primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey(Account.id), primary_key=True, index=True)
    status: Mapped[str] = mapped_column(String(12))


class Experiment(Base):
    __tablename__ = "lab_experiments"
    student_id: Mapped[int] = mapped_column(ForeignKey(Account.id), primary_key=True)
    revision: Mapped[int]
    snapshot: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[str] = mapped_column(String(32), default=now)


class Event(Base):
    """Record decisions and score changes without storing credentials or tokens."""
    __tablename__ = "lab_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    actor_id: Mapped[int] = mapped_column(ForeignKey(Account.id), index=True)
    action: Mapped[str] = mapped_column(String(48))
    detail: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[str] = mapped_column(String(32), default=now)


def connect(url: str | None, hosted: bool) -> Engine:
    if not url:
        if hosted:
            raise RuntimeError("Render 需要配置持久 PostgreSQL，禁止在临时磁盘保存成绩。")
        LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        url = "sqlite:///" + (LOCAL_DIR / "lab.db").as_posix()
    try:
        parsed = make_url(url.strip())
    except (ArgumentError, ValueError):
        raise RuntimeError("数据库连接地址格式无效。") from None
    if parsed.get_backend_name() in ("postgres", "postgresql"):
        if (parsed.host or "").lower().endswith(".neon.tech"):
            import certifi
            parsed = parsed.update_query_dict({"sslmode": "verify-full", "sslrootcert": certifi.where()})
        return create_engine(parsed.set(drivername="postgresql+psycopg"),
                             pool_pre_ping=True, pool_size=4, max_overflow=4,
                             pool_recycle=240, pool_use_lifo=True, hide_parameters=True,
                             connect_args={"connect_timeout": 15, "prepare_threshold": None})
    if hosted or parsed.get_backend_name() != "sqlite":
        raise RuntimeError("请配置 PostgreSQL 连接。仅本机可使用 SQLite。")
    db = create_engine(parsed, connect_args={"check_same_thread": False, "timeout": 15})

    @event.listens_for(db, "connect")
    def set_pragmas(conn, _record):
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")

    return db


def initialize(db: Engine, hosted: bool) -> None:
    Base.metadata.create_all(db)
    with Session(db) as session, session.begin():
        if session.scalar(select(Account.id).where(Account.role == "admin")) is not None:
            return  # Changing a bootstrap variable must never overwrite an owner's new password.
        username = os.getenv("LAB_OWNER_USERNAME", "owner").strip().lower()
        password = os.getenv("LAB_OWNER_PASSWORD")
        if not re.fullmatch(USERNAME, username):
            raise RuntimeError("LAB_OWNER_USERNAME 应为 3 到 40 位字母、数字、点、下划线或短横线。")
        if not password:
            if hosted or db.dialect.name != "sqlite":
                raise RuntimeError("首次部署必须设置私密的 LAB_OWNER_PASSWORD。")
            LOCAL_DIR.mkdir(parents=True, exist_ok=True)
            password = secrets.token_urlsafe(18)
            # Exclusive creation avoids overwriting a previous installation's credentials.
            path = LOCAL_DIR / "首次登录.txt"
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(f"主管理员账号 {username}\n初始密码 {password}\n"
                           "请登录后在个人账户修改密码，再删除本文件。请勿分享或提交此文件。\n")
        if not 12 <= len(password) <= 128 or not password.strip():
            raise RuntimeError("主管理员初始密码需要 12 到 128 位。")
        session.add(Account(username=username, password_hash=hash_password(password),
                            name="平台管理员", role="admin", status="approved"))
