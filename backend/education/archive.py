"""Portable teaching backup. Never export login sessions or accept uploads over HTTP."""

from __future__ import annotations

import hashlib
import json
from itertools import batched
from pathlib import Path
from typing import Iterable, Iterator

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from .database import Account, Base, Classroom, Event, Experiment, Member, connect

TABLES = [model.__table__ for model in (Account, Classroom, Member, Experiment, Event)]
MAGIC = b'{"format":"advisor-lab-v1"}\n'


def records(conn: Connection) -> Iterator[bytes]:
    """Stable order lets a restore verify the actual stored data, including nested reports."""
    for table in TABLES:
        stmt = select(table).order_by(*table.primary_key.columns).execution_options(yield_per=64)
        for row in conn.execute(stmt).mappings():
            line = json.dumps([table.name, dict(row)], ensure_ascii=False,
                              sort_keys=True, separators=(",", ":"), allow_nan=False)
            yield (line + "\n").encode()


def export_data(conn: Connection) -> Iterator[bytes]:
    yield MAGIC
    digest = hashlib.sha256()
    for line in records(conn):
        digest.update(line)
        yield line
    yield (json.dumps({"sha256": digest.hexdigest()}) + "\n").encode()


def restore_data(conn: Connection, lines: Iterable[bytes]) -> dict[str, int]:
    """Caller owns one transaction. Never merge into an existing installation."""
    Base.metadata.create_all(conn)
    if any(conn.execute(select(table).limit(1)).first() for table in Base.metadata.sorted_tables):
        raise RuntimeError("目标库已有教学数据，已停止，未覆盖任何记录。")
    stream = iter(lines)
    if next(stream, None) != MAGIC:
        raise ValueError("不支持的备份格式。")
    counts = {table.name: 0 for table in TABLES}
    inserted = hashlib.sha256()
    entries = {table.name: table for table in TABLES}
    footer = None
    for batch in batched(stream, 64):
        grouped = {}
        for line in batch:
            if footer is not None:
                raise ValueError("备份尾部有额外数据。")
            item = json.loads(line)
            if isinstance(item, dict):
                footer = item
                continue
            name, row = item
            if name not in entries or set(row) != set(entries[name].columns.keys()):
                raise ValueError("备份中的表或字段无效。")
            inserted.update(line)
            grouped.setdefault(name, []).append(row)
            counts[name] += 1
        for table in TABLES:
            if table.name in grouped:
                conn.execute(table.insert(), grouped[table.name])
    if (footer != {"sha256": inserted.hexdigest()} or
            conn.scalar(select(func.count()).select_from(Account).where(Account.role == "admin")) != 1):
        raise ValueError("备份不完整或缺少主管理员。")
    actual = hashlib.sha256()
    for line in records(conn):
        actual.update(line)
    if actual.digest() != inserted.digest():
        raise RuntimeError("逐行回读校验失败。")
    if conn.dialect.name == "postgresql":
        for model in (Account, Classroom, Event):
            highest = conn.scalar(select(func.max(model.id)))
            if highest is not None:
                conn.execute(text("SELECT setval(pg_get_serial_sequence(:relation, 'id'), :n)"),
                             {"relation": model.__tablename__, "n": highest})
    return counts


def main():
    import argparse
    import os
    from getpass import getpass

    parser = argparse.ArgumentParser(description="将平台备份恢复到全新的教学库，拒绝覆盖非空库。")
    parser.add_argument("backup", type=Path)
    args = parser.parse_args()
    url = os.environ.get("LAB_RESTORE_URL") or getpass("空目标库连接地址（输入时不显示） ")
    if not url.strip():
        parser.error("缺少恢复目标。")
    db = connect(url, hosted=False)
    try:
        with args.backup.open("rb") as data, db.begin() as conn:
            counts = restore_data(conn, data)
        print("恢复及校验通过", counts)
    finally:
        db.dispose()


if __name__ == "__main__":
    main()
