"""One-time transfer from a running Render Postgres installation to an empty external DB."""

import logging

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from .archive import export_data, restore_data
from .database import connect

log = logging.getLogger("uvicorn.error")
WRITE_CHECK = text("SELECT state FROM lab_cutover WHERE id = 1 FOR SHARE")


def _state(conn: Connection) -> str:
    conn.execute(text("CREATE TABLE IF NOT EXISTS lab_cutover "
                      "(id integer PRIMARY KEY CHECK (id = 1), state varchar(12) NOT NULL)"))
    conn.execute(text("INSERT INTO lab_cutover VALUES (1, 'live') ON CONFLICT DO NOTHING"))
    return conn.scalar(text("SELECT state FROM lab_cutover WHERE id = 1 FOR UPDATE"))


def prepare_legacy(db: Engine):
    """Install the write fence in a separate deploy before changing the connection."""
    with db.begin() as conn:
        if _state(conn) != "live":
            raise RuntimeError("原数据库已封存，请恢复 LAB_DATABASE_URL，禁止写回旧库。")


def migrate(target: Engine, source_url: str):
    # The destination marker commits with the data. Restarts no longer need the old server.
    with target.begin() as dst:
        if _state(dst) == "imported":
            return
        if dst.scalar(text("SELECT to_regclass('lab_accounts') IS NOT NULL")):
            raise RuntimeError("迁移需要全新的目标库。不会覆盖已有账号。")
        source = connect(source_url, hosted=True)
        try:
            with source.begin() as src:
                # Only proceed if the previous release installed its write fence.
                # FOR UPDATE waits for in-flight transactions holding FOR SHARE.
                state = src.scalar(text("SELECT state FROM lab_cutover WHERE id = 1 FOR UPDATE"))
                if state != "live":
                    raise RuntimeError("源库未就绪或已封存，请核实连接。")
                counts = restore_data(dst, export_data(src))
                src.execute(text("UPDATE lab_cutover SET state = 'retired' WHERE id = 1"))
                dst.execute(text("UPDATE lab_cutover SET state = 'imported' WHERE id = 1"))
        finally:
            source.dispose()
    log.info("Teaching data migration verified: %s", counts)
