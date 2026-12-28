"""End-to-end teaching API tests. Always use an isolated, disposable database."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import event, inspect, select
from sqlalchemy.orm import Session

from backend.education.app import create_app
from backend.education.archive import export_data, restore_data
from backend.education.database import Account, Event, Login, connect

P = "/api/education/"
HEADERS = {"X-Lab-Request": "1"}
PASSWORD = "this-is-a-temporary-test-secret"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("LAB_RESEARCH", raising=False)
    monkeypatch.delenv("LAB_SECURE_COOKIES", raising=False)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///" + (tmp_path / "test.db").as_posix())
    monkeypatch.setenv("LAB_OWNER_PASSWORD", PASSWORD)
    monkeypatch.setenv("LAB_OWNER_USERNAME", "owner")
    with TestClient(create_app(), headers=HEADERS) as session:
        yield session


def post(c, path, expected=200, **data):
    response = c.post(P + path, json=data)
    assert response.status_code == expected, (path, response.text)
    return response.json()


def login(c, name="owner", password=PASSWORD, expected=200):
    return post(c, "login", expected, username=name, password=password)


def register(c, name, number=None, display="测试用户"):
    return post(c, "register", username=name, password=PASSWORD, name=display,
                role="student" if number else "teacher", studentNo=number)["user"]["id"]


def teacher(c, name="instructor"):
    uid = register(c, name)
    login(c)
    assert post(c, f"accounts/{uid}/review", action="approve")["status"] == "approved"
    login(c, name)
    return uid


def get(c, path, expected=200):
    response = c.get(P + path)
    assert response.status_code == expected, path
    return response.json()


def test_owner_is_unique_and_only_owner_can_delegate(client):
    c = client
    get(c, "me", 401)
    get(c, "grades.xlsx", 401)
    raw = c.post(P + "login", headers={"X-Lab-Request": ""}, json={})
    assert raw.status_code == 403
    invalid = post(c, "register", 422, username="evil", password=PASSWORD, name="A", role="admin")
    assert PASSWORD not in str(invalid)
    post(c, "register", 422, username="evil", password=PASSWORD, name="A", role="teacher", isAdmin=True)
    post(c, "register", 409, username="OWNER", password=PASSWORD, name="A", role="teacher")
    pupil = register(c, "pupil", "000013")
    get(c, "dashboard", 403)
    get(c, "accounts", 403)
    get(c, "grades.xlsx", 403)
    post(c, "register", 409, username="other", password=PASSWORD, name="B", role="student", studentNo="000013")
    target = register(c, "tutor")
    assert get(c, "me")["user"]["status"] == "pending"
    get(c, "dashboard", 403)
    post(c, "classes", 403, name="D")
    main = login(c)["user"]
    assert main["isAdmin"] and main["isOwner"]
    post(c, f"accounts/{pupil}/admin", 400, enabled=True)
    post(c, f"accounts/{main['id']}/admin", 400, enabled=False)
    post(c, f"accounts/{target}/admin", 409, enabled=True)
    assert post(c, f"accounts/{target}/review", action="reject")["status"] == "rejected"
    login(c, "tutor")
    get(c, "dashboard", 403)
    login(c)
    post(c, f"accounts/{target}/review", action="approve")
    post(c, f"accounts/{target}/review", 409, action="reject")
    login(c, "tutor")
    get(c, "dashboard")
    get(c, "accounts", 403)
    owner_client = TestClient(c.app, headers=HEADERS)
    login(owner_client)
    delegated = post(owner_client, f"accounts/{target}/admin", enabled=True)
    assert delegated["isAdmin"] and not delegated["isOwner"] and delegated["role"] == "teacher"
    accounts = get(c, "accounts")
    assert len(accounts) == 3 and "password" not in str(accounts)
    post(c, f"accounts/{target}/admin", 403, enabled=False)
    post(c, f"accounts/{target}/review", 403, action="approve")
    post(owner_client, f"accounts/{target}/admin", enabled=False)
    get(c, "accounts", 403)
    get(c, "dashboard")


def test_cookie_rotation_logout_and_owner_restart(client, monkeypatch):
    c = client
    response = c.post(P + "login", json={"username": "owner", "password": PASSWORD})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert response.headers["cache-control"] == "private, no-store"
    other = TestClient(c.app, headers=HEADERS)
    login(other)
    with Session(c.app.state.db) as db:
        assert db.scalar(select(Account.password_hash)).startswith("$argon2id$")
        assert db.scalar(select(Login.digest)) != c.cookies.get("advisor_lab")
    post(c, "password", 400, oldPassword="wrong", newPassword="brand-new-secret")
    post(c, "password", oldPassword=PASSWORD, newPassword="brand-new-secret")
    get(other, "me", 401)
    get(c, "me")
    post(c, "logout")
    get(c, "me", 401)
    monkeypatch.setenv("LAB_OWNER_PASSWORD", "bootstrap-override")
    with TestClient(create_app(), headers=HEADERS) as fresh:
        login(fresh, password="bootstrap-override", expected=401)
        login(fresh, password="brand-new-secret")
        assert len(get(fresh, "accounts")) == 1


def test_class_scope_approvals_and_exports(client):
    c = client
    teacher(c)
    a = post(c, "classes", name="金融 01")
    b = post(c, "classes", name="金融 02")
    post(c, "classes", 409, name="金融 02")
    assert post(c, f"classes/{a['id']}/rename", name="新班名")["name"] == "新班名"
    second = teacher(c, "another")
    post(c, f"classes/{a['id']}/rename", 403, name="无权修改")
    target = register(c, "alice", "0001", "=2+2")
    for group in (a, b):
        post(c, "join", code=group["code"].lower())
    post(c, "join", 409, code=b["code"])
    path = f"classes/{a['id']}/members/{target}"
    login(c, "another")
    post(c, path, 403, action="approve")
    view = get(c, "dashboard")
    assert get(c, "dashboard?after=" + view["cursor"]) == {"unchanged": True}
    assert len(view["students"]) == 1
    assert all(not x["canManage"] and not x["code"] and not x["members"] for x in view["classes"])
    login(c, "instructor")
    post(c, path, action="reject")
    assert "classes" in get(c, "dashboard?after=" + view["cursor"])
    login(c, "alice")
    assert get(c, "me")["memberships"][0]["status"] == "rejected"
    post(c, "join", code=a["code"])
    login(c)
    post(c, f"accounts/{second}/admin", enabled=True)
    login(c, "another")
    post(c, path, action="approve")
    post(c, f"classes/{b['id']}/members/{target}", action="approve")
    register(c, "bob", "0002")
    login(c, "instructor")
    book = load_workbook(BytesIO(c.get(P + f"grades.xlsx?classId={b['id']}").content))
    assert book.active.max_row == 2
    assert book.active["B2"].value == "0001" and book.active["C2"].value is None
    assert book.active["A2"].value == "=2+2" and book.active["A2"].data_type == "s"
    post(c, path, action="remove")
    assert len(get(c, "dashboard")["students"]) == 2
    login(c, "alice")
    assert [g["classId"] for g in get(c, "me")["memberships"]] == [b["id"]]


def test_frozen_grades_isolation_and_official_workbook(client):
    c = client
    teacher(c)
    post(c, "start", 403, roleId="balanced")
    register(c, "alice", "0001")
    run = post(c, "start", roleId="balanced")
    post(c, "start", 409, roleId="growth")
    order = dict(assetId="equity", side="buy", quantity=2500, revision=0)
    for bad in (True, 0.25, "2", -1):
        post(c, "trade", 422, **{**order, "quantity": bad})
    post(c, "trade", 422, **order, score=100)
    post(c, "advance", 422, revision=0)
    original = post(c, "trade", **order)
    assert original["score"] > run["score"]
    assert original["trades"][0]["scoreAfter"] == original["score"]
    assert original["trades"][0]["scoreDelta"] == original["score"] - run["score"]
    post(c, "trade", 409, **order)
    first = post(c, "advance", revision=1)
    assert first["reports"][0]["trades"][0]["createdAt"] == original["trades"][0]["createdAt"]
    run = post(c, "trade", assetId="equity", side="sell", quantity=200, revision=2)
    for _ in range(3):
        run = post(c, "advance", revision=run["revision"])
    assert run["completed"] and len(run["reports"]) == 4 and run["reports"][0] == first["reports"][0]
    post(c, "advance", 422, revision=run["revision"])
    register(c, "bob", "0002")
    assert get(c, "me")["simulation"] is None
    post(c, "trade", 409, **order)
    with TestClient(create_app(), headers=HEADERS) as restart:
        assert login(restart, "alice")["simulation"] == run
        login(restart, "instructor")
        assert get(restart, "dashboard")["students"][0]["simulation"] == run
        content = restart.get(P + "grades.xlsx")
        assert content.headers["content-type"].endswith("spreadsheetml.sheet")
        book = load_workbook(BytesIO(content.content))
        assert book.sheetnames == ["实验成绩", "阶段报告", "成交记录"]
        assert [cell.value for cell in book.active[1][:4]] == ["学生姓名", "学号", "分数", "评语"]
        assert book.active["C2"].value == run["score"] and book.active["D2"].value == run["comment"]
        assert book.worksheets[1].max_row == 5 and book.worksheets[2].max_row == 3
        assert book.worksheets[2]["L2"].value == original["score"]
        assert book.worksheets[2]["M3"].value == run["trades"][-1]["scoreDelta"]
    with Session(c.app.state.db) as db:
        scores = db.scalars(select(Event.detail).where(Event.action == "advance").order_by(Event.id)).all()
        assert len(scores) == 4 and scores[-1]["score"] == run["score"]


def test_parallel_duplicate_orders_are_atomic(client):
    c = client
    register(c, "alice", "0001")
    post(c, "start", roleId="growth")
    order = dict(assetId="equity", side="buy", quantity=1000, revision=0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: c.post(P + "trade", json=order).status_code, range(2)))
    assert sorted(results) == [200, 409]
    assert len(get(c, "me")["simulation"]["trades"]) == 1


def test_no_ephemeral_database_on_render():
    for url in (None, "sqlite:///discarded.db"):
        with pytest.raises(RuntimeError):
            connect(url, hosted=True)


def test_local_bootstrap_is_private_and_stable(monkeypatch, tmp_path):
    from backend.education import database
    for key in ("RENDER", "LAB_OWNER_PASSWORD", "LAB_OWNER_USERNAME", "LAB_RESEARCH",
                "DATABASE_URL", "LAB_SECURE_COOKIES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(database, "LOCAL_DIR", tmp_path)
    with TestClient(create_app(), headers=HEADERS) as fresh:
        path = tmp_path / "首次登录.txt"
        password = path.read_text(encoding="utf-8").splitlines()[1].split()[-1]
        assert len(password) >= 20 and login(fresh, password=password)["user"]["isOwner"]
        assert fresh.get("/backend/data_store/education/首次登录.txt").status_code == 404
        assert fresh.get("/api/health").status_code == 404
        assert password not in str(get(fresh, "accounts"))
        post(fresh, "logout")
    with TestClient(create_app(), headers=HEADERS) as restart:
        assert login(restart, password=password)["user"]["isOwner"]


def test_tls_cookie_and_cross_site_rejection(client):
    app = client.app
    app.state.secure = True
    c = TestClient(app, base_url="https://testserver", headers=HEADERS)
    response = c.post(P + "login", json={"username": "owner", "password": PASSWORD})
    assert response.status_code == 200
    assert "secure" in response.headers["set-cookie"].lower()
    blocked = c.post(P + "classes", json={"name": "XX"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert blocked.status_code == 403
    assert not get(c, "dashboard")["classes"]


def seed_class(c):
    teacher_id = teacher(c)
    group = post(c, "classes", name="资产配置实验班")
    pupil = register(c, "alice", "0007")
    post(c, "join", code=group["code"])
    post(c, "start", roleId="balanced")
    result = post(c, "trade", assetId="equity", quantity=2500, side="buy", revision=0)
    for _ in range(4):
        result = post(c, "advance", revision=result["revision"])
    login(c)
    post(c, f"classes/{group['id']}/members/{pupil}", action="approve")
    post(c, f"accounts/{teacher_id}/admin", enabled=True)
    return result


def test_backup_requires_owner_password_and_recovers_full_records(client, tmp_path, monkeypatch):
    result = seed_class(client)
    login(client, "instructor")
    post(client, "backup", 403, password=PASSWORD)
    login(client)
    post(client, "backup", 403, password="incorrect")
    response = client.post(P + "backup", json={"password": PASSWORD})
    assert response.status_code == 200 and "no-store" in response.headers["cache-control"]
    assert PASSWORD.encode() not in response.content and b"lab_sessions" not in response.content
    url = "sqlite:///" + (tmp_path / "recovered.db").as_posix()
    engine = connect(url, False)
    for broken in (response.content[:-30], response.content.replace(b"alice", b"other")):
        with pytest.raises(ValueError), engine.begin() as conn:
            restore_data(conn, BytesIO(broken))
    with engine.begin() as conn:
        counts = restore_data(conn, BytesIO(response.content))
        assert counts["lab_accounts"] == 3 and counts["lab_members"] == 1
        assert b"".join(export_data(conn)) == response.content
    with pytest.raises(RuntimeError, match="已有教学数据"), engine.begin() as conn:
        restore_data(conn, BytesIO(response.content))
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", url)
    with TestClient(create_app(), headers=HEADERS) as recovered:
        recovered.cookies.update(client.cookies)
        get(recovered, "me", 401)
        assert login(recovered, "alice")["simulation"] == result
        assert login(recovered, "instructor")["user"]["isAdmin"]
        assert get(recovered, "dashboard")["classes"][0]["members"][0]["status"] == "approved"


def test_health_does_not_wake_postgres(client):
    statements = []
    event.listen(client.app.state.db, "before_cursor_execute", lambda *args: statements.append(args[2]))
    assert get(client, "health")["status"] == "ok"
    get(client, "me", 401)
    assert not statements
    pg = connect("postgresql://test@ep-example.neon.tech/lab?sslmode=require", True)
    assert pg.url.query["sslmode"] == "verify-full"
    assert pg.url.query["sslrootcert"]
    pg.dispose()


@pytest.mark.skipif(not os.getenv("LAB_TEST_SOURCE") or not os.getenv("LAB_TEST_TARGET"),
                    reason="需要两个全新的本机 PostgreSQL 测试库")
def test_postgres_cutover(monkeypatch):
    source, target = os.environ["LAB_TEST_SOURCE"], os.environ["LAB_TEST_TARGET"]
    assert source != target
    for url in (source, target):
        db = connect(url, True)
        assert db.url.host in ("127.0.0.1", "localhost")
        assert not inspect(db).get_table_names()
        db.dispose()
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("LAB_OWNER_USERNAME", "owner")
    monkeypatch.setenv("LAB_OWNER_PASSWORD", PASSWORD)
    monkeypatch.setenv("DATABASE_URL", source)
    monkeypatch.delenv("LAB_DATABASE_URL", raising=False)
    opts = {"base_url": "https://testserver", "headers": HEADERS}
    with TestClient(create_app(), **opts) as old:
        result = seed_class(old)
        before = old.post(P + "backup", json={"password": PASSWORD})
        assert before.status_code == 200
        monkeypatch.setenv("LAB_DATABASE_URL", target)
        with TestClient(create_app(), **opts) as new:
            post(old, "classes", 503, name="禁止迟到写入")
            login(new)
            assert new.post(P + "backup", json={"password": PASSWORD}).content == before.content
            assert post(new, "classes", name="新班")["id"] > 1
            assert register(new, "bob", "0008") > 3
    monkeypatch.setenv("DATABASE_URL", "postgresql://127.0.0.1:1/unavailable")
    with TestClient(create_app(), **opts) as restarted:
        assert login(restarted, "alice")["simulation"] == result
        assert login(restarted, "instructor")["user"]["isAdmin"]
        assert len(get(restarted, "dashboard")["classes"]) == 2
    monkeypatch.delenv("LAB_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL", source)
    with pytest.raises(RuntimeError, match="已封存"), TestClient(create_app(), **opts):
        pass
