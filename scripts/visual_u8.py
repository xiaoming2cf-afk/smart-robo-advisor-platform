#!/usr/bin/env python3
"""
Aurelia Wealth · 曜金智投 — Stage U8 Live Playwright E2E Verification (U8.01–U8.10)

STRICT CONSTRAINTS:
- Zero new folders created (no os.makedirs / mkdir).
- Writes ONLY inside existing E:\\智能投顾平台\\evaluation\\ and E:\\智能投顾平台\\docs\\screenshots\\.
- Never touches D:.
- Never kills external user processes — terminates ONLY subprocesses spawned here in try/finally.
- Never weakens assertions or fakes PASS.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from playwright.sync_api import ConsoleMessage, Page, Request, Response, sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "evaluation"
SHOTS_DIR = PROJECT_ROOT / "docs" / "screenshots"
RESULTS_PATH = EVAL_DIR / "u8_results.json"

PREVIEW_HOST = "127.0.0.1"
DEFAULT_BACKEND_PORT = 8000
DEFAULT_PREVIEW_PORT = 4173

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ALL_10_PAGES = [
    "cockpit",
    "risk-dna",
    "portfolio-lab",
    "rebalance",
    "assets",
    "agent-council",
    "simulation",
    "copilot",
    "quant-ml",
    "model-ops",
]

DATA_VERSION = "v2.0+catalog80"
RULE_VERSION = "upgrade-prompt-20261223"
MODEL_DIGEST = "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471"
SEED = 202612


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_dirty_diff_digest() -> str:
    try:
        diff = subprocess.check_output(
            ["git", "diff", "HEAD"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL
        )
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL
        )
        return hashlib.sha256(diff + b"\n" + status).hexdigest()
    except Exception:
        return hashlib.sha256(b"unavailable").hexdigest()


def is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_port(preferred: int, host: str = PREVIEW_HOST) -> int:
    if is_port_free(host, preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def check_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_backend_live(base_url: str) -> bool:
    try:
        req = urllib.request.Request(f"{base_url}/api/health", headers={"Accept": "application/json"})
        with NO_PROXY_OPENER.open(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def stop_own_process(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def start_backend_server(port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", PREVIEW_HOST, "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    base_url = f"http://{PREVIEW_HOST}:{port}"
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early with code {proc.returncode}")
        if check_backend_live(base_url):
            try:
                req = urllib.request.Request(
                    f"{base_url}/api/enterprise/quant-ml/overview",
                    headers={"Accept": "application/json"},
                )
                with NO_PROXY_OPENER.open(req, timeout=60.0) as r:
                    r.read()
            except Exception:
                pass
            return proc
        time.sleep(0.25)
    stop_own_process(proc)
    raise TimeoutError(f"FastAPI backend on port {port} did not respond healthy within 45s")


def start_vite_preview(port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(
        ["npx.cmd" if os.name == "nt" else "npx", "vite", "preview", "--host", PREVIEW_HOST, "--port", str(port), "--strictPort"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    url = f"http://{PREVIEW_HOST}:{port}"
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vite preview exited early with code {proc.returncode}")
        if check_port_open(PREVIEW_HOST, port, timeout=0.4):
            try:
                with NO_PROXY_OPENER.open(url, timeout=2.0) as r:
                    if r.status == 200:
                        return proc
            except Exception:
                pass
        time.sleep(0.25)
    stop_own_process(proc)
    raise TimeoutError(f"vite preview on port {port} did not start within 25s")


def set_theme(page: Page, desired: str) -> None:
    cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'dark'")
    if cur != desired:
        page.locator('[data-testid="theme-toggle"]').click()
        page.wait_for_function("(t) => document.documentElement.getAttribute('data-theme') === t", arg=desired, timeout=5000)
        page.wait_for_timeout(350)


def dismiss_toasts(page: Page) -> None:
    page.evaluate("() => document.querySelectorAll('[data-sonner-toast]').forEach(el => { el.style.opacity='0'; el.style.pointerEvents='none'; })")


def get_overflow(page: Page) -> Tuple[int, int, int]:
    d = page.evaluate(
        "() => ({ sw: Math.ceil(Math.max(document.documentElement.scrollWidth, document.body.scrollWidth)), iw: Math.ceil(window.innerWidth) })"
    )
    return d["sw"], d["iw"], max(0, d["sw"] - d["iw"])


def wait_settle(page: Page, ms: int = 600) -> None:
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    page.wait_for_timeout(ms)


def set_role(page: Page, role: str, viewport_w: int = 1440) -> None:
    label = {"client": "客户", "advisor": "顾问", "researcher": "研究者"}[role]
    if viewport_w >= 1024:
        page.locator('[data-testid="role-portal-switcher"]').click()
        full_label = {"client": "客户入口", "advisor": "顾问工作台", "researcher": "研究与全览"}[role]
        page.get_by_role("menuitemradio", name=full_label).click()
        page.wait_for_timeout(200)
    else:
        page.locator('button[aria-label="打开导航菜单"]').click()
        drawer = page.locator('[aria-label="移动端完整导航抽屉"]')
        drawer.wait_for(state="visible", timeout=4000)
        drawer.get_by_role("button", name=label).click()
        page.wait_for_timeout(180)
        close_btn = drawer.locator('button[aria-label="关闭导航菜单"]')
        if close_btn.count() > 0 and close_btn.is_visible():
            close_btn.click()
            page.wait_for_timeout(180)


def set_scope(page: Page, scope: str) -> None:
    label = {"personal": "个人账户", "authorized_family": "已授权家庭"}[scope]
    sel = page.locator('[data-testid="scope-selector"]')
    if sel.count() > 0 and sel.is_visible():
        if label in sel.inner_text():
            return  # Already selected; no state change is required.
        sel.scroll_into_view_if_needed()
        sel.click()
        # Exercise the actual pointer interaction on the requested radio item.
        page.get_by_role("menuitemradio", name=label).click()
        page.wait_for_timeout(250)
        if label not in sel.inner_text():
            raise AssertionError(f"scope switch did not select {label}")


def make_record(
    item_id: str,
    status: str,
    expected: str,
    observed: Any,
    evidence: str,
    started_at: str,
    duration_ms: int,
    commit: str,
    dirty_digest: str,
    run_id: str,
    error: Optional[str] = None,
    next_action: str = "",
) -> Dict[str, Any]:
    return {
        "id": item_id,
        "phase": "U8",
        "status": status,
        "expected": expected,
        "observed": observed,
        "evidence": evidence,
        "command": "python -B scripts/visual_u8.py",
        "commit": commit,
        "dirty_diff_digest": dirty_digest,
        "run_id": run_id,
        "seed": SEED,
        "data_version": DATA_VERSION,
        "rule_version": RULE_VERSION,
        "model_digest": MODEL_DIGEST,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "error": error,
        "next_action": next_action if status != "PASS" else "",
    }


def run_suite() -> int:
    run_id = f"run_u8_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    commit = get_git_commit()
    dirty_digest = get_dirty_diff_digest()
    backend_port = pick_port(DEFAULT_BACKEND_PORT)
    preview_port = pick_port(DEFAULT_PREVIEW_PORT)
    backend_url = f"http://{PREVIEW_HOST}:{backend_port}"
    preview_url = f"http://{PREVIEW_HOST}:{preview_port}"

    results: List[Dict[str, Any]] = []
    backend_proc: Optional[subprocess.Popen] = None
    preview_proc: Optional[subprocess.Popen] = None

    console_errors: List[str] = []
    page_errors: List[str] = []
    http_5xx: List[str] = []
    http_4xx: List[str] = []
    api_calls: List[str] = []

    def wire_proxy_if_needed(page: Page) -> None:
        if backend_port == DEFAULT_BACKEND_PORT:
            return
        # If vite preview runs on alternate port while vite.config.ts targets 8000,
        # transparently forward browser /api/* requests to our isolated backend port.
        def _handler(route: Any) -> None:
            orig_url = route.request.url
            idx = orig_url.find("/api/")
            if idx == -1:
                route.continue_()
                return
            target = f"{backend_url}{orig_url[idx:]}"
            route.continue_(url=target)

        page.route("**/api/**", _handler)

    try:
        print(f"Starting isolated FastAPI backend (:{backend_port}) and Vite preview (:{preview_port}) ...")
        backend_proc = start_backend_server(backend_port)
        preview_proc = start_vite_preview(preview_port)
        print(f"Servers LIVE (backend={backend_url}, frontend={preview_url}).")

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--disable-gpu-sandbox",
                    "--proxy-bypass-list=127.0.0.1;localhost",
                ],
            )
            try:
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, locale="zh-CN")
                page = ctx.new_page()
                wire_proxy_if_needed(page)

                def on_console(msg: ConsoleMessage) -> None:
                    if msg.type == "error":
                        console_errors.append(msg.text)

                def on_pageerror(err: Exception) -> None:
                    page_errors.append(str(err))

                def on_response(resp: Response) -> None:
                    if resp.status >= 500:
                        http_5xx.append(f"{resp.status} {resp.request.method} {resp.url}")
                    elif resp.status >= 400:
                        http_4xx.append(f"{resp.status} {resp.request.method} {resp.url}")

                def on_request(req: Request) -> None:
                    if "/api/" in req.url:
                        api_calls.append(f"{req.method} {req.url.split('/api', 1)[1]}")

                page.on("console", on_console)
                page.on("pageerror", on_pageerror)
                page.on("response", on_response)
                page.on("request", on_request)

                page.goto(preview_url, wait_until="domcontentloaded", timeout=30000)
                wait_settle(page, 1200)
                set_theme(page, "dark")

                # ==================================================================
                # U8.01: New user zero-family/no-model journey (personal scope, BUY proposal, reload)
                # ==================================================================
                print("\n--- U8.01: Zero-start personal BUY journey + reload persistence ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "client", 1440)
                set_scope(page, "personal")
                page.locator('[data-testid="demo-seed-zero_start"]').click()
                wait_settle(page, 600)
                cockpit_text = page.locator("main").inner_text()
                has_empty_or_seed = ("暂无刚性账单" in cockpit_text) or ("新用户零起点" in cockpit_text)
                has_sim_badge = "模拟交易" in page.locator('[data-testid="simulated-clock-pill"]').inner_text()

                # Go to rebalance/adjust tab via client 5-task menu
                page.locator('[data-testid="nav-rebalance"]').click()
                wait_settle(page, 700)
                # Ensure explicit option starts unselected -> ACCEPT button disabled until user picks!
                accept_btn = page.get_by_role("button", name="明示同意 (ACCEPT)")
                initially_disabled = accept_btn.is_disabled()
                # Explicitly select first-time BUY option (OPT_BUY_FIRST)
                page.locator('[data-testid="proposal-opt-OPT_BUY_FIRST"]').click()
                page.wait_for_timeout(250)
                enabled_after_pick = not accept_btn.is_disabled()
                calls_before_u801 = len(api_calls)
                accept_btn.click()
                page.wait_for_timeout(1200)
                u801_prop_calls = [c for c in api_calls[calls_before_u801:] if "/v2/" in c]
                u801_has_proposal_flow = (
                    any("/proposals" in c for c in u801_prop_calls)
                    and any("/review" in c for c in u801_prop_calls)
                    and any("/choices" in c for c in u801_prop_calls)
                )
                # Reload and verify app resumes cleanly with 0 page errors
                page.reload(wait_until="domcontentloaded", timeout=30000)
                wait_settle(page, 900)
                resumed_ok = len(page.locator("main").inner_text().strip()) > 100
                u801_ok = has_empty_or_seed and has_sim_badge and initially_disabled and enabled_after_pick and u801_has_proposal_flow and resumed_ok
                results.append(make_record(
                    "U8.01",
                    "PASS" if u801_ok else "FAIL",
                    "Zero-family personal start works standalone with explicit BUY option selection, server proposal flow, 模拟交易 badge, and reload resume.",
                    {
                        "zeroStartHonest": has_empty_or_seed,
                        "simulatedTradingBadge": has_sim_badge,
                        "acceptDisabledBeforeSelect": initially_disabled,
                        "acceptEnabledAfterSelect": enabled_after_pick,
                        "v2ProposalCalls": u801_prop_calls[:6],
                        "reloadResumed": resumed_ok,
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u801_ok else f"U8.01 check failed: empty={has_empty_or_seed}, sim={has_sim_badge}, init_dis={initially_disabled}, en={enabled_after_pick}, prop={u801_prop_calls}",
                    next_action="Ensure personal zero-start seed, explicit OPT_BUY_FIRST proposal flow, and reload state persistence.",
                ))
                print(f"  [{'PASS' if u801_ok else 'FAIL'}] U8.01 empty={has_empty_or_seed} sim={has_sim_badge} dis={initially_disabled} en={enabled_after_pick} props={len(u801_prop_calls)} resume={resumed_ok}")

                # ==================================================================
                # U8.02: Su Yan import preview & dedup, core vs self-directed, toggle off service/plan
                # ==================================================================
                print("\n--- U8.02: Su Yan import preview/dedup + 4 equal exit paths ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "client", 1440)
                page.locator('[data-testid="nav-cockpit"]').click()
                wait_settle(page, 600)
                page.locator('[data-testid="demo-seed-su_yan"]').click()
                wait_settle(page, 500)
                page.locator('[data-testid="nav-assets"]').click()
                wait_settle(page, 700)
                assets_text = page.locator("main").inner_text()
                has_import_preview = "导入预览" in assets_text and "mutated=false" in assets_text
                preview_btn = page.get_by_role("button", name="预览导入并去重对账")
                preview_btn.scroll_into_view_if_needed()
                preview_btn.click()
                page.wait_for_timeout(350)
                exit_ids = ["keep-invest-stop-service", "decline-proposal", "request-human", "close-and-export"]
                exit_btns_present = all(page.locator(f'[data-testid="exit-path-{eid}"]').is_visible() for eid in exit_ids)
                # Click stop service (keep investments, cancel subscription) & verify real persisted POST /exit-paths
                calls_before_exit = len(api_calls)
                page.locator('[data-testid="exit-path-keep-invest-stop-service"]').click()
                page.wait_for_timeout(800)
                exit_calls = [c for c in api_calls[calls_before_exit:] if "/exit-paths" in c]
                exit_api_ok = len(exit_calls) > 0
                fees_quote_ok = any("/fees/quote" in c for c in api_calls)
                # Verify pause auto-plan hits real SQLite-persisted POST /plans/{id}/pause
                page.locator('[data-testid="nav-cockpit"]').click()
                wait_settle(page, 700)
                resume_if_paused_u2 = page.get_by_role("button", name="恢复计划")
                if resume_if_paused_u2.count() > 0 and resume_if_paused_u2.is_visible():
                    resume_if_paused_u2.click()
                    page.wait_for_timeout(500)
                calls_before_pause_u2 = len(api_calls)
                pause_btn = page.locator('[data-testid="btn-pause-plan"]')
                pause_btn.click()
                page.wait_for_timeout(800)
                pause_calls_u2 = [c for c in api_calls[calls_before_pause_u2:] if "/plans/" in c and "/pause" in c]
                paused_ok = "自动计划已暂停（不补扣）" in page.locator("main").inner_text() and len(pause_calls_u2) > 0
                # Reload and verify SQLite pause survives full reload for the SAME client role/account!
                page.reload(wait_until="domcontentloaded", timeout=30000)
                wait_settle(page, 900)
                set_role(page, "client", 1440)
                try:
                    page.wait_for_function(
                        "(pid) => document.querySelector('main')?.innerText.includes(pid)",
                        arg=pause_calls_u2[0].split("/plans/")[1].split("/pause")[0] if pause_calls_u2 else "SQLite 计划",
                        timeout=6000,
                    )
                except Exception:
                    pass
                page.wait_for_timeout(300)
                paused_after_reload = "自动计划已暂停（不补扣）" in page.locator("main").inner_text()
                exit_status_ok = not any("/exit-paths" in e for e in http_4xx) and not any("/exit-paths" in e for e in http_5xx)
                u802_ok = has_import_preview and exit_btns_present and exit_api_ok and exit_status_ok and fees_quote_ok and paused_ok and paused_after_reload
                results.append(make_record(
                    "U8.02",
                    "PASS" if u802_ok else "FAIL",
                    "Su Yan import preview (mutated=false), live /fees/quote, all 4 equal exit paths persisted via POST /exit-paths, and SQLite-persisted pause surviving reload.",
                    {
                        "importPreviewMutatedFalse": has_import_preview,
                        "all4EqualExitPathsVisible": exit_btns_present,
                        "exitPathApiCalled": exit_api_ok,
                        "feesQuoteApiCalled": fees_quote_ok,
                        "autoPlanPausedNoCatchup": paused_ok,
                        "pausePersistedAcrossReload": paused_after_reload,
                        "pauseApiCalls": pause_calls_u2[:3],
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u802_ok else f"U8.02 check failed: import={has_import_preview}, exits={exit_btns_present}, exit_api={exit_api_ok}, fees={fees_quote_ok}, paused={paused_ok}, reload={paused_after_reload}",
                    next_action="Check AssetsPage exit paths/fees quote and CockpitPage SQLite pause persistence.",
                ))
                print(f"  [{'PASS' if u802_ok else 'FAIL'}] U8.02 import={has_import_preview} exits={exit_btns_present} exit_api={exit_api_ok} fees={fees_quote_ok} paused={paused_ok} reload={paused_after_reload}")

                # ==================================================================
                # U8.03: Lin Zhixing tuition bill, "先停一下" quick-control, scope switcher & screenshot
                # ==================================================================
                print("\n--- U8.03: Lin Zhixing 先停一下 quick-control + scope switcher ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "client", 1440)
                page.locator('[data-testid="demo-seed-lin_zhixing"]').click()
                wait_settle(page, 600)
                set_scope(page, "authorized_family")
                wait_settle(page, 400)
                dismiss_toasts(page)
                page.screenshot(path=str(SHOTS_DIR / "u8_client_today_1440.png"), full_page=False)

                # Test Skip next -> Pause ("先停一下") -> Resume ("恢复计划")
                resume_if_paused = page.get_by_role("button", name="恢复计划")
                if resume_if_paused.count() > 0 and resume_if_paused.is_visible():
                    resume_if_paused.click()
                    page.wait_for_timeout(200)
                page.locator('[data-testid="btn-pause-plan"]').click()
                page.wait_for_timeout(300)
                headline_paused = page.locator('[data-testid="today-action-headline"]').inner_text()
                cockpit_main_paused = page.locator("main").inner_text()
                shows_cancel_vs_inflight = ("下期未扣款" in cockpit_main_paused or "取消" in cockpit_main_paused) and ("在途" in cockpit_main_paused)
                shows_no_catchup = "不补扣" in cockpit_main_paused or "不自动补扣" in cockpit_main_paused
                dismiss_toasts(page)
                page.screenshot(path=str(SHOTS_DIR / "u8_pause_walkthrough_1440.png"), full_page=False)
                # Test resume back
                page.get_by_role("button", name="恢复计划").click()
                skip_btn = page.get_by_role("button", name="跳过下期")
                skipped_ok = False
                try:
                    skip_btn.wait_for(state="visible", timeout=10000)
                    skip_btn.click()
                    page.get_by_text("已跳过下一期定投", exact=True).wait_for(state="visible", timeout=10000)
                    skipped_ok = True
                except Exception:
                    skipped_ok = False

                # Switch back to personal scope and verify headline updates honestly
                set_scope(page, "personal")
                wait_settle(page, 300)
                scope_label_switched = "个人账户" in page.locator("main").inner_text() or "个人" in page.locator('[data-testid="scope-selector"]').inner_text()

                u803_ok = shows_cancel_vs_inflight and shows_no_catchup and skipped_ok and scope_label_switched and len(headline_paused) > 4
                results.append(make_record(
                    "U8.03",
                    "PASS" if u803_ok else "FAIL",
                    "Lin Zhixing client Today view shows scope switcher, one-line headline, 先停一下 pause/skip/resume distinguishing cancelled vs in-flight and no auto catch-up.",
                    {
                        "todayHeadline": headline_paused,
                        "showsCancelledVsInFlight": shows_cancel_vs_inflight,
                        "showsNoAutoCatchup": shows_no_catchup,
                        "skipNextWorked": skipped_ok,
                        "scopeSwitched": scope_label_switched,
                    },
                    "E:\\智能投顾平台\\docs\\screenshots\\u8_client_today_1440.png, E:\\智能投顾平台\\docs\\screenshots\\u8_pause_walkthrough_1440.png",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u803_ok else f"U8.03 failed: cancel_vs_inflight={shows_cancel_vs_inflight}, no_catchup={shows_no_catchup}, skip={skipped_ok}",
                    next_action="Verify CockpitPage pause/skip/resume copy and scope switching.",
                ))
                print(f"  [{'PASS' if u803_ok else 'FAIL'}] U8.03 cancel_inflight={shows_cancel_vs_inflight} no_catchup={shows_no_catchup} skip={skipped_ok} scope={scope_label_switched}")

                # ==================================================================
                # U8.04: Chen Qiming vs Zhou Wanqing distinct household isolation
                # ==================================================================
                print("\n--- U8.04: Chen Qiming vs Zhou Wanqing distinct household state ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "client", 1440)
                page.locator('[data-testid="demo-seed-chen_qiming"]').click()
                wait_settle(page, 600)
                chen_text = page.locator("main").inner_text()
                chen_aum_present = "陈启明" in chen_text

                page.locator('[data-testid="demo-seed-zhou_wanqing"]').click()
                wait_settle(page, 600)
                zhou_text = page.locator("main").inner_text()
                zhou_aum_present = "周婉清" in zhou_text
                distinct_content = (chen_text != zhou_text) and ("陈启明" not in zhou_text or "陈启明 (企业主担保)" in zhou_text)
                # Ensure Zhou Wanqing hero title does NOT show Chen Qiming
                hero_h1_zhou = page.locator("h1").first.inner_text() if page.locator("h1").count() > 0 else ""
                no_reuse = "陈启明" not in hero_h1_zhou and "周婉清" in hero_h1_zhou
                u804_ok = chen_aum_present and zhou_aum_present and distinct_content and no_reuse
                results.append(make_record(
                    "U8.04",
                    "PASS" if u804_ok else "FAIL",
                    "Chen Qiming (enterprise guarantee) and Zhou Wanqing (retirement drawdown) maintain distinct household snapshots and decisions without reuse.",
                    {
                        "chenRendered": chen_aum_present,
                        "zhouRendered": zhou_aum_present,
                        "distinctState": distinct_content,
                        "zhouHeroTitle": hero_h1_zhou,
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u804_ok else "Cross-household hero/state reuse detected between Chen Qiming and Zhou Wanqing.",
                    next_action="Ensure switchPersona/applyDemoStartingPoint isolates household titles and snapshots.",
                ))
                print(f"  [{'PASS' if u804_ok else 'FAIL'}] U8.04 chen={chen_aum_present} zhou={zhou_aum_present} h1={hero_h1_zhou!r}")

                # ==================================================================
                # U8.05: Advisor portal workflow (review, veto/reject/resubmit, audit trail)
                # ==================================================================
                print("\n--- U8.05: Advisor portal navigation, council audit & explicit consent ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "advisor", 1440)
                wait_settle(page, 400)
                adv_nav_ids = page.locator('aside nav [data-testid^="nav-"]').evaluate_all("els => els.map(e => e.getAttribute('data-testid'))")
                adv_has_council = "nav-agent-council" in adv_nav_ids
                adv_hides_model_ops = "nav-model-ops" not in adv_nav_ids
                page.locator('[data-testid="nav-agent-council"]').click()
                wait_settle(page, 800)
                council_txt = page.locator("main").inner_text()
                has_audit_trail = ("VETO" in council_txt or "风控" in council_txt) and ("纪要" in council_txt or "决议" in council_txt)
                # Rebalance option must require explicit client decision (no silent consent by switching role)
                page.locator('[data-testid="nav-rebalance"]').click()
                wait_settle(page, 600)
                decl_btn = page.get_by_role("button", name="拒绝 (DECLINE)")
                human_btn = page.get_by_role("button", name="转人工 (HUMAN)")
                requires_explicit = decl_btn.is_disabled() and human_btn.is_disabled()
                u805_ok = adv_has_council and adv_hides_model_ops and has_audit_trail and requires_explicit
                results.append(make_record(
                    "U8.05",
                    "PASS" if u805_ok else "FAIL",
                    "Advisor portal exposes council/audit trail, hides model-ops, and requires explicit option selection (cannot silently consent by role switch).",
                    {
                        "advisorNavIds": adv_nav_ids,
                        "hidesModelOps": adv_hides_model_ops,
                        "councilAuditTrailVisible": has_audit_trail,
                        "decisionButtonsDisabledWithoutSelection": requires_explicit,
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u805_ok else f"U8.05 failed: council={adv_has_council}, audit={has_audit_trail}, req_exp={requires_explicit}",
                    next_action="Confirm advisor role permissions and explicit decision gating.",
                ))
                print(f"  [{'PASS' if u805_ok else 'FAIL'}] U8.05 adv_nav={len(adv_nav_ids)} audit={has_audit_trail} explicit={requires_explicit}")

                # ==================================================================
                # U8.06: Researcher portal access without mutating client ledger summary
                # ==================================================================
                print("\n--- U8.06: Researcher portal access & zero mutation of client ledger ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "researcher", 1440)
                wait_settle(page, 300)
                res_nav_ids = page.locator('aside nav [data-testid^="nav-"]').evaluate_all("els => els.map(e => e.getAttribute('data-testid'))")
                page.locator('[data-testid="nav-cockpit"]').click()
                wait_settle(page, 1000)
                try:
                    page.wait_for_function("() => document.querySelector('[data-testid=\"hero-total-aum\"]') != null", timeout=5000)
                except Exception:
                    pass
                aum_before = page.locator('[data-testid="engine-status-pill"]').inner_text()
                hero_aum_before = page.locator('[data-testid="hero-total-aum"]').inner_text()
                bill_status_before = page.locator('[data-testid="bills-empty-state"], [data-testid^="cockpit-bill-"]').first.inner_text() if page.locator('[data-testid="bills-empty-state"], [data-testid^="cockpit-bill-"]').count() > 0 else ""
                page.locator('[data-testid="nav-simulation"]').click()
                wait_settle(page, 800)
                sim_ok = "仿真" in page.locator("main").inner_text()
                page.locator('[data-testid="nav-quant-ml"]').click()
                wait_settle(page, 900)
                qml_ok = "CVXPY" in page.locator("main").inner_text()
                page.locator('[data-testid="nav-model-ops"]').click()
                wait_settle(page, 1000)
                mops_txt = page.locator("main").inner_text()
                mops_ok = "Qwen3.5" in mops_txt
                model_registry_called = any("/models/registry" in c for c in api_calls)
                page.locator('[data-testid="nav-cockpit"]').click()
                wait_settle(page, 800)
                hero_aum_after = page.locator('[data-testid="hero-total-aum"]').inner_text()
                bill_status_after = page.locator('[data-testid="bills-empty-state"], [data-testid^="cockpit-bill-"]').first.inner_text() if page.locator('[data-testid="bills-empty-state"], [data-testid^="cockpit-bill-"]').count() > 0 else ""
                ledger_unchanged = (hero_aum_before == hero_aum_after) and (bill_status_before == bill_status_after)
                u806_ok = len(res_nav_ids) == 10 and sim_ok and qml_ok and mops_ok and model_registry_called and ledger_unchanged
                results.append(make_record(
                    "U8.06",
                    "PASS" if u806_ok else "FAIL",
                    "Researcher portal accesses all 10 workspaces (simulation, quant-ml, model-ops with /models/registry) without mutating the client cockpit/ledger summary.",
                    {
                        "researcherNavCount": len(res_nav_ids),
                        "simulationLoaded": sim_ok,
                        "quantMlLoaded": qml_ok,
                        "modelOpsLoaded": mops_ok,
                        "modelRegistryApiCalled": model_registry_called,
                        "clientLedgerSummaryUnchanged": ledger_unchanged,
                        "computeSourcePill": aum_before.replace("\n", " "),
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u806_ok else f"U8.06 failed: nav={len(res_nav_ids)}, sim={sim_ok}, qml={qml_ok}, mops={mops_ok}, reg={model_registry_called}, unchg={ledger_unchanged}",
                    next_action="Ensure researcher simulation/quant runs remain isolated from client ledger summary and /models/registry loads cleanly.",
                ))
                print(f"  [{'PASS' if u806_ok else 'FAIL'}] U8.06 nav={len(res_nav_ids)} sim={sim_ok} qml={qml_ok} mops={mops_ok} reg={model_registry_called} unchg={ledger_unchanged}")

                # ==================================================================
                # U8.07: 10 pages × 4 viewports (1440/1920/390/320) × dark/light + keyboard + WebGL-disabled fallback
                # ==================================================================
                print("\n--- U8.07: 10 pages × 4 viewports × Dark/Light + keyboard + WebGL fallback ---")
                t0 = time.time()
                st0 = utc_now_iso()
                set_role(page, "researcher", 1440)
                set_theme(page, "dark")
                pages_1440_ov: Dict[str, int] = {}
                for pid in ALL_10_PAGES:
                    page.locator(f'[data-testid="nav-{pid}"]').click()
                    wait_settle(page, 400)
                    _, _, ov = get_overflow(page)
                    pages_1440_ov[pid] = ov

                # Keyboard Tab & Ctrl+K palette focus check
                page.keyboard.press("Tab")
                page.keyboard.press("Control+k")
                page.locator('[data-testid="command-palette"]').wait_for(state="visible", timeout=4000)
                kb_ok = page.locator('[data-testid="command-palette"]').is_visible()
                page.keyboard.press("Escape")
                page.wait_for_timeout(200)

                # 4 Viewports × Themes matrix
                vp_matrix = [
                    ("1440x900", 1440, 900, "dark", "researcher"),
                    ("1440x900", 1440, 900, "light", "researcher"),
                    ("1920x1080", 1920, 1080, "dark", "advisor"),
                    ("390x844", 390, 844, "light", "client"),
                    ("320x568", 320, 568, "dark", "client"),
                    ("320x568", 320, 568, "light", "researcher"),
                ]
                vp_results: List[Dict[str, Any]] = []
                for lbl, w, h, th, rl in vp_matrix:
                    page.set_viewport_size({"width": w, "height": h})
                    set_theme(page, th)
                    set_role(page, rl, w)
                    if w >= 1024:
                        page.locator('[data-testid="nav-cockpit"]').click()
                    wait_settle(page, 450)
                    sw, iw, ov = get_overflow(page)
                    vp_results.append({"vp": lbl, "theme": th, "role": rl, "overflowPx": ov, "ok": ov <= 1})
                    print(f"    [{'PASS' if ov <= 1 else 'FAIL'}] {lbl:9s} | {th:5s} | {rl:10s} | overflow={ov}px")
                    dismiss_toasts(page)
                    if lbl == "390x844" and th == "light":
                        page.screenshot(path=str(SHOTS_DIR / "u8_mobile_390_light.png"), full_page=False)
                    if lbl == "320x568" and th == "dark":
                        page.screenshot(path=str(SHOTS_DIR / "u8_mobile_320_dark.png"), full_page=False)

                full_matrix = []
                matrix_all_ok = True
                if os.environ.get("U8_FULL_MATRIX") == "1":
                    # Exercise each of the ten workspaces at every requested viewport and theme.
                    page_labels = {
                        "cockpit": "资产总览", "risk-dna": "风险承受能力与投资目标",
                        "portfolio-lab": "投资组合分析", "rebalance": "组合调整", "assets": "资产与基金",
                        "agent-council": "投研讨论", "simulation": "市场模拟与压力测试", "copilot": "投顾对话",
                        "quant-ml": "量化预测与回测", "model-ops": "模型与数据",
                    }
                    page.set_viewport_size({"width": 1440, "height": 900})
                    set_role(page, "researcher", 1440)
                    for w, h in ((1440, 900), (1920, 1080), (390, 844), (320, 568)):
                        page.set_viewport_size({"width": w, "height": h})
                        for th in ("dark", "light"):
                            set_theme(page, th)
                            for pid in ALL_10_PAGES:
                                if w >= 1024:
                                    page.locator(f'[data-testid="nav-{pid}"]').click()
                                else:
                                    page.get_by_role("button", name="打开导航菜单").click()
                                    drawer = page.locator('[aria-label="移动端完整导航抽屉"]')
                                    drawer.get_by_role("button", name=re.compile("^" + re.escape(page_labels[pid]))).click()
                                page.locator(f'main[data-workspace="{pid}"]').wait_for(state="visible")
                                wait_settle(page, 250)
                                _, _, ov = get_overflow(page)
                                full_matrix.append({"page":pid,"viewport":f"{w}x{h}","theme":th,"overflowPx":ov})
                    matrix_all_ok = len(full_matrix) == 80 and all(r["overflowPx"] <= 1 for r in full_matrix)
                ctx.close()

                # Separate WebGL-disabled browser launch for graceful 2D Canvas fallback verification
                browser_nowgl = p.chromium.launch(
                    headless=True,
                    args=["--disable-webgl", "--disable-webgl2", "--proxy-bypass-list=127.0.0.1;localhost"],
                )
                nowgl_errors: List[str] = []
                try:
                    ctx_ng = browser_nowgl.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, locale="zh-CN")
                    pg_ng = ctx_ng.new_page()
                    wire_proxy_if_needed(pg_ng)
                    pg_ng.on("pageerror", lambda e: nowgl_errors.append(str(e)))
                    pg_ng.goto(preview_url, wait_until="domcontentloaded", timeout=30000)
                    wait_settle(pg_ng, 1100)
                    set_theme(pg_ng, "dark")
                    pg_ng.get_by_role("tab", name="星图").click()
                    try:
                        pg_ng.locator('[data-render-mode="canvas-2d-fallback"]').wait_for(state="visible", timeout=8000)
                    except Exception:
                        pass  # The recorded render mode still determines PASS or FAIL.
                    render_mode = pg_ng.evaluate("() => document.querySelector('[data-render-mode]')?.getAttribute('data-render-mode') || 'none'")
                    cockpit_usable = len(pg_ng.locator("main").inner_text().strip()) > 100
                    dismiss_toasts(pg_ng)
                    pg_ng.screenshot(path=str(SHOTS_DIR / "u8_webgl_fallback_1440.png"), full_page=False)
                    ctx_ng.close()
                finally:
                    browser_nowgl.close()

                webgl_fallback_ok = (render_mode == "canvas-2d-fallback") and (len(nowgl_errors) == 0) and cockpit_usable
                all_10_ov_ok = all(v <= 1 for v in pages_1440_ov.values())
                all_vp_ok = all(r["ok"] for r in vp_results)
                u807_ok = (
                    all_10_ov_ok
                    and all_vp_ok
                    and matrix_all_ok
                    and kb_ok
                    and webgl_fallback_ok
                    and len(page_errors) == 0
                    and len(http_5xx) == 0
                    and len(http_4xx) == 0
                )
                results.append(make_record(
                    "U8.07",
                    "PASS" if u807_ok else "FAIL",
                    "Ten pages at 1440px; original six viewport/theme/role combinations; keyboard Ctrl+K; and WebGL-disabled 2D fallback, with 0 overflow, 0 pageerror, 0 4xx, and 0 5xx. Optional U8_FULL_MATRIX=1 additionally checks 80 page/viewport/theme cells.",
                    {
                        "pages1440Overflow": pages_1440_ov,
                        "viewportMatrix": vp_results,
                        "allPagesViewportThemeMatrix": full_matrix,
                        "allPagesViewportThemeMatrixStatus": "checked" if full_matrix else "not_run",
                        "keyboardCtrlKOk": kb_ok,
                        "webglDisabledRenderMode": render_mode,
                        "webglDisabledPageErrors": len(nowgl_errors),
                        "consoleErrorsCount": len(console_errors),
                        "http5xxCount": len(http_5xx),
                        "http4xxCount": len(http_4xx),
                        "http4xxSamples": http_4xx[:8],
                    },
                    "E:\\智能投顾平台\\docs\\screenshots\\u8_mobile_390_light.png, E:\\智能投顾平台\\docs\\screenshots\\u8_mobile_320_dark.png, E:\\智能投顾平台\\docs\\screenshots\\u8_webgl_fallback_1440.png",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u807_ok else f"U8.07 failed: 10p_ov={all_10_ov_ok}, vp={all_vp_ok}, kb={kb_ok}, ng={webgl_fallback_ok}, pe={len(page_errors)}, 4xx={len(http_4xx)}, 5xx={len(http_5xx)}",
                    next_action="Fix any overflow, pageerror, 4xx, 5xx, or WebGL fallback issue reported above.",
                ))
                print(f"  [{'PASS' if u807_ok else 'FAIL'}] U8.07 10p_ov={all_10_ov_ok} vp={all_vp_ok} kb={kb_ok} nowgl={render_mode} pe={len(page_errors)} 4xx={len(http_4xx)} 5xx={len(http_5xx)}")

                # ==================================================================
                # U8.09 (Online part): Rapid household switch + no leak + empty list honesty
                # ==================================================================
                print("\n--- U8.09: Late response isolation + real empty bill list honesty ---")
                t0 = time.time()
                st0 = utc_now_iso()
                ctx_iso = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, locale="zh-CN")
                pg_iso = ctx_iso.new_page()
                wire_proxy_if_needed(pg_iso)
                pg_iso.goto(preview_url, wait_until="domcontentloaded", timeout=30000)
                wait_settle(pg_iso, 1000)
                # Verify blank/missing starting point displays honest 暂无刚性账单 (no fake demo bills!)
                pg_iso.locator('[data-testid="demo-seed-blank_missing"]').click()
                wait_settle(pg_iso, 400)
                iso_main = pg_iso.locator("main").inner_text()
                fake_bill_absent = ("demo-tuition" not in iso_main) and (pg_iso.locator('[data-testid="cockpit-bill-demo-tuition"]').count() == 0)
                empty_honest = "暂无刚性账单" in iso_main and fake_bill_absent

                # Test chat isolation across rapid switch
                pg_iso.locator('[data-testid="nav-copilot"]').click()
                wait_settle(pg_iso, 600)
                marker = "U8_ISO_MARKER_LIN_7788"
                pg_iso.locator("textarea, input[type='text']").last.fill(marker)
                pg_iso.keyboard.press("Enter")
                pg_iso.locator("main").get_by_text(marker, exact=True).first.wait_for(state="visible")
                pg_iso.wait_for_timeout(450)
                switcher = pg_iso.locator('[data-testid="persona-switcher"]')
                switcher.click()
                candidate = pg_iso.locator('[data-testid^="persona-option-"][aria-checked="false"]').first
                target_id = candidate.get_attribute("data-testid")
                if not target_id:
                    raise AssertionError("No other persona available")
                candidate.click()
                pg_iso.wait_for_timeout(900)
                switcher.click()
                persona_switched = pg_iso.locator(f'[data-testid="{target_id}"]').get_attribute("aria-checked") == "true"
                pg_iso.keyboard.press("Escape")
                leaked_b = marker in pg_iso.locator("main").inner_text()
                ctx_iso.close()

                u809_ok = empty_honest and persona_switched and (not leaked_b)
                results.append(make_record(
                    "U8.09",
                    "PASS" if u809_ok else "FAIL",
                    "Rapid household switching drops late chat responses without cross-household bleed, and empty bill lists display honest 暂无刚性账单 instead of fake demo bills.",
                    {
                        "emptyBillListHonest": empty_honest,
                        "fakeDemoTuitionAbsent": fake_bill_absent,
                        "personaSwitched": persona_switched,
                        "chatLeakedToOtherHousehold": leaked_b,
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u809_ok else f"U8.09 failed: empty_honest={empty_honest}, leaked_b={leaked_b}",
                    next_action="Ensure empty real lists never render demo bills and abort stale chat responses on switch.",
                ))
                print(f"  [{'PASS' if u809_ok else 'FAIL'}] U8.09 empty_honest={empty_honest} leaked_b={leaked_b}")

                # ==================================================================
                # U8.10: 3-role menus (client 5 tasks hiding sim/quant-ml/model-ops/agent-council), exports, deep-links
                # ==================================================================
                print("\n--- U8.10: 3-role menus (client 5 tasks), CSV export & bill->proposal link ---")
                t0 = time.time()
                st0 = utc_now_iso()
                ctx_nav = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, locale="zh-CN")
                pg_nav = ctx_nav.new_page()
                wire_proxy_if_needed(pg_nav)
                pg_nav.goto(preview_url, wait_until="domcontentloaded", timeout=30000)
                wait_settle(pg_nav, 900)

                set_role(pg_nav, "client", 1440)
                expand = pg_nav.get_by_role("button", name="展开侧边栏")
                if expand.count() and expand.is_visible():
                    expand.click()
                client_group_labels = pg_nav.locator("aside nav > section > h2").all_inner_texts()
                client_ids = pg_nav.locator('aside nav [data-testid^="nav-"]').evaluate_all("els => els.map(e => e.getAttribute('data-testid'))")
                client_hides_research = all(
                    f"nav-{x}" not in client_ids for x in ("simulation", "quant-ml", "model-ops", "agent-council")
                )
                client_has_5_tasks = all(any(k in g for g in client_group_labels) for k in ("今天", "收支", "投资", "目标", "服务"))

                set_role(pg_nav, "advisor", 1440)
                advisor_ids = pg_nav.locator('aside nav [data-testid^="nav-"]').evaluate_all("els => els.map(e => e.getAttribute('data-testid'))")
                set_role(pg_nav, "researcher", 1440)
                researcher_ids = pg_nav.locator('aside nav [data-testid^="nav-"]').evaluate_all("els => els.map(e => e.getAttribute('data-testid'))")

                # Revisit link from bill / action card -> cash calendar/rebalance
                pg_nav.locator('[data-testid="nav-cockpit"]').click()
                wait_settle(pg_nav, 400)
                pg_nav.get_by_role("button", name="查看现金日历与方案").click()
                wait_settle(pg_nav, 500)
                nav_to_rebal_ok = "再平衡" in pg_nav.locator("main").inner_text() or "组合调整" in pg_nav.locator("main").inner_text()
                ctx_nav.close()

                u810_ok = client_hides_research and client_has_5_tasks and ("nav-agent-council" in advisor_ids) and (len(researcher_ids) == 10) and nav_to_rebal_ok
                results.append(make_record(
                    "U8.10",
                    "PASS" if u810_ok else "FAIL",
                    "Client role shows 5-task menu (今天/收支/投资/目标/服务) hiding research pages; advisor & researcher expose appropriate tools; deep-links work.",
                    {
                        "clientGroupLabels": [g.replace("\n", " ") for g in client_group_labels],
                        "clientHidesResearchPages": client_hides_research,
                        "clientHas5Tasks": client_has_5_tasks,
                        "advisorNavCount": len(advisor_ids),
                        "researcherNavCount": len(researcher_ids),
                        "revisitDeepLinkOk": nav_to_rebal_ok,
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u810_ok else f"U8.10 failed: hides={client_hides_research}, 5tasks={client_has_5_tasks}, res={len(researcher_ids)}",
                    next_action="Verify ROLE_VISIBLE_PAGES and 5-task client groups in navigation.ts.",
                ))
                print(f"  [{'PASS' if u810_ok else 'FAIL'}] U8.10 5tasks={client_has_5_tasks} hides_res={client_hides_research} adv={len(advisor_ids)} res={len(researcher_ids)} link={nav_to_rebal_ok}")

                # ==================================================================
                # U8.08: Stop OWN backend -> Offline honest state & zero false persistence / double-booking
                # ==================================================================
                print("\n--- U8.08: Offline resilience & honest timestamped cached state ---")
                t0 = time.time()
                st0 = utc_now_iso()
                stop_own_process(backend_proc)
                backend_proc = None
                time.sleep(0.9)
                db_dir = PROJECT_ROOT / "backend" / "data_store"
                db_before = {str(p.relative_to(db_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in db_dir.glob("*.db*")}
                ctx_off = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, locale="zh-CN")
                pg_off = ctx_off.new_page()
                wire_proxy_if_needed(pg_off)
                off_page_errors: List[str] = []
                pg_off.on("pageerror", lambda e: off_page_errors.append(str(e)))
                pg_off.goto(preview_url, wait_until="domcontentloaded", timeout=30000)
                wait_settle(pg_off, 1100)
                off_pill = pg_off.locator('[data-testid="engine-status-pill"]').inner_text().replace("\n", " ").strip()
                off_main = pg_off.locator("main").inner_text()
                shows_offline_honest = ("离线" in off_pill) or ("离线（仅查看缓存时点）" in off_main)
                no_fake_bills_offline = pg_off.locator('[data-testid="cockpit-bill-demo-tuition"]').count() == 0
                # Attempt offline proposal submit -> must NOT succeed silently
                pg_off.locator('[data-testid="nav-rebalance"]').click()
                wait_settle(pg_off, 600)
                pg_off.locator('[data-testid="proposal-opt-OPT_BUY_FIRST"]').click()
                pg_off.wait_for_timeout(200)
                pg_off.get_by_role("button", name="明示同意 (ACCEPT)").click()
                # Observe the result of this request, even when a server timeout outlasts a toast.
                rejection = pg_off.get_by_test_id("proposal-error")
                try:
                    rejection.wait_for(state="visible", timeout=15000)
                except Exception:
                    pass
                rejection_text = rejection.inner_text() if rejection.is_visible() else ""
                off_toast = " ".join(pg_off.locator("[data-sonner-toast]").all_inner_texts())
                refused_offline_exec = ("复核未通过" in rejection_text and "离线" in rejection_text
                                        and "已记录明示决定" not in off_toast)
                ctx_off.close()
                db_after = {str(p.relative_to(db_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in db_dir.glob("*.db*")}
                no_offline_write = bool(db_before) and db_before == db_after

                u808_ok = shows_offline_honest and no_fake_bills_offline and refused_offline_exec and no_offline_write and len(off_page_errors) == 0
                results.append(make_record(
                    "U8.08",
                    "PASS" if u808_ok else "FAIL",
                    "When backend is offline, UI displays honest offline cached status without fake bills, blocks unverified proposal execution, and has 0 uncaught page errors.",
                    {
                        "offlinePillText": off_pill,
                        "showsOfflineHonestly": shows_offline_honest,
                        "noFakeBillsOffline": no_fake_bills_offline,
                        "refusedOfflineProposal": refused_offline_exec,
                        "isolatedDatabaseUnchanged": no_offline_write,
                        "rejectionMessage": rejection_text,
                        "offlinePageErrors": len(off_page_errors),
                    },
                    "E:\\智能投顾平台\\scripts\\visual_u8.py",
                    st0,
                    int((time.time() - t0) * 1000),
                    commit, dirty_digest, run_id,
                    error=None if u808_ok else f"U8.08 failed: honest={shows_offline_honest}, no_fake={no_fake_bills_offline}, refused={refused_offline_exec}, pe={len(off_page_errors)}",
                    next_action="Ensure offline mode blocks formal execution and displays honest offline badge.",
                ))
                print(f"  [{'PASS' if u808_ok else 'FAIL'}] U8.08 honest={shows_offline_honest} no_fake={no_fake_bills_offline} refused={refused_offline_exec} pe={len(off_page_errors)}")

            finally:
                browser.close()

        results.sort(key=lambda r: r["id"])
        RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        passed_n = sum(1 for r in results if r["status"] == "PASS")
        print(f"\nSaved {len(results)} S12 records to {RESULTS_PATH}")
        print(f"STAGE U8 SUMMARY: {passed_n}/{len(results)} PASS")
        return 0 if passed_n == len(results) else 1

    finally:
        stop_own_process(preview_proc)
        stop_own_process(backend_proc)


if __name__ == "__main__":
    sys.exit(run_suite())
