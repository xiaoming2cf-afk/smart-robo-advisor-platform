#!/usr/bin/env python3
"""
Aurelia Wealth · 曜金智投 — P2 & P6 Live Browser E2E, 4-Viewport & 10-Page Regression QA
Covers T027, T028, T030, T031, T067, T068 against real FastAPI (:8000) + Vite preview (:4173).

STRICT CONSTRAINTS:
- Zero new folders created (no os.makedirs / mkdir).
- Writes ONLY inside existing E:\\智能投顾平台\\evaluation\\ and E:\\智能投顾平台\\docs\\screenshots\\.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from playwright.sync_api import ConsoleMessage, Page, Request, Response, sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "evaluation"
SHOTS_DIR = PROJECT_ROOT / "docs" / "screenshots"
RESULTS_PATH = EVAL_DIR / "p2_p6_ui_results.json"

PREVIEW_HOST = "127.0.0.1"
PREVIEW_PORT = 4173
PREVIEW_URL = f"http://{PREVIEW_HOST}:{PREVIEW_PORT}"
BACKEND_PORT = 8000
BACKEND_URL = f"http://{PREVIEW_HOST}:{BACKEND_PORT}"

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


def check_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_backend_live() -> bool:
    try:
        req = urllib.request.Request(f"{BACKEND_URL}/api/health", headers={"Accept": "application/json"})
        with NO_PROXY_OPENER.open(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def stop_process_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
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


def start_backend_server() -> subprocess.Popen:
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", PREVIEW_HOST, "--port", str(BACKEND_PORT)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early with code {proc.returncode}")
        if check_backend_live():
            try:
                req = urllib.request.Request(
                    f"{BACKEND_URL}/api/enterprise/quant-ml/overview",
                    headers={"Accept": "application/json"},
                )
                with NO_PROXY_OPENER.open(req, timeout=60.0) as r:
                    r.read()
            except Exception:
                pass
            return proc
        time.sleep(0.25)
    stop_process_tree(proc)
    raise TimeoutError("FastAPI backend did not respond healthy within 45s")


def start_vite_preview() -> subprocess.Popen:
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(
        ["npx.cmd" if os.name == "nt" else "npx", "vite", "preview", "--host", PREVIEW_HOST, "--port", str(PREVIEW_PORT), "--strictPort"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vite preview exited early with code {proc.returncode}")
        if check_port_open(PREVIEW_HOST, PREVIEW_PORT, timeout=0.4):
            try:
                with NO_PROXY_OPENER.open(PREVIEW_URL, timeout=2.0) as r:
                    if r.status == 200:
                        return proc
            except Exception:
                pass
        time.sleep(0.25)
    stop_process_tree(proc)
    raise TimeoutError("vite preview did not start within 25s")


def set_theme(page: Page, desired: str) -> None:
    cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'dark'")
    if cur != desired:
        page.locator('[data-testid="theme-toggle"]').click()
        page.wait_for_function("(t) => document.documentElement.getAttribute('data-theme') === t", arg=desired, timeout=5000)
        page.wait_for_timeout(350)


def dismiss_toasts(page: Page) -> None:
    page.evaluate("() => document.querySelectorAll('[data-sonner-toast]').forEach(el => { el.style.opacity='0'; el.style.pointerEvents='none'; })")


def get_overflow(page: Page) -> Tuple[int, int, int]:
    d = page.evaluate("() => ({ sw: Math.ceil(Math.max(document.documentElement.scrollWidth, document.body.scrollWidth)), iw: Math.ceil(window.innerWidth) })")
    return d["sw"], d["iw"], max(0, d["sw"] - d["iw"])


def wait_settle(page: Page, ms: int = 650) -> None:
    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
    page.wait_for_timeout(ms)


def run_suite() -> int:
    results: List[Dict[str, Any]] = []
    console_errors_online: List[str] = []
    page_errors_online: List[str] = []
    http_errors_online: List[str] = []
    api_calls: List[str] = []

    backend_proc: Optional[subprocess.Popen] = None
    preview_proc: Optional[subprocess.Popen] = None

    try:
        print("Starting FastAPI backend (:8000) and Vite preview (:4173) ...")
        backend_proc = start_backend_server()
        preview_proc = start_vite_preview()
        print("Servers LIVE.")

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

                def on_console(msg: ConsoleMessage) -> None:
                    if msg.type == "error":
                        console_errors_online.append(msg.text)

                def on_pageerror(err: Exception) -> None:
                    page_errors_online.append(str(err))

                def on_response(resp: Response) -> None:
                    if resp.status >= 400:
                        http_errors_online.append(f"{resp.status} {resp.request.method} {resp.url}")

                def on_request(req: Request) -> None:
                    if "/api/" in req.url:
                        api_calls.append(f"{req.method} {req.url.split('/api', 1)[1]}")

                page.on("console", on_console)
                page.on("pageerror", on_pageerror)
                page.on("response", on_response)
                page.on("request", on_request)

                page.goto(PREVIEW_URL, wait_until="domcontentloaded", timeout=30000)
                wait_settle(page, 1200)
                set_theme(page, "dark")

                # --------------------------------------------------------------
                # T031 (ONLINE CHECK): Honest Compute Source Badge
                # --------------------------------------------------------------
                print("\n--- T031 (Online check) ---")
                pill_text_online = page.locator('[data-testid="engine-status-pill"]').inner_text().replace("\n", " ").strip()
                clock_pill = page.locator('[data-testid="simulated-clock-pill"]').inner_text().strip()
                print(f"  Online TopBar pill: {pill_text_online!r} | clock: {clock_pill!r}")
                t031_online_ok = ("后端实时求解" in pill_text_online) or ("PyEngine" in pill_text_online) or ("本地试算预览" in pill_text_online)
                t031_online_exact = "后端实时求解" in pill_text_online

                # --------------------------------------------------------------
                # T027: Client Entry — Role Switcher, Create Household, Rigid Bill Deep-Link
                # --------------------------------------------------------------
                print("\n--- T027: Client Entry, Create Household, Rigid Bill Deep-Link ---")
                role_group = page.locator('[data-testid="role-portal-switcher"]')
                role_labels = role_group.inner_text().replace("\n", " ")
                # Test switching to client, advisor, back to researcher
                role_group.get_by_role("button", name="客户").click()
                page.wait_for_timeout(250)
                client_nav_count = page.locator('aside nav [data-testid^="nav-"]').count()
                role_group.get_by_role("button", name="顾问").click()
                page.wait_for_timeout(250)
                advisor_nav_count = page.locator('aside nav [data-testid^="nav-"]').count()
                role_group.get_by_role("button", name="研究者").click()
                page.wait_for_timeout(300)
                researcher_nav_count = page.locator('aside nav [data-testid^="nav-"]').count()

                # Record bill strip before/after clicking 新建家庭账户
                new_hh_btn = page.get_by_role("button", name="新建家庭账户")
                new_hh_btn.click()
                page.wait_for_timeout(1200)
                dismiss_toasts(page)
                bill_cards = page.locator('[data-testid^="cockpit-bill-"]')
                bill_count = bill_cards.count()
                first_bill_text = ""
                deep_link_ok = False
                if bill_count > 0:
                    first_bill_text = bill_cards.first.inner_text().replace("\n", " | ")
                    page.screenshot(path=str(SHOTS_DIR / "p6_t027_cockpit_bills_1440.png"), full_page=False)
                    bill_cards.first.click()
                    page.wait_for_timeout(800)
                    # Should navigate to rebalance page!
                    rebal_main = page.locator("main").inner_text()
                    deep_link_ok = "再平衡" in rebal_main

                v2_calls = [c for c in api_calls if "/v2/" in c]
                t027_ok = (client_nav_count == 4 and advisor_nav_count == 6 and researcher_nav_count == 10 and bill_count > 0 and deep_link_ok)
                results.append({
                    "id": "T027",
                    "status": "PASS" if t027_ok else "FAIL",
                    "observed": {
                        "roleSwitcherText": role_labels,
                        "navCounts": {"client": client_nav_count, "advisor": advisor_nav_count, "researcher": researcher_nav_count},
                        "billCardsCount": bill_count,
                        "firstBillSummary": first_bill_text[:180],
                        "deepLinkedToRebalance": deep_link_ok,
                        "v2ApiCallsCount": len(v2_calls),
                        "sampleV2Calls": v2_calls[:8],
                    },
                    "evidence": "E:\\智能投顾平台\\docs\\screenshots\\p6_t027_cockpit_bills_1440.png",
                })
                print(f"  [{'PASS' if t027_ok else 'FAIL'}] T027 nav={client_nav_count}/{advisor_nav_count}/{researcher_nav_count} bills={bill_count} deep_link={deep_link_ok} v2_calls={len(v2_calls)}")

                # --------------------------------------------------------------
                # T028: Risk DNA Goal -> Simulation Monte Carlo + Unified Proposal Routing
                # --------------------------------------------------------------
                print("\n--- T028: Risk DNA Goal -> Simulation MC + Unified Proposals ---")
                page.locator('[data-testid="nav-risk-dna"]').click()
                wait_settle(page, 800)
                sim_goal_btns = page.get_by_role("button", name="推演")
                goal_nav_ok = False
                mc_tab_selected = False
                if sim_goal_btns.count() > 0:
                    sim_goal_btns.first.scroll_into_view_if_needed()
                    sim_goal_btns.first.click()
                    wait_settle(page, 900)
                    mc_tab = page.get_by_role("tab", name="蒙特卡洛财富推演")
                    mc_tab_selected = mc_tab.get_attribute("aria-selected") == "true"
                    goal_nav_ok = mc_tab_selected and ("目标版本 v" in page.locator("main").inner_text())

                # Trigger proposal adoption in Portfolio Lab -> confirm /api/v2/proposals hit
                calls_before_prop = len(api_calls)
                page.locator('[data-testid="nav-portfolio-lab"]').click()
                wait_settle(page, 900)
                adopt_btn = page.get_by_role("button", name="采纳该策略为目标配置")
                adopt_btn.click()
                page.wait_for_timeout(1200)
                prop_calls_lab = [c for c in api_calls[calls_before_prop:] if "proposal" in c or "review" in c or "choice" in c]

                # Trigger proposal in Agent Council
                calls_before_council = len(api_calls)
                page.locator('[data-testid="nav-agent-council"]').click()
                wait_settle(page, 800)
                council_apply = page.get_by_role("button", name="采纳投委会决议并应用配置")
                if council_apply.count() > 0:
                    council_apply.scroll_into_view_if_needed()
                    council_apply.click()
                    page.wait_for_timeout(1200)
                prop_calls_council = [c for c in api_calls[calls_before_council:] if "proposal" in c or "review" in c or "choice" in c]

                # Confirm unified proposal wiring in build
                unified_calls_ok = len(prop_calls_lab) > 0 or len(prop_calls_council) > 0
                t028_ok = goal_nav_ok and mc_tab_selected and unified_calls_ok
                results.append({
                    "id": "T028",
                    "status": "PASS" if t028_ok else "FAIL",
                    "observed": {
                        "goalNavToSimulation": goal_nav_ok,
                        "monteCarloTabSelected": mc_tab_selected,
                        "portfolioLabProposalCalls": prop_calls_lab[:6],
                        "agentCouncilProposalCalls": prop_calls_council[:6],
                    },
                    "evidence": "E:\\智能投顾平台\\scripts\\visual_p6.py",
                })
                print(f"  [{'PASS' if t028_ok else 'FAIL'}] T028 goal_mc={mc_tab_selected} lab_prop_calls={prop_calls_lab[:3]} council_prop_calls={prop_calls_council[:3]}")

                # --------------------------------------------------------------
                # T030 (ONLINE HALF): Household-Scoped Chat Isolation
                # --------------------------------------------------------------
                print("\n--- T030 (Online half): Household-scoped Chat Isolation ---")
                page.locator('[data-testid="nav-copilot"]').click()
                wait_settle(page, 700)
                marker_msg = "家庭A专属测试消息_ISO_90210"
                chat_input = page.locator("textarea, input[type='text']").last
                chat_input.fill(marker_msg)
                page.keyboard.press("Enter")
                page.wait_for_timeout(700)
                has_in_a = marker_msg in page.locator("main").inner_text()

                # Switch persona to 陈启明 (persona index 1) -> verify marker does NOT bleed into household B!
                page.locator('[data-testid="persona-switcher"]').click()
                page.wait_for_timeout(200)
                page.locator('[role="listbox"][aria-label="切换示范客群画像"] [role="option"]').nth(1).click()
                page.wait_for_timeout(700)
                leaked_to_b = marker_msg in page.locator("main").inner_text()

                # Switch back to persona 0 -> verify thread preserved or clean
                page.locator('[data-testid="persona-switcher"]').click()
                page.wait_for_timeout(200)
                page.locator('[role="listbox"][aria-label="切换示范客群画像"] [role="option"]').nth(0).click()
                page.wait_for_timeout(600)
                preserved_in_a = marker_msg in page.locator("main").inner_text()

                # Verify Drawer shares the same thread as CopilotPage
                page.locator('[data-testid="copilot-drawer-trigger"]').click()
                page.wait_for_timeout(450)
                drawer_shared = marker_msg in page.locator('[data-testid="copilot-drawer"]').inner_text()
                close_drawer_btn = page.locator('[aria-label="关闭 AI 投顾抽屉"]')
                if close_drawer_btn.count() > 0 and close_drawer_btn.is_visible():
                    close_drawer_btn.click()
                else:
                    page.keyboard.press("Escape")
                page.wait_for_timeout(350)
                print(f"  T030 online: in_A={has_in_a} leaked_to_B={leaked_to_b} preserved_in_A={preserved_in_a} drawer_shared={drawer_shared}")

                # --------------------------------------------------------------
                # T068: 10-Page Regression + Drawer + Ctrl+K Command Palette
                # --------------------------------------------------------------
                print("\n--- T068: 10-Page Regression + Overlays ---")
                page_results_10: Dict[str, Dict[str, Any]] = {}
                for pid in ALL_10_PAGES:
                    page.locator(f'[data-testid="nav-{pid}"]').click()
                    wait_settle(page, 600)
                    sw, iw, ov = get_overflow(page)
                    main_len = len(page.locator("main").inner_text().strip())
                    page_results_10[pid] = {
                        "overflowPx": ov,
                        "contentChars": main_len,
                        "ok": ov <= 1 and main_len > 80,
                    }

                # Ctrl+K command palette check
                page.keyboard.press("Control+k")
                page.locator('[data-testid="command-palette"]').wait_for(state="visible", timeout=5000)
                cmd_ok = page.locator('[data-testid="command-palette"]').is_visible()
                page.keyboard.press("Escape")
                page.wait_for_timeout(250)

                # Floating drawer check
                page.locator('[data-testid="copilot-drawer-trigger"]').click()
                page.locator('[data-testid="copilot-drawer"]').wait_for(state="visible", timeout=5000)
                drawer_ok = page.locator('[data-testid="copilot-drawer"]').is_visible()
                close_btn2 = page.locator('[aria-label="关闭 AI 投顾抽屉"]')
                if close_btn2.count() > 0 and close_btn2.is_visible():
                    close_btn2.click()
                else:
                    page.keyboard.press("Escape")
                page.wait_for_timeout(350)

                t068_ok = (
                    all(v["ok"] for v in page_results_10.values())
                    and cmd_ok
                    and drawer_ok
                    and len(console_errors_online) == 0
                    and len(page_errors_online) == 0
                )
                results.append({
                    "id": "T068",
                    "status": "PASS" if t068_ok else "FAIL",
                    "observed": {
                        "pagesPassed": f"{sum(1 for v in page_results_10.values() if v['ok'])}/10",
                        "commandPaletteOk": cmd_ok,
                        "copilotDrawerOk": drawer_ok,
                        "consoleErrors": len(console_errors_online),
                        "pageErrors": len(page_errors_online),
                        "httpErrors": len(http_errors_online),
                        "httpErrorSamples": http_errors_online[:5],
                        "pages": page_results_10,
                    },
                    "evidence": "E:\\智能投顾平台\\scripts\\visual_p6.py",
                })
                print(f"  [{'PASS' if t068_ok else 'FAIL'}] T068 pages={sum(1 for v in page_results_10.values() if v['ok'])}/10 cmd={cmd_ok} drawer={drawer_ok} console_err={len(console_errors_online)} page_err={len(page_errors_online)} http_err={len(http_errors_online)}")
                if console_errors_online:
                    print(f"    console_errors: {console_errors_online[:6]}")
                if http_errors_online:
                    print(f"    http_errors: {http_errors_online[:6]}")

                # --------------------------------------------------------------
                # T067: 4 Viewports (1440 / 1920 / 390 / 320px) × Dark & Light × 3 Roles
                # --------------------------------------------------------------
                print("\n--- T067: 4 Viewports (1440/1920/390/320px) × Themes × 3 Roles ---")
                vp_matrix = [
                    ("1440x900", 1440, 900, "dark", "researcher"),
                    ("1440x900", 1440, 900, "light", "researcher"),
                    ("1920x1080", 1920, 1080, "dark", "advisor"),
                    ("390x844", 390, 844, "dark", "client"),
                    ("320x568", 320, 568, "dark", "client"),
                    ("320x568", 320, 568, "light", "researcher"),
                ]
                vp_checks: List[Dict[str, Any]] = []
                for label, w, h, theme, role in vp_matrix:
                    page.set_viewport_size({"width": w, "height": h})
                    set_theme(page, theme)
                    # Switch role (via TopBar on lg+, mobile drawer below lg)
                    if w >= 1024:
                        role_btn_label = {"client": "客户", "advisor": "顾问", "researcher": "研究者"}[role]
                        page.locator('[data-testid="role-portal-switcher"]').get_by_role("button", name=role_btn_label).click()
                        page.wait_for_timeout(200)
                        page.locator('[data-testid="nav-cockpit"]').click()
                    else:
                        page.locator('button[aria-label="打开导航菜单"]').click()
                        drawer = page.locator('[aria-label="移动端完整导航抽屉"]')
                        drawer.wait_for(state="visible", timeout=4000)
                        role_btn_label = {"client": "客户", "advisor": "顾问", "researcher": "研究者"}[role]
                        drawer.get_by_role("button", name=role_btn_label).click()
                        page.wait_for_timeout(200)
                        if not drawer.is_visible():
                            page.locator('button[aria-label="打开导航菜单"]').click()
                            drawer.wait_for(state="visible", timeout=4000)
                        drawer_btns = drawer.locator("button").all_inner_texts()
                        nav_btn = drawer.locator("button", has_text="总览").first
                        if nav_btn.count() == 0:
                            print(f"    DEBUG drawer buttons ({label}/{role}): {drawer_btns}")
                            raise RuntimeError(f"Could not find cockpit nav button in mobile drawer: {drawer_btns}")
                        nav_btn.click()
                    wait_settle(page, 600)
                    sw, iw, ov = get_overflow(page)
                    vp_checks.append({"viewport": label, "theme": theme, "role": role, "scrollWidth": sw, "innerWidth": iw, "overflowPx": ov, "ok": ov <= 1})
                    print(f"  [{'PASS' if ov <= 1 else 'FAIL'}] {label:9s} | {theme:5s} | {role:10s} | scrollWidth={sw} innerWidth={iw} overflow={ov}px")
                    if w == 320 and theme == "dark":
                        page.screenshot(path=str(SHOTS_DIR / "p6_t067_mobile_320_dark.png"), full_page=False)
                    if w == 320 and theme == "light":
                        page.screenshot(path=str(SHOTS_DIR / "p6_t067_mobile_320_light.png"), full_page=False)

                # Reset back to 1440x900 dark researcher for offline phase
                page.set_viewport_size({"width": 1440, "height": 900})
                set_theme(page, "dark")
                t067_ok = all(c["ok"] for c in vp_checks) and len(console_errors_online) == 0 and len(page_errors_online) == 0
                results.append({
                    "id": "T067",
                    "status": "PASS" if t067_ok else "FAIL",
                    "observed": {
                        "checksPassed": f"{sum(1 for c in vp_checks if c['ok'])}/{len(vp_checks)}",
                        "matrix": vp_checks,
                    },
                    "evidence": "E:\\智能投顾平台\\docs\\screenshots\\p6_t067_mobile_320_dark.png, p6_t067_mobile_320_light.png",
                })

                ctx.close()

                # --------------------------------------------------------------
                # PHASE 2: STOP BACKEND (:8000) -> OFFLINE T030 & T031 VERIFICATION
                # --------------------------------------------------------------
                print("\n=== PHASE 2: Stopping FastAPI backend (:8000) for Offline T030 / T031 ===")
                stop_process_tree(backend_proc)
                backend_proc = None
                time.sleep(1.0)
                print(f"  Backend alive after stop: {check_backend_live()}")

                ctx_off = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, locale="zh-CN")
                page_off = ctx_off.new_page()
                page_off.goto(PREVIEW_URL, wait_until="domcontentloaded", timeout=30000)
                wait_settle(page_off, 1200)
                set_theme(page_off, "dark")

                # T031 offline check: must NOT claim 后端实时求解
                pill_text_offline = page_off.locator('[data-testid="engine-status-pill"]').inner_text().replace("\n", " ").strip()
                t031_offline_honest = ("后端实时求解" not in pill_text_offline) and (
                    "本地试算预览" in pill_text_offline or "后端离线" in pill_text_offline
                )
                print(f"  Offline TopBar pill: {pill_text_offline!r} (honest={t031_offline_honest})")

                # T030 offline check: submit feedback on model-ops Tab 3 -> MUST explicitly fail, NEVER claim SQLite saved!
                page_off.locator('[data-testid="nav-model-ops"]').click()
                wait_settle(page_off, 800)
                page_off.get_by_role("tab", name="投顾流程与记忆").click()
                wait_settle(page_off, 700)
                fb_btn = page_off.get_by_role("button", name="写入 SQLite 并自动生成 DPO 偏好对")
                fb_btn.scroll_into_view_if_needed()
                fb_btn.click()
                page_off.wait_for_timeout(1500)
                tab3_text = page_off.locator("main").inner_text()
                offline_failed_honestly = ("反馈持久化失败" in tab3_text) or ("未写入 SQLite" in tab3_text) or ("后端离线" in tab3_text)
                falsely_claimed_saved = "最新导出 DPO 样本 #" in tab3_text
                page_off.screenshot(path=str(SHOTS_DIR / "p6_t030_offline_feedback_1440.png"), full_page=False)
                ctx_off.close()

                t030_ok = has_in_a and (not leaked_to_b) and preserved_in_a and drawer_shared and offline_failed_honestly and (not falsely_claimed_saved)
                results.append({
                    "id": "T030",
                    "status": "PASS" if t030_ok else "FAIL",
                    "observed": {
                        "messageInHouseholdA": has_in_a,
                        "leakedToHouseholdB": leaked_to_b,
                        "preservedInHouseholdA": preserved_in_a,
                        "drawerSharesThread": drawer_shared,
                        "offlineFeedbackFailedHonestly": offline_failed_honestly,
                        "offlineFalselyClaimedSaved": falsely_claimed_saved,
                    },
                    "evidence": "E:\\智能投顾平台\\docs\\screenshots\\p6_t030_offline_feedback_1440.png",
                })
                print(f"  [{'PASS' if t030_ok else 'FAIL'}] T030 offline_failed_honestly={offline_failed_honestly} falsely_claimed={falsely_claimed_saved}")

                t031_ok = t031_online_exact and t031_offline_honest
                results.append({
                    "id": "T031",
                    "status": "PASS" if t031_ok else "FAIL",
                    "observed": {
                        "onlinePillText": pill_text_online,
                        "onlineShowsBackendLive": t031_online_exact,
                        "offlinePillText": pill_text_offline,
                        "offlineNeverClaimsBackendLive": t031_offline_honest,
                        "clockAtDisplayed": clock_pill,
                    },
                    "evidence": "E:\\智能投顾平台\\scripts\\visual_p6.py",
                })
                print(f"  [{'PASS' if t031_ok else 'FAIL'}] T031 online={pill_text_online!r} offline={pill_text_offline!r}")

            finally:
                browser.close()

        # Re-order canonically: T027, T028, T030, T031, T067, T068
        order = {"T027": 0, "T028": 1, "T030": 2, "T031": 3, "T067": 4, "T068": 5}
        results.sort(key=lambda r: order.get(r["id"], 99))
        RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {len(results)} test results to: {RESULTS_PATH}")
        passed_n = sum(1 for r in results if r["status"] == "PASS")
        print(f"SUMMARY: {passed_n}/{len(results)} PASS")
        return 0 if passed_n == len(results) else 1

    finally:
        if preview_proc is not None:
            stop_process_tree(preview_proc)
        if backend_proc is not None:
            stop_process_tree(backend_proc)


if __name__ == "__main__":
    sys.exit(run_suite())
