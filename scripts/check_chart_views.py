"""Browser checks for the local preview. Run with the disposable QA ledger."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    errors: list[str] = []
    results = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-gpu", "--enable-unsafe-swiftshader", "--no-proxy-server"])
        for width, height in [(1536, 1024), (390, 844), (320, 720)]:
            page = browser.new_page(viewport={"width": width, "height": height}, locale="zh-CN",
                                    reduced_motion="reduce", has_touch=width < 500)
            page.set_default_timeout(40000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

            def capture(name: str) -> None:
                page.wait_for_timeout(450)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
                assert not page.locator("vite-error-overlay").count()
                page.screenshot(path=args.output / f"{width}-{name}.png")
                print(width, name, flush=True)

            page.goto(f"http://127.0.0.1:{args.port}/", wait_until="domcontentloaded")
            expect(page.get_by_test_id("hero-total-aum")).to_be_visible()
            expect(page.locator(".trend-column [data-chart-ready=true]")).to_be_visible()
            expect(page.locator(".brand-lockup img:visible").first).to_be_visible()
            page.wait_for_function("[...document.querySelectorAll('.brand-lockup img')].some(i => i.offsetWidth && i.naturalWidth)")
            expect(page.locator(".mix-row")).to_have_count(5)
            capture("overview")
            if width >= 1024:
                split = page.get_by_role("separator", name="调整图表分栏宽度")
                start = int(split.get_attribute("aria-valuenow"))
                split.press("ArrowLeft")
                expect(split).to_have_attribute("aria-valuenow", str(start - 2))
                split.press("Home")
                page.get_by_test_id("theme-toggle").click()
                expect(page.locator("html")).to_have_attribute("data-theme", "dark")
                capture("dark")
                page.get_by_test_id("theme-toggle").click()
                page.get_by_role("button", name="偏离目标").click()
                expect(page.get_by_role("button", name="偏离目标")).to_have_attribute("aria-pressed", "true")
            page.get_by_role("tab", name="对比目标").click()
            expect(page.locator(".mix-titles")).to_contain_text("目标")
            page.locator(".mix-list button").first.click()
            expect(page.locator(".mix-detail")).to_contain_text("目标")
            page.get_by_role("tab", name="资产分布图").click()
            expand = page.locator(".trend-column").get_by_role("button", name="全屏查看图表")
            expand.click()
            viewer = page.get_by_role("dialog")
            expect(viewer).to_be_visible()
            expect(viewer.locator("[data-chart-ready=true]")).to_be_visible()
            box = viewer.locator("canvas").first.bounding_box()
            assert box and box["height"] > height * 0.44 and box["width"] > width * 0.79
            page.mouse.move(box["x"] + box["width"] * .65, box["y"] + box["height"] * .54)
            capture("chart")
            chart_date = viewer.locator(".viewer-date").inner_text()
            dates = chart_date.split(" · ")[0].split(" — ")
            viewer.get_by_role("button", name="数据", exact=True).click()
            rows = viewer.locator("tbody tr")
            yearly = rows.count()
            assert 100 <= yearly <= 108 and yearly % 2 == 0
            expect(rows.first).to_contain_text(dates[0])
            expect(rows.last).to_contain_text(dates[1])
            expect(rows.first.locator("td").nth(2)).to_have_text("0")
            expect(rows.first.locator("td").nth(3)).to_have_text("%")
            viewer.get_by_role("button", name="60/40 基准").click()
            expect(rows).to_have_count(yearly // 2)
            viewer.get_by_role("button", name="近3月").click()
            quarterly = rows.count()
            assert 12 <= quarterly <= 15
            expect(viewer.locator(".viewer-date")).not_to_have_text(chart_date)
            capture("table")
            viewer.get_by_role("button", name="图表", exact=True).click()
            viewer.get_by_role("button", name="60/40 基准").click()
            with page.expect_download() as info:
                viewer.get_by_role("button", name="下载图表 PNG").click()
            image = info.value.path().read_bytes()
            assert image.startswith(b"\x89PNG\r\n\x1a\n") and len(image) > 6000
            assert int.from_bytes(image[16:20], "big") >= int(box["width"]) * 1.9
            page.keyboard.press("Escape")
            expect(viewer).to_have_count(0)
            expect(page.get_by_role("button", name="近3月")).to_have_attribute("aria-pressed", "true")
            expect(page.locator(".date-select select")).to_have_value("3")
            if width >= 1024:
                expect(expand).to_be_focused()
                page.evaluate("window.scrollTo(0, 1450)")
                page.wait_for_function("scrollY > 1000")
                for selector in ("scope-selector", "role-portal-switcher", "persona-switcher"):
                    page.get_by_test_id(selector).click()
                    item = page.get_by_role("menuitemradio", checked=True)
                    expect(item).to_be_in_viewport()
                    item.click()
                    expect(page.get_by_role("menu")).to_have_count(0)
                    assert page.evaluate("scrollY > 1000")
                page.get_by_test_id("nav-portfolio-lab").click()
                main = page.locator("main[data-workspace=portfolio-lab]")
                expect(main).to_be_visible()
                main.get_by_role("button", name="全屏查看图表").first.click()
                expect(viewer.locator("[data-chart-ready=true]")).to_be_visible()
                capture("frontier")
                viewer.get_by_role("button", name="数据", exact=True).click()
                assert viewer.locator("tbody tr").count() >= 10
                viewer.get_by_role("button", name="退出图表全屏").click()
                page.get_by_test_id("nav-model-ops").click()
                page.get_by_role("tab", name="评测与数据来源").click()
                review = page.get_by_test_id("business-review")
                expect(review).to_contain_text("0/17")
                expect(review).to_contain_text("1/17")
                expect(review.locator("tbody tr")).to_have_count(7)
                archive = page.get_by_test_id("engineering-review")
                expect(archive).to_contain_text("历史工程检查")
                capture("business")
                # Drop report fields at the network boundary. Unavailable data may never become a passing grade.
                page.route("**/api/enterprise/modelops/status*", lambda route: route.fulfill(json={"artifacts": {}}))
                page.get_by_role("button", name="刷新数据").click()
                expect(archive).to_contain_text("未评测")
                expect(archive).not_to_contain_text("10/10")
                expect(review).to_contain_text("0/17")
            results.append(dict(width=width, two_series_year=yearly, one_series_quarter=quarterly, png_bytes=len(image)))
            page.close()
        browser.close()
    (args.output / "chart-checks.json").write_text(
        json.dumps({"results": results, "errors": errors}, ensure_ascii=False, indent=2), encoding="utf-8")
    assert not errors, errors


if __name__ == "__main__":
    main()
