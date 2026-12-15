"""Headless dashboard integration check with synthetic events (no radar)."""
import os
import math
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.websocket_server import RealtimeWebServer


def main():
    from playwright.sync_api import sync_playwright, expect
    out = ROOT / "results/dashboard_verification"
    out.mkdir(parents=True, exist_ok=True)
    server = RealtimeWebServer("127.0.0.1", 0)
    server.start()
    port = server.server.server_address[1]
    result = {"timestamp": "2026-10-19 12:00:00", "mode": "motion", "status": "ACTIVE_PERSON",
              "confidence": .92, "activity": .12, "probabilities":{"walk":.92,"sit":.03,"fall":.01,"normal":.04}}
    browser = None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1120})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.clock.install()
            page.goto(f"http://127.0.0.1:{port}")
            expect(page.locator("#connectState")).to_have_text("已连接")
            expect(page.locator("#wsUrl")).to_have_value(f"ws://127.0.0.1:{port}/ws")
            expect(page.locator("#monitorNotice")).to_have_attribute("data-tone", "waiting")
            page.locator("#exportEvents").click()
            expect(page.locator("#toast")).to_contain_text("暂无状态变化记录")
            page.clock.fast_forward(3500)
            page.screenshot(path=str(out / "web_waiting.png"), full_page=True, animations="disabled")
            server.publish(result)
            expect(page.locator("#status")).to_have_text("活动人员")
            for i in range(1, 24):
                server.publish(dict(result, activity=round(.12 + .22 * abs(math.sin(i * .35)) + .04 * math.sin(i * 1.7), 3), timestamp=f"2026-10-19 12:00:{i:02d}"))
                expect(page.locator("#sampleCount")).to_have_text(f"{i+1} / 60 个采样")
            expect(page.locator("#probWalk")).to_have_text("92.0%")
            expect(page.locator("#recentRecords tr")).to_have_count(8)
            expect(page.locator("#leadingClass")).to_have_text("行走")
            page.locator("#range15").click()
            expect(page.locator("#sampleCount")).to_have_text("15 / 15 个采样")
            expect(page.locator("#range15")).to_have_attribute("aria-pressed", "true")
            page.locator("#chart").focus()
            page.locator("#chart").press("End")
            expect(page.locator("#chartTooltip")).to_contain_text("12:00:23")
            page.locator("#chart").press("Escape")
            expect(page.locator("#chartTooltip")).to_be_hidden()
            page.locator("#range60").click()
            expect(page.locator("#sampleCount")).to_have_text("24 / 60 个采样")
            page.locator("#focusView").click()
            expect(page.locator("#focusView")).to_have_attribute("aria-pressed", "true")
            expect(page.locator(".sidebar")).to_be_hidden()
            page.evaluate("scrollTo({top:0,behavior:'instant'})")
            page.screenshot(path=str(out / "web_focus.png"), full_page=True, animations="disabled")
            page.locator("#focusView").click()
            expect(page.locator("#focusView")).to_have_attribute("aria-pressed", "false")
            page.locator("#showChanges").click()
            expect(page.locator("#changesView")).to_be_visible()
            expect(page.locator("#recentView")).to_be_hidden()
            page.locator("#showRecent").click()
            expect(page.locator("#recentRecords tr")).to_have_count(8)
            page.evaluate("scrollTo({top:0,behavior:'instant'})")
            page.wait_for_function("scrollY === 0")
            page.screenshot(path=str(out / "web_live.png"), full_page=True, animations="disabled")
            page.clock.fast_forward(6000)
            expect(page.locator("#status")).to_have_text("数据已过期，无法判断")
            expect(page.locator("#confidence")).to_have_text("--")
            page.evaluate("scrollTo({top:0,behavior:'instant'})")
            page.wait_for_function("scrollY === 0")
            page.screenshot(path=str(out / "web_stale.png"), full_page=True, animations="disabled")
            server.publish(result)
            expect(page.locator("#status")).to_have_text("活动人员")
            page.locator(".connection-settings summary").click()
            for _ in range(3):
                page.locator("#reconnect").click()
                expect(page.locator("#connectState")).to_have_text("已连接")
            server.publish(dict(result, status="FALL_PERSON", paused=True))
            expect(page.locator("#connection")).to_have_text("告警锁定，检测已暂停")
            page.clock.fast_forward(6000)
            expect(page.locator("#status")).to_contain_text("历史告警")
            expect(page.locator("#monitorNotice")).to_have_attribute("data-tone", "alarm")
            page.evaluate("scrollTo({top:0,behavior:'instant'})")
            page.screenshot(path=str(out / "web_alarm.png"), full_page=True, animations="disabled")
            server.publish({"kind": "alarm_reset", "mode": "motion"})
            expect(page.locator("#status")).to_have_text("等待新的判定")
            server.publish(result)
            expect(page.locator("#status")).to_have_text("活动人员")
            mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
            mobile.clock.install()
            mobile.goto(f"http://127.0.0.1:{port}")
            expect(mobile.locator("#status")).to_have_text("活动人员")
            expect(mobile.locator(".mobile-nav")).to_be_visible()
            if mobile.evaluate("document.documentElement.scrollWidth > innerWidth"):
                raise AssertionError("Mobile layout overflows horizontally")
            mobile.screenshot(path=str(out / "web_mobile.png"), full_page=True, animations="disabled")
            mobile.locator('.mobile-nav a[href="#events"]').click()
            expect(mobile.locator("#events")).to_be_in_viewport()
            mobile.locator('.mobile-nav a[href="#overview"]').click()
            narrow = browser.new_page(viewport={"width": 320, "height": 740})
            narrow.goto(f"http://127.0.0.1:{port}")
            expect(narrow.locator("#status")).to_have_text("活动人员")
            if narrow.evaluate("document.documentElement.scrollWidth > innerWidth"):
                raise AssertionError("320px layout overflows horizontally")
            for width in [1920, 1366, 1024, 768, 700]:
                responsive = browser.new_page(viewport={"width":width,"height":900})
                responsive.goto(f"http://127.0.0.1:{port}")
                expect(responsive.locator("#status")).to_have_text("活动人员")
                if responsive.evaluate("document.documentElement.scrollWidth > innerWidth"):
                    raise AssertionError(f"{width}px layout overflows horizontally")
                if width == 1024:
                    responsive.screenshot(path=str(out / "web_tablet.png"), full_page=True, animations="disabled")
                responsive.close()
            with page.expect_download() as pending_download:
                page.locator("#exportEvents").click()
            download = pending_download.value
            download.save_as(str(out / "event_export_check.json"))
            exported = json.loads((out / "event_export_check.json").read_text(encoding="utf-8"))
            if exported["total_events"] < 2 or not exported["events"]:
                raise AssertionError("Event export did not include session events")
            server.publish(dict(result, status="FALL_PERSON", paused=True))
            expect(mobile.locator("#status")).to_contain_text("历史告警")
            if mobile.evaluate("document.documentElement.scrollWidth > innerWidth"):
                raise AssertionError("Mobile alarm layout overflows horizontally")
            mobile.evaluate("scrollTo({top:0,behavior:'instant'})")
            mobile.screenshot(path=str(out / "web_mobile_alarm.png"), full_page=True, animations="disabled")
            server.publish({"kind":"alarm_reset","mode":"motion"})
            expect(page.locator("#status")).to_have_text("等待新的判定")
            server.publish(result)
            expect(page.locator("#status")).to_have_text("活动人员")
            server.close()
            expect(page.locator("#connectState")).to_have_text("离线")
            expect(page.locator("#status")).to_have_text("连接中断，无法判断")
            server = RealtimeWebServer("127.0.0.1", port)
            server.start()
            server.publish(result)
            page.clock.fast_forward(3000)
            expect(page.locator("#status")).to_have_text("活动人员")
            page.locator("#wsUrl").fill("http://invalid.example/")
            page.locator("#reconnect").click()
            expect(page.locator("#connectState")).to_have_text("地址无效")
            if errors:
                raise AssertionError(errors)
            browser.close()
            browser = None
            print("Browser checks passed: range, keyboard tooltip, focus, export, waiting/stale/alarm, reconnect, and 320-1920px layouts.")
    finally:
        server.close()


if __name__ == "__main__":
    main()
