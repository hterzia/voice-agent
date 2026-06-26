"""End-to-end test for the instant-card + live-status redesign.

Exercises the feature on a real browser against the running phone gateway.
Hangs up via the card pill within ~5 seconds to avoid a long Twilio call.

Usage:
    .venv/bin/python scripts/e2e/test_instant_card_ux.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from playwright.sync_api import Page, WebSocket, sync_playwright

CENTER_URL = "https://localhost:8090/center"
TEST_NUMBER = os.environ.get("E2E_TEST_NUMBER", "3135550177")
TEST_GOAL = "instant-card UX verification"
# Default: do NOT hang up — let the user answer and converse. Pass
# E2E_AUTO_HANGUP=1 to re-enable the pill-click on LIVE (useful for CI where
# no human is on the other end).
AUTO_HANGUP = os.environ.get("E2E_AUTO_HANGUP", "0") == "1"


def _deploy_and_get_card(page, log, t0) -> tuple[str | None, int | None]:
    """Click DEPLOY AGENT, wait for snap-back + first card. Returns (card_id, snapback_ms)."""

    # Wait for either the deploy button to snap back, or an error.
    # Also capture the call_id from the DOM once the card appears.
    def button_snapped_back() -> bool:
        return page.eval_on_selector("#btnDeploy", "el => el.textContent.trim()") == "DEPLOY AGENT"

    card_id = None
    snapback_ms = None
    for _ in range(60):  # ~3s max
        page.wait_for_timeout(50)
        if button_snapped_back() and snapback_ms is None:
            snapback_ms = int((time.monotonic() - t0) * 1000)
        cards = page.query_selector_all(".live-card")
        if cards:
            card_id = cards[0].get_attribute("id")
            break
    return card_id, snapback_ms


def _observe_card_states(page, log, card_sel, state, cur_stripe, expected_rgb):
    """Assert dialing stripe then observe state transitions for up to 8s."""

    def stripe_rgb() -> str:
        return page.eval_on_selector(
            card_sel,
            "el => getComputedStyle(el).borderLeftColor",
        )

    def pill_text() -> str:
        return page.eval_on_selector(
            f"{card_sel} .call-state-pill .state-label",
            "el => el.textContent.trim()",
        )

    # ---- Observe state transitions for up to 8s ----
    states_seen = [state]
    deadline = time.monotonic() + 8.0
    seen_stripes: dict[str, str] = {state: cur_stripe}
    while time.monotonic() < deadline:
        page.wait_for_timeout(200)
        cur = page.eval_on_selector(card_sel, "el => el.getAttribute('data-call-state')")
        if cur and cur != states_seen[-1]:
            states_seen.append(cur)
            seen_stripes[cur] = stripe_rgb()
            log(f"State → {cur}  (stripe={seen_stripes[cur]}, pill={pill_text()!r})")
            exp = expected_rgb.get(cur)
            if exp and seen_stripes[cur] != exp:
                log(f"  WARN: stripe mismatch for {cur}: got {seen_stripes[cur]}, expected {exp}")
        if cur in ("live", "no_answer", "failed"):
            if cur == "live":
                break
            else:
                break

    log(f"States observed: {states_seen}")
    log(f"Stripes observed: {seen_stripes}")


def _maybe_hang_up(page, log, card_sel):
    """Optionally exercise the HANG UP pill (off by default for manual testing)."""
    current = page.eval_on_selector(card_sel, "el => el.getAttribute('data-call-state')")
    if AUTO_HANGUP and current in ("dialing", "ringing", "live"):
        log(f"AUTO_HANGUP=1 → clicking HANG UP pill (current={current})")
        page.click(f"{card_sel} .call-state-pill")
        page.wait_for_timeout(2500)
        still_present = page.query_selector(card_sel) is not None
        log(f"After HANG UP: card still present = {still_present}")
    else:
        log(f"Leaving call alive (state={current}). Hang up on the phone when done.")
        # Give the user some room to actually use the call.
        page.wait_for_timeout(1000)


def _dump_summary(page, log, ws_frames, console_msgs):
    """Dump WS frame summary, console errors, and the final DOM."""
    # ---- Dump WS frames summary ----
    types = [f.get("type") for f in ws_frames]
    log(f"WS frame types: {types}")
    if "snapshot" not in types:
        log("WARN: never saw a 'snapshot' frame")
    if "call_added" not in types:
        log(
            "WARN: never saw a 'call_added' frame (may be fine if /ws/calls connected after admission)"
        )

    # ---- Console error check ----
    if console_msgs:
        log("Console messages:")
        for m in console_msgs:
            log(f"  {m}")
    else:
        log("No console errors/warnings")

    # ---- Final DOM dump ----
    html = page.content()
    Path("/tmp/center_final.html").write_text(html)
    log("Final DOM → /tmp/center_final.html")


def run() -> int:
    ws_frames: list[dict] = []
    console_msgs: list[str] = []
    report: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        report.append(msg)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(ignore_https_errors=True, viewport={"width": 1280, "height": 900})
        page: Page = ctx.new_page()

        def on_console(msg):
            if msg.type in ("error", "warning"):
                console_msgs.append(f"[{msg.type}] {msg.text}")

        def on_websocket(ws: WebSocket):
            if "/ws/calls" not in ws.url:
                return
            log(f"WS opened → {ws.url}")

            def on_frame(payload):
                try:
                    data = json.loads(payload)
                except Exception:
                    return
                ws_frames.append(data)
                log(f"WS ← {data.get('type')} {data.get('state') or data.get('call_id') or ''}")

            ws.on("framereceived", on_frame)
            ws.on("close", lambda: log(f"WS closed ({ws.url})"))

        page.on("console", on_console)
        page.on("websocket", on_websocket)

        log(f"Navigating → {CENTER_URL}")
        page.goto(CENTER_URL, wait_until="networkidle")
        page.wait_for_selector("#btnNewCall", timeout=5000)

        # Wait a beat for /ws/calls to connect + receive initial snapshot
        page.wait_for_timeout(500)

        # ---- Open the new-call form ----
        log("Click + NEW CALL")
        page.click("#btnNewCall")
        page.wait_for_selector("#callNumber:visible", timeout=2000)
        page.fill("#callNumber", TEST_NUMBER)
        page.fill("#callGoal", TEST_GOAL)

        # ---- Deploy + measure snap-back ----
        t0 = time.monotonic()
        log("Click DEPLOY AGENT")
        page.click("#btnDeploy")

        card_id, snapback_ms = _deploy_and_get_card(page, log, t0)

        if card_id is None:
            log("FAIL: no .live-card appeared within 3s")
            browser.close()
            return 1

        log(f"Card appeared: {card_id}  (button snap-back {snapback_ms} ms)")

        # ---- Assert optimistic state ----
        card_sel = f"#{card_id}"
        state = page.eval_on_selector(card_sel, "el => el.getAttribute('data-call-state')")
        pill = page.eval_on_selector(
            f"{card_sel} .call-state-pill .state-label", "el => el.textContent.trim()"
        )
        log(f"Optimistic state = {state!r}  pill = {pill!r}")
        assert state == "dialing", f"expected dialing, got {state!r}"
        assert pill == "DIALING", f"expected DIALING, got {pill!r}"

        expected_rgb = {
            # Values taken from :root CSS variables in recordings.html
            "dialing": "rgb(255, 214, 10)",  # --yellow #ffd60a
            "ringing": "rgb(255, 0, 110)",  # --pink #ff006e
            "live": "rgb(6, 255, 165)",  # --lime #06ffa5
            "no_answer": "rgb(255, 107, 53)",  # --orange #ff6b35
            "failed": "rgb(255, 107, 53)",  # --orange
        }

        # Check the dialing stripe right now.
        cur_stripe = page.eval_on_selector(
            card_sel,
            "el => getComputedStyle(el).borderLeftColor",
        )
        log(f"Dialing stripe = {cur_stripe}  (expected {expected_rgb['dialing']})")
        assert cur_stripe == expected_rgb["dialing"], f"dialing stripe mismatch: {cur_stripe}"

        _observe_card_states(page, log, card_sel, state, cur_stripe, expected_rgb)

        _maybe_hang_up(page, log, card_sel)

        _dump_summary(page, log, ws_frames, console_msgs)

        browser.close()

    # Write a report file too.
    Path("/tmp/e2e_report.txt").write_text("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
