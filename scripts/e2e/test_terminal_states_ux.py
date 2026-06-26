"""End-to-end test for the terminal-state / error UI paths.

Sibling to ``test_instant_card_ux.py`` — exercises the error-banner +
no-leaked-card path WITHOUT ringing a real phone. Strategy:

  Phase 1 (real server round-trip)
    Submit DEPLOY AGENT with an obviously invalid E.164 number
    (``+10000000000``). Twilio's REST API rejects this number during
    ``calls.create()``, ``place_call_initiate`` raises ``TransportError``,
    and the API returns 400 with ``{"error": "..."}``. Frontend must:
      - surface the error banner
      - NOT leave an optimistic card in the DOM
      - re-enable the DEPLOY AGENT button (snap-back)
      - NOT receive a stray /ws/calls call_added frame

  Phase 2 (DOM-level terminal-state UI)
    Calls `renderOrUpdateCard` (exposed on window) with a synthetic
    `failed` payload to assert the × dismiss button appears and dismisses,
    then with `no_answer` to assert the REDIAL button appears.

The server-side state-mapping logic is covered by unit tests in
``tests/test_call_state_broadcast.py`` — this script just exercises the
DOM/CSS the user actually sees.

Usage:
    .venv/bin/python scripts/e2e/test_terminal_states_ux.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from playwright.sync_api import Page, WebSocket, sync_playwright

CENTER_URL = "https://localhost:8090/center"
# Twilio rejects this in REST validation — it is the documented "invalid"
# range and never leaves Twilio's servers, so no PSTN charge / no ring.
INVALID_NUMBER = os.environ.get("E2E_INVALID_NUMBER", "+10000000000")
TEST_GOAL = "terminal-state UX verification (must NOT ring a phone)"


def _phase1_invalid_number(page, log, fail, ws_frames, baseline_card_count, baseline_added_frames):
    """Phase 1: invalid-number submit must error and NOT create a card."""
    log("")
    log("=== Phase 1: invalid-number error path ===")
    log("Click + NEW CALL")
    page.click("#btnNewCall")
    page.wait_for_selector("#callNumber:visible", timeout=2000)
    page.fill("#callNumber", INVALID_NUMBER)
    page.fill("#callGoal", TEST_GOAL)

    log(f"DEPLOY AGENT with invalid number {INVALID_NUMBER!r}")
    page.click("#btnDeploy")

    # Wait up to 8s for either the error banner OR the deploy button to
    # snap back. The banner appearance is the success signal.
    deadline = time.monotonic() + 8.0
    banner_text = ""
    while time.monotonic() < deadline:
        page.wait_for_timeout(100)
        visible = page.eval_on_selector(
            "#callError",
            "el => getComputedStyle(el).display !== 'none' && el.textContent.trim()",
        )
        if visible:
            banner_text = page.eval_on_selector("#callError", "el => el.textContent.trim()")
            break

    log(f"Error banner text: {banner_text!r}")
    if not banner_text:
        fail("Error banner was never shown after invalid-number submit")
    if banner_text and "valid" not in banner_text.lower() and "phone" not in banner_text.lower():
        log("  (banner text is unexpected but error path triggered)")

    # No new card may have appeared.
    final_card_count = len(page.query_selector_all(".live-card"))
    log(
        f"After invalid submit: live-card count = {final_card_count} "
        f"(baseline {baseline_card_count})"
    )
    if final_card_count > baseline_card_count:
        fail(f"Optimistic card was leaked: {final_card_count} > {baseline_card_count}")

    # The DEPLOY AGENT button must be re-enabled (snap-back).
    deploy_text = page.eval_on_selector("#btnDeploy", "el => el.textContent.trim()")
    deploy_disabled = page.eval_on_selector("#btnDeploy", "el => el.disabled")
    log(f"DEPLOY button label = {deploy_text!r}, disabled = {deploy_disabled}")
    if deploy_text != "DEPLOY AGENT":
        fail(f"Deploy button stuck on label {deploy_text!r}")
    if deploy_disabled:
        fail("Deploy button stuck disabled after error")

    # No /ws/calls frame should advertise a new call as a result of this
    # submit (the failed submit never reaches admission).
    added_during = [f for f in ws_frames if f.get("type") == "call_added"]
    added_during_phase1 = len(added_during) - baseline_added_frames
    log(f"call_added frames received during phase 1: {added_during_phase1}")
    if added_during_phase1 > 0:
        fail(
            f"Server emitted {added_during_phase1} call_added frame(s) for an invalid-number submit"
        )

    # Close the form panel so it doesn't interfere with phase 2.
    page.evaluate(
        """() => {
            document.getElementById('newCallPanel').classList.remove('open');
        }"""
    )


def _phase2a_failed_card(page, log, fail):
    """Phase 2a: synthetic FAILED card renders, shows × dismiss, and dismisses."""
    failed_id = "e2e-failed-001"
    page.evaluate(
        """(callId) => {
            window.renderOrUpdateCard({
                call_id: callId,
                remote_number: "+10000000000",
                direction: "outbound",
                transport: "twilio",
                call_state: "failed",
                call_state_reason: "synthetic e2e failure",
                metadata: { goal: "synthetic" },
            });
        }""",
        failed_id,
    )
    page.wait_for_timeout(200)
    failed_card = page.query_selector(f"#liveCard_{failed_id}")
    if not failed_card:
        fail("Synthetic FAILED card did not render")
    else:
        state_attr = failed_card.get_attribute("data-call-state")
        log(f"FAILED card data-call-state = {state_attr!r}")
        if state_attr != "failed":
            fail(f"Expected data-call-state='failed', got {state_attr!r}")
        stripe = page.eval_on_selector(
            f"#liveCard_{failed_id}",
            "el => getComputedStyle(el).borderLeftColor",
        )
        log(f"FAILED stripe = {stripe} (expected rgb(255, 107, 53))")
        if stripe != "rgb(255, 107, 53)":
            fail(f"FAILED stripe color wrong: {stripe}")
        dismiss_btn = failed_card.query_selector(".dismiss-btn")
        if not dismiss_btn:
            fail("× dismiss button not present on FAILED card")
        else:
            log("× dismiss button found - clicking")
            dismiss_btn.click()
            page.wait_for_timeout(300)
            still = page.query_selector(f"#liveCard_{failed_id}")
            if still:
                fail("FAILED card was not removed after × click")
            else:
                log("FAILED card removed from DOM")
            still_known = page.evaluate(
                "(id) => Object.prototype.hasOwnProperty.call(window.knownCallIds || {}, id)",
                failed_id,
            )
            if still_known:
                fail("knownCallIds still has entry for dismissed call")
            else:
                log("knownCallIds correctly cleared")


def _phase2b_no_answer_card(page, log, fail):
    """Phase 2b: synthetic NO_ANSWER card renders and shows the REDIAL button."""
    na_id = "e2e-noanswer-002"
    page.evaluate(
        """(callId) => {
            window.renderOrUpdateCard({
                call_id: callId,
                remote_number: "+10000000001",
                direction: "outbound",
                transport: "twilio",
                call_state: "no_answer",
                call_state_reason: "no-answer (synthetic)",
                metadata: { goal: "synthetic redial" },
            });
        }""",
        na_id,
    )
    page.wait_for_timeout(200)
    na_card = page.query_selector(f"#liveCard_{na_id}")
    if not na_card:
        fail("Synthetic NO_ANSWER card did not render")
    else:
        state_attr = na_card.get_attribute("data-call-state")
        log(f"NO_ANSWER card data-call-state = {state_attr!r}")
        if state_attr != "no_answer":
            fail(f"Expected data-call-state='no_answer', got {state_attr!r}")
        stripe = page.eval_on_selector(
            f"#liveCard_{na_id}",
            "el => getComputedStyle(el).borderLeftColor",
        )
        log(f"NO_ANSWER stripe = {stripe} (expected rgb(255, 107, 53))")
        if stripe != "rgb(255, 107, 53)":
            fail(f"NO_ANSWER stripe color wrong: {stripe}")
        redial_btn = na_card.query_selector(".redial-btn")
        if not redial_btn:
            fail("REDIAL button not present on NO_ANSWER card")
        else:
            redial_text = redial_btn.text_content().strip()
            log(f"REDIAL button found, text = {redial_text!r}")
            if redial_text != "REDIAL":
                fail(f"Expected REDIAL label, got {redial_text!r}")
        # Clean up
        page.evaluate(
            "(id) => window.removeLiveCard && window.removeLiveCard(id)",
            na_id,
        )


def _phase2_terminal_states(page, log, fail):
    """Phase 2: DOM-level terminal-state UI exercise (renderer exposed on window)."""
    log("")
    log("=== Phase 2: DOM-level terminal-state buttons ===")
    renderer_available = page.evaluate("() => typeof window.renderOrUpdateCard === 'function'")
    log(f"window.renderOrUpdateCard available = {renderer_available}")
    if not renderer_available:
        log("(skipping phase 2 — renderer not exposed on window)")
    else:
        # --- 2a. Synthetic FAILED card -> × dismiss ---
        _phase2a_failed_card(page, log, fail)

        # --- 2b. Synthetic NO_ANSWER card -> REDIAL button ---
        _phase2b_no_answer_card(page, log, fail)


def _wrap_up(page, log, ws_frames, console_msgs, report):
    """Wrap-up: dump console messages, WS frame types, and write the report."""
    log("")
    log("=== Console messages ===")
    if console_msgs:
        for m in console_msgs:
            log("  " + m)
    else:
        log("(none)")

    log("")
    log("=== WS frame types ===")
    log(str([f.get("type") for f in ws_frames]))

    Path("/tmp/e2e_terminal_report.txt").write_text("\n".join(report))


def run() -> int:
    ws_frames: list[dict] = []
    console_msgs: list[str] = []
    report: list[str] = []
    failures: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        report.append(msg)

    def fail(msg: str) -> None:
        log("FAIL: " + msg)
        failures.append(msg)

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
            log(f"WS opened -> {ws.url}")

            def on_frame(payload):
                try:
                    data = json.loads(payload)
                except Exception:
                    return
                ws_frames.append(data)
                log(f"WS <- {data.get('type')} {data.get('state') or data.get('call_id') or ''}")

            ws.on("framereceived", on_frame)
            ws.on("close", lambda: log(f"WS closed ({ws.url})"))

        page.on("console", on_console)
        page.on("websocket", on_websocket)

        log(f"Navigating -> {CENTER_URL}")
        page.goto(CENTER_URL, wait_until="networkidle")
        page.wait_for_selector("#btnNewCall", timeout=5000)

        # Wait a beat for /ws/calls to connect + receive initial snapshot
        page.wait_for_timeout(500)

        baseline_card_count = len(page.query_selector_all(".live-card"))
        log(f"Baseline live-card count: {baseline_card_count}")
        baseline_added_frames = sum(1 for f in ws_frames if f.get("type") == "call_added")

        # ------------------------------------------------------------------
        # Phase 1: Invalid-number submit must error, NOT create a card
        # ------------------------------------------------------------------
        _phase1_invalid_number(
            page, log, fail, ws_frames, baseline_card_count, baseline_added_frames
        )

        # ------------------------------------------------------------------
        # Phase 2: DOM-level terminal-state UI exercise
        #
        # We can't easily trigger a real `failed`/`no_answer` card without a
        # real phone, but we can call the same renderer the WS path uses to
        # verify the buttons appear correctly. The renderer + handlers are
        # exposed on `window` for test access.
        # ------------------------------------------------------------------
        _phase2_terminal_states(page, log, fail)

        # ------------------------------------------------------------------
        # Wrap-up
        # ------------------------------------------------------------------
        _wrap_up(page, log, ws_frames, console_msgs, report)

        browser.close()

    if failures:
        print("")
        print("===== TEST FAILURES =====")
        for f in failures:
            print("  -", f)
        return 1
    print("")
    print("All terminal-state UX checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
