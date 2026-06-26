"""Playwright test: verify Listen button works without Take Over.

Tests with both desktop Chromium and iPhone emulation (Chromium mobile).
No mic permissions granted — Listen should work purely passively.
"""

import sys

from playwright.sync_api import sync_playwright

GATEWAY = "https://localhost:8090"


def run_test(p, call_id, label, browser_args, context_kwargs):
    print(f"\n{'=' * 50}")
    print(f"TEST: {label}")
    print(f"{'=' * 50}")

    browser = p.chromium.launch(headless=True, args=browser_args)
    ctx = browser.new_context(**context_kwargs)
    page = ctx.new_page()

    logs = []
    page.on("console", lambda msg: logs.append(msg.text))

    url = f"{GATEWAY}/live/{call_id}"
    print(f"Opening {url}")
    page.goto(url, wait_until="networkidle")

    # Wait for WS + call_info
    page.wait_for_timeout(3000)
    btn_disabled = page.evaluate("() => document.getElementById('btnListen')?.disabled")
    if btn_disabled:
        try:
            page.wait_for_function(
                "document.getElementById('btnListen') && !document.getElementById('btnListen').disabled",
                timeout=7000,
            )
        except Exception:
            print("FAIL: Listen button never enabled")
            for line in logs[-10:]:
                print(f"  {line}")
            browser.close()
            return False
    print("Listen button enabled")

    pre_state = page.evaluate(
        "() => typeof audioCtx !== 'undefined' && audioCtx ? audioCtx.state : 'none'"
    )
    print(f"AudioContext before click: {pre_state}")

    # Use tap for mobile, click for desktop
    if context_kwargs.get("is_mobile"):
        page.tap("#btnListen")
    else:
        page.click("#btnListen")
    page.wait_for_timeout(1000)

    post_state = page.evaluate(
        "() => typeof audioCtx !== 'undefined' && audioCtx ? audioCtx.state : 'none'"
    )
    caller_gain = page.evaluate("() => callerPlayer?.gainNode?.gain.value ?? -1")
    ai_gain = page.evaluate("() => aiPlayer?.gainNode?.gain.value ?? -1")
    listening = page.evaluate("() => audioListening")
    btn_text = page.evaluate("() => document.getElementById('btnListen').textContent")

    print(f"AudioContext after click: {post_state}")
    print(f"audioListening: {listening}, button: '{btn_text}'")
    print(f"Caller gain: {caller_gain}, AI gain: {ai_gain}")

    # Wait for audio data
    page.wait_for_timeout(2000)
    caller_level = page.evaluate("() => callerPlayer ? callerPlayer.getLevel() : 0")
    ai_level = page.evaluate("() => aiPlayer ? aiPlayer.getLevel() : 0")
    print(f"Caller level: {caller_level:.4f}, AI level: {ai_level:.4f}")

    ok = True
    if post_state != "running":
        print(f"FAIL: AudioContext is '{post_state}', expected 'running'")
        ok = False
    if not listening:
        print("FAIL: audioListening is false")
        ok = False
    if btn_text != "Listening":
        print(f"FAIL: button text is '{btn_text}'")
        ok = False
    if caller_gain <= 0 and ai_gain <= 0:
        print("FAIL: both gains are 0")
        ok = False

    print(f"{'PASS' if ok else 'FAIL'}: {label}")
    browser.close()
    return ok


def main():
    call_id = sys.argv[1] if len(sys.argv) > 1 else None
    if not call_id:
        print("Usage: python test_listen_button.py <call_id>")
        return 1

    results = {}

    with sync_playwright() as p:
        iphone = p.devices["iPhone 15"]

        # Test 1: Desktop Chromium, no mic
        results["Desktop (no mic)"] = run_test(
            p,
            call_id,
            "Desktop Chromium — no mic permissions",
            browser_args=["--ignore-certificate-errors"],
            context_kwargs={"ignore_https_errors": True, "permissions": []},
        )

        # Test 2: iPhone 15 emulation via Chromium, no mic
        iphone_ctx = {**iphone, "ignore_https_errors": True, "permissions": []}
        results["iPhone 15 (no mic)"] = run_test(
            p,
            call_id,
            "iPhone 15 emulation — no mic permissions",
            browser_args=["--ignore-certificate-errors"],
            context_kwargs=iphone_ctx,
        )

        # Test 3: iPhone 15 emulation, mic granted (simulates post-takeover)
        iphone_ctx_mic = {**iphone, "ignore_https_errors": True, "permissions": ["microphone"]}
        results["iPhone 15 (mic granted)"] = run_test(
            p,
            call_id,
            "iPhone 15 emulation — mic pre-granted",
            browser_args=["--ignore-certificate-errors"],
            context_kwargs=iphone_ctx_mic,
        )

    print(f"\n{'=' * 50}")
    print("SUMMARY")
    print(f"{'=' * 50}")
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
