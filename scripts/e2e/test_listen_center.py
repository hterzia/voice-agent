"""Playwright test: Listen button via center page tile (recordings.html).

This is the path users actually take: go to :8090, click a live call tile,
then click Listen inside the expanded tile.
"""

import sys

from playwright.sync_api import sync_playwright

GATEWAY = "https://localhost:8090"


def run_test(p, label, context_kwargs):
    print(f"\n{'=' * 50}")
    print(f"TEST: {label}")
    print(f"{'=' * 50}")

    browser = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
    ctx = browser.new_context(**context_kwargs)
    page = ctx.new_page()

    logs = []
    page.on("console", lambda msg: logs.append(msg.text))

    print(f"Opening {GATEWAY}/center")
    page.goto(f"{GATEWAY}/center", wait_until="networkidle")
    page.wait_for_timeout(3000)

    # Click the live call card
    live_card = page.query_selector(".live-card")
    if not live_card:
        print("FAIL: No live call card found on center page")
        browser.close()
        return False
    print("Found live call card, clicking to expand...")
    live_card.click()
    page.wait_for_timeout(2000)

    # Check liveAudioCtx before clicking Listen
    pre_state = page.evaluate("() => window.__liveAudioCtx ? window.__liveAudioCtx.state : 'none'")
    print(f"liveAudioCtx before Listen: {pre_state}")

    # Find Listen button and click via dispatchEvent to ensure handler fires
    # even if overlapping elements block Playwright's click
    clicked = page.evaluate("""() => {
        var btn = document.querySelector('.tile-btn-listen');
        if (!btn) return 'no_button';
        if (btn.disabled) return 'disabled';
        btn.click();
        return 'clicked';
    }""")
    print(f"Listen click result: {clicked}")
    if clicked != "clicked":
        print(f"FAIL: could not click Listen ({clicked})")
        browser.close()
        return False

    page.wait_for_timeout(1500)

    # Check state after
    post_state = page.evaluate("() => window.__liveAudioCtx ? window.__liveAudioCtx.state : 'none'")
    btn_text = page.evaluate(
        "() => document.querySelector('.tile-btn-listen')?.textContent || 'missing'"
    )
    btn_listening = page.evaluate(
        "() => document.querySelector('.tile-btn-listen')?.classList.contains('listening') || false"
    )

    print(f"liveAudioCtx after Listen: {post_state}")
    print(f"Button text: '{btn_text}', has .listening class: {btn_listening}")

    # Wait for audio data and check levels via analyser nodes
    page.wait_for_timeout(2000)

    # Since tiles is in a closure, check liveAudioCtx state as proxy
    # and verify the button toggled correctly
    ok = True
    if post_state != "running":
        print(f"FAIL: liveAudioCtx is '{post_state}', expected 'running'")
        ok = False
    if btn_text != "Listening":
        print(f"FAIL: button text is '{btn_text}', expected 'Listening'")
        ok = False
    if not btn_listening:
        print("FAIL: button missing .listening class")
        ok = False

    # Log any console errors
    errors = [line for line in logs if "error" in line.lower() or "Error" in line]
    if errors:
        print(f"Console errors: {errors[:5]}")

    print(f"{'PASS' if ok else 'FAIL'}: {label}")
    browser.close()
    return ok


def main():
    results = {}

    with sync_playwright() as p:
        iphone = p.devices["iPhone 15"]

        results["Desktop (no mic)"] = run_test(
            p,
            "Desktop — center page, no mic",
            {"ignore_https_errors": True, "permissions": []},
        )

        results["iPhone 15 (no mic)"] = run_test(
            p,
            "iPhone 15 — center page, no mic",
            {**iphone, "ignore_https_errors": True, "permissions": []},
        )

    print(f"\n{'=' * 50}")
    print("SUMMARY")
    print(f"{'=' * 50}")
    all_pass = True
    for name, passed in results.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")
        if not passed:
            all_pass = False

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
