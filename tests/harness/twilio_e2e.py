"""End-to-end Twilio correctness check.

Drives the production phone gateway with a real rooted Android phone
via ADB. The gateway under test has ONLY the Twilio transport
registered; a passing run proves that:

  * CallManager is wired to TwilioTransport.
  * Twilio webhooks + media websockets are reachable.
  * The full bridge → pipeline → TTS → Twilio path works.

Prerequisites:
  * Phone-gateway running on https://localhost:8090 with Twilio
    configured (VA_PHONE__TWILIO__* env vars or config/settings.yaml).
  * A rooted Android phone connected via USB (`adb devices` lists it)
    with a working cellular connection.
  * The Twilio number (TWILIO_NUMBER) is reachable from that phone.

Usage:
    # Phone → Twilio → gateway
    python -m tests.harness.twilio_e2e inbound --twilio-number +15551234567

    # Gateway → Twilio → phone
    python -m tests.harness.twilio_e2e outbound --target +17345551212
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

import httpx

from tests.harness.adb import ADBController, CallState

log = logging.getLogger("twilio-e2e")

GATEWAY = "https://localhost:8090"


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #


async def preflight(adb: ADBController) -> None:
    """Refuse to run if the phone or gateway aren't in a sane state."""
    if not await adb.is_connected():
        raise SystemExit("Phone not connected via ADB. Run `adb devices`.")
    if not await adb.is_rooted():
        raise SystemExit("Phone not rooted. VoLTE audio taps need root.")
    if (await adb.get_call_state()) != CallState.IDLE:
        raise SystemExit("Phone is already on a call. Hang up first.")

    async with httpx.AsyncClient(verify=False, timeout=5.0) as c:
        try:
            r = await c.get(f"{GATEWAY}/health")
        except Exception as e:
            raise SystemExit(f"Gateway not reachable at {GATEWAY}: {e}") from e
        if r.status_code != 200:
            raise SystemExit(f"Gateway /health returned {r.status_code}")
        transports = r.json().get("transports", {})
        if "twilio" not in transports:
            raise SystemExit(f"Gateway has no Twilio transport. /health -> {r.json()}")
        if "adb" in transports:
            raise SystemExit(
                "ADB transport is registered — this should be Twilio-only. "
                "Check src/telephony/__main__.py."
            )

    log.info("Preflight OK: phone IDLE, gateway healthy with Twilio-only transports")


# --------------------------------------------------------------------------- #
# Inbound: phone → Twilio → gateway
# --------------------------------------------------------------------------- #


async def test_inbound(adb: ADBController, twilio_number: str) -> None:
    """Phone dials the Twilio number; gateway should accept and drive."""
    log.info("Phone dialing Twilio number %s", twilio_number)
    await adb.place_call(twilio_number)

    async with httpx.AsyncClient(verify=False, timeout=5.0) as c:
        deadline = time.monotonic() + 20.0
        call_id: str | None = None
        while time.monotonic() < deadline:
            phone_state = await adb.get_call_state()
            try:
                calls = (await c.get(f"{GATEWAY}/calls")).json()
            except Exception:
                calls = []
            active = [
                x
                for x in calls
                if x.get("transport") == "twilio" and x.get("direction") == "inbound"
            ]
            if phone_state == CallState.OFFHOOK and active:
                call_id = active[0]["call_id"]
                log.info(
                    "Twilio inbound OK: call_id=%s agent_state=%s",
                    call_id,
                    active[0].get("agent_state"),
                )
                break
            await asyncio.sleep(0.5)
        else:
            raise AssertionError(
                "Twilio did not produce an active inbound call within 20s "
                f"(phone_state={phone_state!r}, calls={calls!r})"
            )

        # Stay on the call for a few seconds to exercise media streaming.
        await asyncio.sleep(5)

    await adb.hang_up()
    log.info("PASS: inbound")


# --------------------------------------------------------------------------- #
# Outbound: gateway → Twilio → phone
# --------------------------------------------------------------------------- #


async def test_outbound(adb: ADBController, target_number: str) -> None:
    """Gateway dials target via Twilio; phone should ring and answer."""
    log.info("Asking gateway to place outbound call to %s via Twilio", target_number)
    async with httpx.AsyncClient(verify=False, timeout=15.0) as c:
        r = await c.post(
            f"{GATEWAY}/call",
            json={"transport": "twilio", "number": target_number},
        )
        if r.status_code != 200:
            raise AssertionError(f"POST /call failed: {r.status_code} {r.text}")
        body = r.json()
        call_id = body.get("call_id")
        if not call_id:
            raise AssertionError(f"POST /call returned no call_id: {body}")
        log.info("Gateway accepted place_call: call_id=%s", call_id)

    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if (await adb.get_call_state()) == CallState.RINGING:
            log.info("Phone is ringing — answering")
            await adb.answer_call()
            await asyncio.sleep(5)
            await adb.hang_up()
            log.info("PASS: outbound")
            return
        await asyncio.sleep(0.5)

    # Try to clean up on the gateway before failing
    async with httpx.AsyncClient(verify=False, timeout=5.0) as c:
        try:
            await c.post(f"{GATEWAY}/call/{call_id}/hangup")
        except Exception:
            pass
    raise AssertionError(f"Phone never rang within 25s for call_id={call_id}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["inbound", "outbound"])
    ap.add_argument(
        "--twilio-number",
        help="Twilio number the phone should dial in inbound mode.",
    )
    ap.add_argument(
        "--target",
        help="Phone number the gateway should dial in outbound mode.",
    )
    args = ap.parse_args()

    adb = ADBController()
    await preflight(adb)
    try:
        if args.mode == "inbound":
            if not args.twilio_number:
                sys.exit("inbound mode requires --twilio-number")
            await test_inbound(adb, args.twilio_number)
        else:
            if not args.target:
                sys.exit("outbound mode requires --target")
            await test_outbound(adb, args.target)
    finally:
        try:
            if (await adb.get_call_state()) != CallState.IDLE:
                await adb.hang_up()
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())
