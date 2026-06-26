"""Test-only harness for driving the phone gateway end-to-end.

Components here are NOT imported by `src/`. They exist to drive the
production gateway (Twilio-only) from the outside — for example, by
using a rooted Android phone via ADB to dial the Twilio number and
verify the full call path.
"""
