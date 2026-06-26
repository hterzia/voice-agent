"""µ-law (mulaw) codec helpers — thin wrappers around :mod:`audioop`.

:mod:`audioop` was removed from the standard library in Python 3.13.  Install
the ``audioop-lts`` backport (included in the ``phone`` extra) which provides
the same ``audioop`` module name — callers import this module and do not need
to guard against the missing stdlib module themselves.

All functions work with **8 kHz mono** audio as used by Twilio Media Streams.
"""

from __future__ import annotations

# On Python <3.13 this is the stdlib module.  On Python 3.13+ the stdlib module
# is gone; the audioop-lts package (phone extra) installs a replacement under
# the same name "audioop" — so either way a plain import works.
import audioop  # type: ignore[import-untyped]

import numpy as np


def ulaw_to_pcm16(data: bytes) -> np.ndarray:
    """Decode µ-law bytes to 16-bit PCM samples.

    Parameters
    ----------
    data:
        Raw µ-law encoded bytes (1 byte per sample, 8 kHz from Twilio).

    Returns
    -------
    np.ndarray
        1-D int16 array of linear PCM samples.
    """
    pcm_bytes = audioop.ulaw2lin(data, 2)
    return np.frombuffer(pcm_bytes, dtype=np.int16)


def pcm16_to_ulaw(pcm: np.ndarray) -> bytes:
    """Encode 16-bit PCM samples to µ-law bytes.

    Parameters
    ----------
    pcm:
        1-D int16 array of linear PCM samples.

    Returns
    -------
    bytes
        µ-law encoded bytes (1 byte per sample).

    Raises
    ------
    ValueError
        If *pcm* is not an integer dtype.  Passing float arrays would silently
        truncate values to near-zero (float bits reinterpreted as int16), which
        produces completely wrong output.
    """
    if not np.issubdtype(pcm.dtype, np.integer):
        raise ValueError(
            f"pcm16_to_ulaw expects an integer array (int16), got {pcm.dtype}. "
            "Convert to int16 before calling."
        )
    return audioop.lin2ulaw(pcm.astype(np.int16).tobytes(), 2)
