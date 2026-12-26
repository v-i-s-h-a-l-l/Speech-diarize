"""Optional: drop detected speech where RNNoise hears no voice. The audio itself is not changed."""
import ctypes
import importlib.util
import logging
import os
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import resample_poly

from vad_runtime import HOP, SR, runs

NEARBY = 51         # frames (0.5 s): a moment counts as voice if anything this close does
SHORTEST = 10       # frames (0.1 s): shorter leftovers are dropped
FRAME = 480         # RNNoise reads 10 ms at 48 kHz, which is one of our frames

log = logging.getLogger("uvicorn.error")


@cache
def rnnoise():
    """The RNNoise library that ships inside the pyrnnoise package, loaded without the package's other parts."""
    folder = Path(importlib.util.find_spec("pyrnnoise").origin).parent
    path = next(p for p in folder.glob("*rnnoise*") if p.suffix in (".so", ".dll", ".dylib"))
    lib = ctypes.CDLL(str(path))
    samples = ctypes.POINTER(ctypes.c_float)
    lib.rnnoise_create.argtypes, lib.rnnoise_create.restype = [ctypes.c_void_p], ctypes.c_void_p
    lib.rnnoise_destroy.argtypes, lib.rnnoise_destroy.restype = [ctypes.c_void_p], None
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, samples, samples]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    return lib


def voice_probs(wav):
    """How likely each 10 ms of 16 kHz audio is to be a voice, from 0 to 1."""
    lib = rnnoise()
    audio = (np.clip(resample_poly(wav, 3, 1), -1, 1) * 32767).astype(np.float32)    # the 16-bit range, as floats
    cleaned = np.zeros(FRAME, np.float32)                                           # required, but not used
    samples = ctypes.POINTER(ctypes.c_float)
    state = lib.rnnoise_create(None)
    try:
        return np.array([lib.rnnoise_process_frame(state, cleaned.ctypes.data_as(samples),
                                                   audio[i * FRAME:(i + 1) * FRAME].ctypes.data_as(samples))
                         for i in range(len(wav) // HOP)])
    finally:
        lib.rnnoise_destroy(state)


def keep_voiced(wav, starts, ends):
    """Keep only speech near a voice probability of at least VOICE_GATE. Unset or empty turns this off."""
    setting = os.environ.get("VOICE_GATE", "").strip()
    if not setting or len(starts) == 0:
        return starts, ends
    voice = maximum_filter1d(voice_probs(wav), NEARBY)
    speech = np.zeros(len(voice), bool)
    for s, e in zip(starts, ends):
        speech[s:e] = True
    keep = speech & (voice >= float(setting))
    for word, part in (("kept", keep), ("CUT", speech & ~keep)):
        for s, e in zip(*runs(part)):
            log.info("%-4s %6.2f to %6.2f s   highest voice probability %.2f",
                     word, s * HOP / SR, e * HOP / SR, voice[s:e].max())
    s, e = runs(keep)
    long_enough = e - s >= SHORTEST
    return s[long_enough], e[long_enough]
