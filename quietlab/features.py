"""Per-frame acoustic features, pure stdlib.

A frame is 400 samples of 16-bit PCM at 16 kHz (25 ms). Features are computed
exactly the same way for training and scoring, and the arithmetic is written so
the result is bit-identical no matter which process computes it.
"""

import audioop
import array
import math

SR = 16000
WIN = 400
HOP = 200

# Goertzel bands, evaluated on 2:1 decimated frames (effective SR 8000).
BANDS = (200, 600, 1400, 2600)
_BAND_COEF = tuple(2.0 * math.cos(2.0 * math.pi * f / (SR // 2)) for f in BANDS)

FEATURE_NAMES = ("logrms", "peak", "zcr", "band0", "band1", "band2", "band3")
DIM = len(FEATURE_NAMES)

FLOOR = 1e-6
_EMPH = 0.97


def _decimated(frame):
    return [float(frame[i]) for i in range(0, WIN, 2)]


def analyze_frame(frame):
    """Return feature tuple for one 400-sample int16 frame."""
    raw = array.array("h", frame).tobytes()
    rms = audioop.rms(raw, 2)
    peak = audioop.max(raw, 2)
    zc = audioop.cross(raw, 2)

    c0, c1, c2, c3 = _BAND_COEF
    a0 = a1 = a2 = a3 = 0.0
    b0 = b1 = b2 = b3 = 0.0
    prev = 0.0
    d = 0.0
    for v in _decimated(frame):
        x = v - _EMPH * prev
        prev = v
        d = d + x * x
        a0 = c0 * a0 - b0 + x; b0 = a0
        a1 = c1 * a1 - b1 + x; b1 = a1
        a2 = c2 * a2 - b2 + x; b2 = a2
        a3 = c3 * a3 - b3 + x; b3 = a3

    energy = d + 1.0
    bands = (math.log(a0 * a0 + b0 * b0 + FLOOR),
             math.log(a1 * a1 + b1 * b1 + FLOOR),
             math.log(a2 * a2 + b2 * b2 + FLOOR),
             math.log(a3 * a3 + b3 * b3 + FLOOR))
    return (math.log(rms + 1.0), peak / 32768.0, zc / (WIN - 1), *bands)


def features_from_pcm(stream):
    """Feature tuples for every full frame in a 16-bit PCM byte stream."""
    full = len(stream) // (WIN * 2)
    out = []
    for i in range(full):
        off = i * WIN * 2
        frame = array.array("h")
        frame.frombytes(stream[off:off + WIN * 2])
        out.append(analyze_frame(frame))
    return out

