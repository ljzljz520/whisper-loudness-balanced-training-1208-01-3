"""Deterministic 16 kHz corpora for the quiet-speech bench.

The bench ships a synthesized sample set so that every run on this machine
starts from the same initial values, the same global batch and the same 24
held-out whisper clips. Whisper bursts are breathy and quiet; spoken bursts are
louder and voiced; gaps are room tone. Ground-truth frame labels come from the
segment plan, not from a post-hoc detector.
"""

import array
import audioop
import math
import random

from . import model
from .features import SR, WIN, HOP

FRAME_BYTES = WIN * 2
SEG_MULTIPLE = 200          # segment lengths snap to the feature hop
WHISPER_CLIP_SECS = 30
SPOKEN_CLIP_SECS = 30
HELDOUT_SECS = 1.0
HELDOUT_COUNT = 24

_NOISE_T = None
_TONE_T = None


def _templates():
    global _NOISE_T, _TONE_T
    if _NOISE_T is not None:
        return _NOISE_T, _TONE_T
    rng = random.Random(7717)
    noise = [int(rng.gauss(0.0, 7600.0)) for _ in range(SR)]
    tone = []
    for i in range(SR):
        t = i / SR
        tone.append(int(12000.0 * (0.55 * math.sin(2 * math.pi * 118 * t)
                                   + 0.28 * math.sin(2 * math.pi * 236 * t)
                                   + 0.12 * math.sin(2 * math.pi * 354 * t))))
    _NOISE_T = array.array("h", noise).tobytes()
    _TONE_T = array.array("h", tone).tobytes()
    return _NOISE_T, _TONE_T


def _slice(tmpl, nsamples, rng):
    """Up to one template period, started at a random offset, looping if short."""
    nsamples = int(nsamples)
    if len(tmpl) // 2 >= nsamples:
        off = (rng.randrange(SR) % (SR - nsamples + 1)) * 2
        return tmpl[off:off + nsamples * 2]
    off = rng.randrange(SR) % SR
    rolled = tmpl[off * 2:] + tmpl[:off * 2]
    span = len(rolled) // 2
    reps = (nsamples + span - 1) // span
    return (rolled * reps)[:nsamples * 2]


def _plan_whisper(rng, seconds):
    """Quiet breathy bursts with frequent pauses: many short utterances."""
    segs = []
    remaining = seconds * SR
    gap = rng.uniform(0.25, 0.55)
    while remaining > 0:
        g = int(round(gap * SR / SEG_MULTIPLE)) * SEG_MULTIPLE
        g = min(g, remaining)
        segs.append((g, 0.0, True))
        remaining -= g
        if remaining <= 0:
            break
        burst = int(round(rng.uniform(0.16, 0.42) * SR / SEG_MULTIPLE)) * SEG_MULTIPLE
        burst = min(burst, remaining)
        gain = rng.uniform(0.045, 0.085)
        segs.append((burst, gain, False))
        remaining -= burst
        gap = rng.uniform(0.30, 1.05)
    return segs


def _plan_spoken(rng, seconds):
    """Louder voiced runs, fewer and shorter pauses."""
    segs = []
    remaining = seconds * SR
    gap = rng.uniform(0.20, 0.40)
    while remaining > 0:
        g = int(round(gap * SR / SEG_MULTIPLE)) * SEG_MULTIPLE
        g = min(g, remaining)
        segs.append((g, 0.0, True))
        remaining -= g
        if remaining <= 0:
            break
        burst = int(round(rng.uniform(0.7, 1.4) * SR / SEG_MULTIPLE)) * SEG_MULTIPLE
        burst = min(burst, remaining)
        gain = rng.uniform(0.15, 0.23)
        segs.append((burst, gain, False))
        remaining -= burst
        gap = rng.uniform(0.15, 0.45)
    return segs


def _render(segs, kind, rng):
    noise, tone = _templates()
    whisper_gain, spoken_gain = 0.0014, 0.0016
    chunks = []
    for nsamples, gain, silent in segs:
        if silent:
            src = _slice(noise, nsamples, rng)
            g = whisper_gain if kind == "whisper" else spoken_gain
            chunks.append(audioop.mul(src, 2, g))
        elif kind == "whisper":
            src = _slice(noise, nsamples, rng)
            chunks.append(audioop.mul(src, 2, gain))
        else:
            src = audioop.add(_slice(noise, nsamples, rng),
                              audioop.mul(_slice(tone, nsamples, rng), 2, 0.62), 2)
            chunks.append(audioop.mul(src, 2, gain))
    return b"".join(chunks)


def _frame_labels(segs, nsamples_total):
    """1 = silent frame. Frames are the same non-overlapping windows used for features."""
    silent_spans = []
    pos = 0
    for n, _gain, silent in segs:
        if silent:
            silent_spans.append((pos, pos + n))
        pos += n
    labels = []
    for start in range(0, nsamples_total // WIN * WIN, WIN):
        centre = start + WIN // 2
        lab = 0
        for a, b in silent_spans:
            if a <= centre < b:
                lab = 1
                break
        labels.append(lab)
    return labels


def _make_clip(rng, kind, seconds, clip_id, path, allow_silent=False):
    n = int(seconds * SR // SEG_MULTIPLE) * SEG_MULTIPLE
    if allow_silent:
        segs = [(n, 0.0, True)]
    elif path == "heldout":
        segs = [(n, rng.uniform(0.050, 0.080), False)]
    elif kind == "whisper":
        segs = _plan_whisper(rng, seconds)
    else:
        segs = _plan_spoken(rng, seconds)
    pcm = _render(segs, kind, rng)
    n = len(pcm) // 2
    labels = _frame_labels(segs, n)
    return Clip(clip_id, path, kind, pcm, labels)


class Clip:
    __slots__ = ("clip_id", "path", "kind", "pcm", "labels", "features")

    def __init__(self, clip_id, path, kind, pcm, labels):
        self.clip_id = clip_id
        self.path = path
        self.kind = kind
        self.pcm = pcm
        self.labels = labels
        self.features = None

    @property
    def seconds(self):
        return len(self.pcm) / 2.0 / SR

    @property
    def frames(self):
        return len(self.labels)

    def load_features(self):
        self.features, _ = model.clip_features(self.pcm, self.labels)
        return self.features


_PATH_SEED_SALT = {"whisper": 0, "spoken": 7}


def path_clips(kind, count, seconds, seed, first_id):
    """Clips for one path only. Same seed reproduces the same audio anywhere."""
    rng = random.Random(seed * 1009 + _PATH_SEED_SALT[kind])
    clips = []
    for i in range(count):
        clips.append(_make_clip(rng, kind, seconds, first_id + i, kind))
    return clips


def training_clips(layout=None, whisper_secs=WHISPER_CLIP_SECS,
                   spoken_secs=SPOKEN_CLIP_SECS, seed=101):
    """Whisper clips then spoken clips, ids in global order."""
    layout = layout or model.Layout()
    clips = path_clips("whisper", layout.whisper_clips, whisper_secs, seed, 0)
    clips += path_clips("spoken", layout.spoken_clips, spoken_secs, seed,
                        layout.whisper_clips)
    return clips


def heldout_whisper(count=HELDOUT_COUNT, seed=90210):
    """Blind whisper clips, odd indices pure room tone, even indices a full burst."""
    rng = random.Random(seed)
    clips = []
    for i in range(count):
        silent = (i % 2 == 1)
        clips.append(_make_clip(rng, "whisper", HELDOUT_SECS, i, "heldout",
                                allow_silent=silent))
    return clips


def truth_silent(clip):
    share = sum(clip.labels) / len(clip.labels) if clip.labels else 1.0
    return share >= model.SILENT_FRAME_FRACTION
