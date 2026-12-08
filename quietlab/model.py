"""Global logistic silence classifier over per-frame acoustic features.

One shared parameter vector, one global batch per epoch. Gradients are
accumulated per clip and merged in clip-index order by the orchestrator, so the
per-clip sums are identical no matter which process computed them; dual-process
and single-process runs therefore produce the same update.
"""

import math

from .features import DIM, features_from_pcm

EPOCHS = 8
LR = 0.35
L2 = 1e-5
SEED = 20240611
PARAM_DIM = DIM + 1

# A held-out clip counts as silence when at least this share of its frames is
# predicted silent.
SILENT_FRAME_FRACTION = 0.80


class Layout:
    """Sample layout of the bench: whisper clips : spoken clips, default 7:1."""

    def __init__(self, whisper_clips=7, spoken_clips=1):
        if whisper_clips < 1 or spoken_clips < 1:
            raise ValueError("both paths need at least one clip")
        self.whisper_clips = whisper_clips
        self.spoken_clips = spoken_clips

    @property
    def clips(self):
        return self.whisper_clips + self.spoken_clips

    @property
    def ratio(self):
        return self.whisper_clips, self.spoken_clips

    def describe(self):
        return "%d:%d" % (self.whisper_clips, self.spoken_clips)


def initial_params():
    g = _splitmix(SEED)
    w = [g() * 0.02 for _ in range(DIM)]
    return w + [0.0]


def _splitmix(state):
    def nxt():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        return ((z ^ (z >> 31)) >> 11) / (1 << 53) * 2.0 - 1.0
    return nxt


def sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def clip_features(pcm, labels):
    """Feature tuples and frame labels for one clip, length-matched."""
    feats = features_from_pcm(pcm)
    n = min(len(feats), len(labels))
    return feats[:n], labels[:n]


def fit_stats(clips):
    """Global feature means and scales over every training frame.

    The parent computes this once from the full corpus and ships it to workers,
    so standardization is identical in dual and single modes.
    """
    total = 0
    sums = [0.0] * DIM
    for clip in clips:
        if clip.features is None:
            clip.load_features()
        for fx in clip.features:
            total += 1
            for i in range(DIM):
                sums[i] += fx[i]
    means = [s / total for s in sums]
    sq = [0.0] * DIM
    for clip in clips:
        for fx in clip.features:
            for i in range(DIM):
                d = fx[i] - means[i]
                sq[i] += d * d
    var = [s / total for s in sq]
    scales = [1.0 / math.sqrt(v + 1e-6) for v in var]
    return means, scales


def grad_clip(feats, labels, p, stats):
    """Summed gradient of one clip: [dw0..dw6, db]."""
    p0, p1, p2, p3, p4, p5, p6, b = p
    m0, m1, m2, m3, m4, m5, m6 = stats[0]
    s0, s1, s2, s3, s4, s5, s6 = stats[1]
    g0 = g1 = g2 = g3 = g4 = g5 = g6 = gb = 0.0
    exp = math.exp
    for fx, y in zip(feats, labels):
        n0 = (fx[0] - m0) * s0
        n1 = (fx[1] - m1) * s1
        n2 = (fx[2] - m2) * s2
        n3 = (fx[3] - m3) * s3
        n4 = (fx[4] - m4) * s4
        n5 = (fx[5] - m5) * s5
        n6 = (fx[6] - m6) * s6
        z = b + p0 * n0 + p1 * n1 + p2 * n2 + p3 * n3 \
            + p4 * n4 + p5 * n5 + p6 * n6
        if z > 30.0:
            t = 1.0 - y
        elif z < -30.0:
            t = -y
        else:
            t = 1.0 / (1.0 + exp(-z)) - y
        gb += t
        g0 += t * n0
        g1 += t * n1
        g2 += t * n2
        g3 += t * n3
        g4 += t * n4
        g5 += t * n5
        g6 += t * n6
    return [g0, g1, g2, g3, g4, g5, g6, gb]


def loss_stub(g, batch):
    """Mean gradient magnitude, kept small for per-epoch progress display."""
    return sum(abs(x) for x in g) / batch


def step(p, g, batch):
    """One global-batch update."""
    scale = 1.0 / batch
    return [p[i] - LR * (g[i] * scale + L2 * p[i]) for i in range(PARAM_DIM)]


def score_frames(feats, p, stats):
    """Silent probability per frame."""
    p0, p1, p2, p3, p4, p5, p6, b = p
    m0, m1, m2, m3, m4, m5, m6 = stats[0]
    s0, s1, s2, s3, s4, s5, s6 = stats[1]
    out = []
    for fx in feats:
        z = b + p0 * (fx[0] - m0) * s0 + p1 * (fx[1] - m1) * s1 \
            + p2 * (fx[2] - m2) * s2 + p3 * (fx[3] - m3) * s3 \
            + p4 * (fx[4] - m4) * s4 + p5 * (fx[5] - m5) * s5 \
            + p6 * (fx[6] - m6) * s6
        out.append(sigmoid(z))
    return out


def evaluate(heldout, p, stats):
    """Per-clip mean output, silent frame share and verdict."""
    rows = []
    for clip in heldout:
        probs = score_frames(clip.features, p, stats)
        silent_share = sum(1 for q in probs if q >= 0.5) / len(probs) if probs else 1.0
        rows.append({
            "clip_id": clip.clip_id,
            "output": sum(probs) / len(probs) if probs else 1.0,
            "silent_frame_share": silent_share,
            "verdict_silent": silent_share >= SILENT_FRAME_FRACTION,
        })
    return rows
