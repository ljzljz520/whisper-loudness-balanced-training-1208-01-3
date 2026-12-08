"""Training runtime: two-process (one per path) and single-seat modes.

Both modes compute the same per-clip gradient sums with the same code, then the
aggregator sums clip sums in ascending clip-id order and divides by the global
batch size. Dual-process therefore matches single-process arithmetic exactly.
"""

import multiprocessing as mp
import os
import time

from . import corpus, model
from .features import features_from_pcm

CTX = mp.get_context("spawn")


def pin_core(core):
    os.sched_setaffinity(0, {core})


def _clip_sums(clips, plan, p, stats):
    """Per-clip gradient sums for a plan of (clip_id, start_frame, n_frames)."""
    by_id = {c.clip_id: c for c in clips}
    out = []
    for clip_id, start, n in plan:
        clip = by_id[clip_id]
        pcm = clip.pcm[start * 800:(start + n) * 800]
        feats = features_from_pcm(pcm)
        labels = clip.labels[start:start + len(feats)]
        dw = model.grad_clip(feats, labels, p, stats)
        out.append((clip_id, dw, len(feats)))
    return out


def _worker_main(core, clips, task_q, result_q, ready_q):
    pin_core(core)
    ready_q.put(os.getpid())
    while True:
        msg = task_q.get()
        if msg is None:
            return
        _epoch, p, plan, stats = msg
        t0 = time.perf_counter()
        sums = _clip_sums(clips, plan, p, stats)
        result_q.put((sums, time.perf_counter() - t0))


def _merge(sums):
    """Sum clip sums in ascending clip-id order."""
    g = [0.0] * model.PARAM_DIM
    batch = 0
    for clip_id, dw, count in sorted(sums, key=lambda r: r[0]):
        for i in range(model.PARAM_DIM):
            g[i] += dw[i]
        batch += count
    return g, batch


def epoch_plans(clips, layout, epoch, whisper_clips, spoken_clips):
    """Balanced per-stream frame budget for one global batch."""
    spoken_frames = spoken_clips[0].frames
    k = epoch % layout.whisper_clips
    w = whisper_clips[k]
    n = min(spoken_frames, w.frames)
    wplan = [(w.clip_id, 0, n)]
    splan = [(spoken_clips[0].clip_id, 0, n)]
    return wplan, splan


class DualRunner:
    def __init__(self, clips, layout, cores=(0, 1), home=None, plan_fn=None):
        self.whisper = [c for c in clips if c.kind == "whisper"]
        self.spoken = [c for c in clips if c.kind == "spoken"]
        self.layout = layout
        self.plan_fn = plan_fn or epoch_plans
        if home is not None:
            pin_core(home)
        self.tq = [CTX.Queue(), CTX.Queue()]
        self.rq = [CTX.Queue(), CTX.Queue()]
        self.rq[0], _ = self.rq
        ready = CTX.Queue()
        self.procs = [
            CTX.Process(target=_worker_main,
                        args=(cores[0], self.whisper, self.tq[0], self.rq[0], ready)),
            CTX.Process(target=_worker_main,
                        args=(cores[1], self.spoken, self.tq[1], self.rq[1], ready)),
        ]
        for proc in self.procs:
            proc.start()
        for _ in self.procs:
            ready.get(timeout=120)

    def step(self, epoch, p, stats):
        wplan, splan = self.plan_fn(None, self.layout, epoch,
                                    self.whisper, self.spoken)
        self.tq[0].put((epoch, p, wplan, stats))
        self.tq[1].put((epoch, p, splan, stats))
        sums = []
        for q in self.rq:
            part, _elapsed = q.get()
            sums.extend(part)
        return _merge(sums)

    def close(self):
        for proc, q in zip(self.procs, self.tq):
            q.put(None)
        for proc in self.procs:
            proc.join(timeout=30)

    def pids(self):
        return [proc.pid for proc in self.procs]


class SingleRunner:
    def __init__(self, clips, layout, core=0, plan_fn=None):
        pin_core(core)
        self.whisper = [c for c in clips if c.kind == "whisper"]
        self.spoken = [c for c in clips if c.kind == "spoken"]
        self.layout = layout
        self.plan_fn = plan_fn or epoch_plans

    def step(self, epoch, p, stats):
        wplan, splan = self.plan_fn(None, self.layout, epoch,
                                    self.whisper, self.spoken)
        sums = _clip_sums(self.whisper, wplan, p, stats)
        sums += _clip_sums(self.spoken, splan, p, stats)
        return _merge(sums)

    def close(self):
        pass

    def pids(self):
        return []


def both_plans(layout, epoch, whisper_clips, spoken_clips):
    """Single-seat trial step: the full 7:1 global batch across both paths."""
    total = min(c.frames for c in whisper_clips)
    wplan = [(c.clip_id, 0, total) for c in whisper_clips]
    splan = [(spoken_clips[0].clip_id, 0, total)]
    return wplan, splan


def whisper_plans(layout, epoch, whisper_clips, spoken_clips):
    """Whisper-only training: the rotated subset, one balanced clip per epoch."""
    k = epoch % len(whisper_clips)
    w = whisper_clips[k]
    return [(w.clip_id, 0, w.frames)], []


def spoken_plans(layout, epoch, whisper_clips, spoken_clips):
    """Spoken-only training: its one clip, frame-matched to the whisper clips."""
    n = min(c.frames for c in whisper_clips)
    return [], [(spoken_clips[0].clip_id, 0, n)]


def _default_home(cores, mode):
    """A core outside the worker set for the orchestrator, else the seat core."""
    if mode != "dual":
        return cores[0]
    used = set(cores[:2])
    spare = [c for c in os.sched_getaffinity(0) if c not in used]
    return max(spare) if spare else cores[0]


def train(mode, layout=None, whisper_secs=corpus.WHISPER_CLIP_SECS,
          spoken_secs=corpus.SPOKEN_CLIP_SECS, epochs=model.EPOCHS,
          cores=(0, 1), sample_rss=False, home=None, clips=None, plan_fn=None):
    layout = layout or model.Layout()
    clips = clips if clips is not None else \
        corpus.training_clips(layout, whisper_secs, spoken_secs)
    whisper_clips = [c for c in clips if c.kind == "whisper"]
    spoken_clips = [c for c in clips if c.kind == "spoken"]

    home = _default_home(cores, mode) if home is None else home
    plan_fn = plan_fn or epoch_plans
    runner = DualRunner(clips, layout, cores, home, plan_fn) if mode == "dual" \
        else SingleRunner(clips, layout, cores[0], plan_fn)
    for clip in clips:
        if clip.features is None:
            clip.load_features()
    stats = model.fit_stats(clips)
    p = model.initial_params()
    events = []
    audio_frames = 0
    rss0 = rss_total(runner.pids()) if sample_rss else None
    t0 = time.perf_counter()
    for epoch in range(epochs):
        et0 = time.perf_counter()
        g, batch = runner.step(epoch, p, stats)
        p = model.step(p, g, batch)
        audio_frames += batch
        events.append({
            "loss": model.loss_stub(g, batch),
            "epoch": epoch,
            "global_batch": batch,
            "wall": time.perf_counter() - et0,
            "whisper_clip": epoch % layout.whisper_clips,
            "rss": rss_total(runner.pids()) if sample_rss else None,
        })
    wall = time.perf_counter() - t0
    rss1 = rss_total(runner.pids()) if sample_rss else None
    runner.close()
    audio_secs = audio_frames * 0.025
    return {
        "mode": mode,
        "params": p,
        "stats": stats,
        "epochs": events,
        "wall": wall,
        "audio_secs": audio_secs,
        "throughput": audio_secs / wall,
        "rss_start": rss0,
        "rss_end": rss1,
        "rss_peak": max([e["rss"] for e in events if e["rss"]] + [rss1 or 0]),
        "clips": clips,
        "layout": layout,
        "stats_paths": {
            "whisper": sum(c.frames for c in clips if c.kind == "whisper"),
            "spoken": sum(c.frames for c in clips if c.kind == "spoken"),
        },
    }


def rss_bytes(pid=None):
    pid = pid or os.getpid()
    try:
        with open("/proc/%d/statm" % pid) as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


def rss_total(extra_pids=()):
    return rss_bytes() + sum(rss_bytes(pid) for pid in extra_pids)


def heldout_eval(p, stats, clips=None):
    clips = clips if clips is not None else corpus.heldout_whisper()
    for clip in clips:
        if clip.features is None:
            clip.load_features()
    return model.evaluate(clips, p, stats)


def compare_outputs(rows_a, rows_b):
    diffs = [abs(a["output"] - b["output"]) for a, b in zip(rows_a, rows_b)]
    silent_a = sum(1 for r in rows_a if r["verdict_silent"])
    silent_b = sum(1 for r in rows_b if r["verdict_silent"])
    return {
        "max_output_diff": max(diffs) if diffs else 0.0,
        "silent_count_dual": silent_a,
        "silent_count_single": silent_b,
        "same_silent_count": silent_a == silent_b,
        "same_silent_clips": sorted(
            r["clip_id"] for r in rows_a if r["verdict_silent"]) ==
            sorted(r["clip_id"] for r in rows_b if r["verdict_silent"]),
    }
