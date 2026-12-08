"""Local web workbench for two-path quiet-speech training.

Runs a stdlib HTTP server. Training jobs execute in isolated child processes
(spawned via multiprocessing) so the two-worker topology is exactly what the
bench measures; the page polls /api/job for progress and audio playback.
"""

import argparse
import array
import json
import multiprocessing as mp
import os
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import corpus

HERE = os.path.dirname(os.path.abspath(__file__))
UI_FILE = os.path.join(os.path.dirname(HERE), "web", "index.html")

CTX = mp.get_context("spawn")
DEFAULT_CORES = "0,1"

JOBS = {}
JOBS_LOCK = threading.Lock()
# Uploaded audio, streamed back for playback. PCM only, capped per path.
SOUNDS = {}
SOUNDS_LOCK = threading.Lock()
SOUND_HZ = 16000
MAX_SAMPLES = SOUND_HZ * 600


def _core_list(spec):
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    return [int(x) for x in str(spec).split(",") if x.strip()]


def _pcm_to_float_list(pcm):
    samples = memoryview(pcm).cast("h")
    return [round(v / 32768.0, 5) for v in samples]


def _clip_payload(clip, with_pcm=False):
    row = {
        "clip_id": clip.clip_id,
        "kind": clip.kind,
        "seconds": round(clip.seconds, 2),
        "frames": len(clip.labels),
        "silent_frames": sum(clip.labels),
        "truth_silent": bool(clip.labels) and
                        sum(clip.labels) / len(clip.labels) >= 0.8,
    }
    if with_pcm:
        row["pcm"] = _pcm_to_float_list(clip.pcm)
    else:
        row["audio"] = "/api/audio/%s/%d" % (clip.path, clip.clip_id)
    return row


def _build_clips(kind, sound_id):
    """Training clips for one path: uploaded audio if given, else the corpus."""
    with SOUNDS_LOCK:
        pcm = SOUNDS[sound_id]["pcm"] if sound_id else None
    if not pcm:
        if kind == "whisper":
            return corpus.path_clips("whisper", 7, corpus.WHISPER_CLIP_SECS,
                                     101, 0)
        return corpus.path_clips("spoken", 1, corpus.SPOKEN_CLIP_SECS, 101, 7)

    window = len(pcm) // 7 if kind == "whisper" else len(pcm)
    counts = 7 if kind == "whisper" else 1
    if window <= 0:
        raise ValueError("audio too short")
    clips = []
    part = window // 200 * 200 * 2
    for i in range(counts):
        seg = pcm[i * part:(i + 1) * part]
        labels = _silence_labels(seg)
        clips.append(corpus.Clip(i, "upload", kind, seg, labels))
    return clips


def _silence_labels(pcm):
    """Frame labels from the bench's own gate: mean frame level vs. clip level."""
    samples = memoryview(pcm).cast("h")
    frame = corpus.WIN
    count = len(samples) // frame
    if not count:
        return [1]
    energies = []
    for f in range(count):
        base = f * frame
        e = 0.0
        for v in samples[base:base + frame]:
            e += v * v
        energies.append(e / frame)
    floor = min(energies)
    labels = [1 if e <= floor * 4.0 + 1.0 else 0 for e in energies]
    silent = sum(labels) / len(labels)
    if 0.10 < silent < 0.90:
        # Ambiguous uploads are labelled by energy until the clip is decisive.
        ordered = sorted(energies, key=lambda e: -e)
        top = ordered[:max(1, len(ordered) // 4)]
        thr = sum(top) / len(top) * 0.10
        labels = [1 if e <= thr else 0 for e in energies]
    return labels


def _job_main(job_id, mode, epochs, cores, sound_w, sound_s, task, out_q):
    try:
        from quietlab import corpus, model, runtime

        layout = model.Layout(7, 1)
        used = set(cores)
        spare = [c for c in os.sched_getaffinity(0) if c not in used]
        home = max(spare) if spare else cores[0]
        clips = _build_clips("whisper", sound_w) + _build_clips("spoken", sound_s)
        plan_fn = {
            "both": runtime.epoch_plans,
            "whisper": runtime.whisper_plans,
            "spoken": runtime.spoken_plans,
        }[task]
        result = runtime.train(mode, layout=layout, epochs=epochs,
                               cores=cores, sample_rss=True, home=home,
                               clips=clips, plan_fn=plan_fn)
        heldout = corpus.heldout_whisper()
        rows = runtime.heldout_eval(result["params"], result["stats"], heldout)
        payload = {
            "job_id": job_id,
            "mode": mode,
            "task": task,
            "epochs": epochs,
            "cores": list(cores),
            "params": result["params"],
            "stats": result["stats"],
            "heldout": rows,
            "train_clips": [_clip_payload(c) for c in result["clips"]],
            "heldout_clips": [_clip_payload(c, with_pcm=True) for c in heldout],
            "epochs_log": [
                {k: v for k, v in e.items() if k != "rss"}
                for e in result["epochs"]
            ],
            "rss": {
                "start": result["rss_start"],
                "end": result["rss_end"],
                "peak": result["rss_peak"],
                "by_epoch": [e["rss"] for e in result["epochs"]],
            },
            "audio_secs": result["audio_secs"],
            "wall": result["wall"],
            "throughput": result["throughput"],
            "truth_silent": sum(1 for c in heldout
                                if corpus.truth_silent(c)),
        }
        out_q.put(("ok", payload))
    except Exception:
        out_q.put(("error", traceback.format_exc()))


def _job_watch(job_id, proc, out_q):
    status, payload = out_q.get()
    with JOBS_LOCK:
        JOBS[job_id]["status"] = status
        if status == "ok":
            JOBS[job_id]["result"] = payload
        else:
            JOBS[job_id]["error"] = payload
    proc.join(timeout=30)


def start_job(mode, epochs, cores, sound_w, sound_s, task):
    job_id = uuid.uuid4().hex[:10]
    out_q = CTX.Queue()
    proc = CTX.Process(target=_job_main,
                       args=(job_id, mode, epochs, cores, sound_w, sound_s,
                             task, out_q))
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "mode": mode,
            "task": task,
            "epochs": epochs,
            "cores": list(cores),
            "status": "running",
            "result": None,
            "error": None,
            "started": time.time(),
        }
    proc.start()
    threading.Thread(target=_job_watch,
                     args=(job_id, proc, out_q), daemon=True).start()
    return job_id


def _park(cores):
    """Keep the idle server off the training cores."""
    used = set(cores)
    try:
        spare = [c for c in os.sched_getaffinity(0) if c not in used]
        if spare:
            os.sched_setaffinity(0, spare)
    except OSError:
        pass


def _json(handler, obj, code=200):
    body = json.dumps(obj).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _routes(self):
        parsed = urlparse(self.path)
        return parsed.path, parsed

    def do_GET(self):
        path, _ = self._routes()
        if path in ("/", "/index.html"):
            try:
                with open(UI_FILE, "rb") as f:
                    body = f.read()
            except OSError:
                return _json(self, {"error": "ui missing"}, 500)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path.startswith("/api/job/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                return _json(self, {"error": "unknown job"}, 404)
            return _json(self, job)
        elif path == "/api/jobs":
            with JOBS_LOCK:
                summary = [
                    {k: v for k, v in job.items() if k != "result"}
                    for job in JOBS.values()
                ]
            return _json(self, {"jobs": sorted(summary,
                                                 key=lambda j: -j["started"])
                                [:20]})
        elif path.startswith("/api/audio/"):
            return self._audio(path)
        elif path == "/api/cores":
            return _json(self, {
                "cores": len(os.sched_getaffinity(0)),
                "default": DEFAULT_CORES,
            })
        return _json(self, {"error": "not found"}, 404)

    def _audio(self, path):
        parts = path.split("/")
        if len(parts) != 5:
            return _json(self, {"error": "bad audio path"}, 400)
        _, _, origin, sound_id, index = parts
        if origin == "upload":
            with SOUNDS_LOCK:
                sound = SOUNDS.get(sound_id)
            if not sound:
                return _json(self, {"error": "unknown sound"}, 404)
            pcm = sound["pcm"]
            per = len(pcm) // 7 if sound["kind"] == "whisper" else len(pcm)
            seg = pcm[int(index) * per:(int(index) + 1) * per]
        elif origin in ("heldout", "whisper", "spoken"):
            clips = corpus.heldout_whisper() if origin == "heldout" else \
                corpus.training_clips()
            match = [c for c in clips if c.clip_id == int(index)]
            if not match:
                return _json(self, {"error": "unknown clip"}, 404)
            seg = match[0].pcm
        else:
            return _json(self, {"error": "bad audio origin"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "audio/L16")
        self.send_header("Content-Length", str(len(seg)))
        self.end_headers()
        self.wfile.write(seg)

    def do_POST(self):
        path, _ = self._routes()
        if path == "/api/start":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            mode = body.get("mode", "dual")
            epochs = int(body.get("epochs", 8))
            cores = _core_list(body.get("cores", DEFAULT_CORES))
            task = body.get("task", "both")
            if mode not in ("dual", "single"):
                return _json(self, {"error": "mode must be dual or single"}, 400)
            if task not in ("both", "whisper", "spoken"):
                return _json(self, {"error": "task must be both/whisper/spoken"},
                             400)
            if epochs < 1 or epochs > 32:
                return _json(self, {"error": "epochs out of range"}, 400)
            if len(cores) != (2 if mode == "dual" else 1):
                return _json(self, {"error": "need two cores for dual, one "
                                            "for single"}, 400)
            job_id = start_job(mode, epochs, cores, body.get("sound_w"),
                               body.get("sound_s"), task)
            return _json(self, {"job_id": job_id})
        if path == "/api/sound":
            return self._upload()
        return _json(self, {"error": "not found"}, 404)

    def _upload(self):
        """Store raw little-endian mono 16 kHz PCM as one path's audio."""
        length = int(self.headers.get("Content-Length", 0))
        kind = (self.headers.get("X-Path-Kind") or "").strip()
        if kind not in ("whisper", "spoken"):
            return _json(self, {"error": "X-Path-Kind must be whisper|spoken"},
                         400)
        if length <= 2 or length % 2:
            return _json(self, {"error": "body must be 16-bit PCM bytes"}, 400)
        pcm = self.rfile.read(length)
        if len(pcm) // 2 > MAX_SAMPLES:
            return _json(self, {"error": "audio longer than 600 s"}, 413)
        sound_id = uuid.uuid4().hex[:10]
        samples = array.array("h")
        samples.frombytes(pcm)
        labels_seconds = round(len(pcm) / 2 / SOUND_HZ, 2)
        with SOUNDS_LOCK:
            SOUNDS[sound_id] = {
                "pcm": pcm,
                "kind": kind,
                "seconds": labels_seconds,
            }
        return _json(self, {"sound_id": sound_id,
                            "seconds": labels_seconds})


def serve(port, cores):
    _park(_core_list(cores))
    print("quietlab bench on http://127.0.0.1:%d (available cores: %d, "
          "default %s)" % (port, len(os.sched_getaffinity(0)), cores))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cores", default=DEFAULT_CORES,
                    help="comma-separated core ids, first two used by default")
    args = ap.parse_args()
    serve(args.port, args.cores)


if __name__ == "__main__":
    main()
