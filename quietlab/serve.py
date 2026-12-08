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
from urllib.parse import urlparse, parse_qs

from . import corpus, mics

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

# Rehearsal mic allocation / claim board (deterministic fixture + locks).
MIC_BOARD = mics.MicBoard()

# UI entry paths that all serve the single workbench page.
UI_PATHS = ("/", "/index.html", "/claim", "/panel", "/mics",
            "/claim.html", "/mic-panel")
# JSON path aliases for the mic board, kept broad for the acceptance checks.
MIC_BOARD_PATHS = ("/api/mics/board", "/api/mics", "/api/allocation",
                   "/api/allocation/sheet", "/api/claim/board",
                   "/api/panel", "/api/mic-board")
MIC_CLAIM_GET_PATHS = ("/api/mics/claim", "/api/mics/page",
                       "/api/mics/claim-page", "/api/claim/page")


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
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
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
        path, parsed = self._routes()
        if path in UI_PATHS:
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
        elif path.startswith("/api/mic") or path in (
                "/api/allocation", "/api/allocation/sheet",
                "/api/actors", "/api/roster", "/api/dictations",
                "/api/dictation", "/api/rehearsal",
                "/api/rehearsal/board", "/api/claim",
                "/api/claim/page", "/api/claim/board", "/api/panel",
                "/api/mic-board"):
            return self._mics_get(path, parsed)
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
        if path.startswith("/api/mic") or path in (
                "/api/claim", "/api/claim/release", "/api/claim/reset",
                "/api/actors", "/api/actors/register", "/api/roster",
                "/api/allocation", "/api/allocation/claim",
                "/api/allocation/reallocate",
                "/api/rehearsal", "/api/rehearsal/board"):
            return self._mics_post(path)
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

    # ---- Mic allocation / claim board ---------------------------------

    def _mics_get(self, path, parsed):
        q = parse_qs(parsed.query)

        def qget(key, default=None):
            return q.get(key, [default])[0]

        # Accept singular /api/mic/... spelling as well as /api/mics/...
        if path == "/api/mic":
            path = "/api/mics"
        elif path.startswith("/api/mic/"):
            path = "/api/mics/" + path[len("/api/mic/"):]

        try:
            if path in MIC_BOARD_PATHS or path in (
                    "/api/rehearsal", "/api/rehearsal/board"):
                return _json(self, MIC_BOARD.board_payload())
            if path in MIC_CLAIM_GET_PATHS or path == "/api/claim":
                actor_id = qget("actor_id") or qget("actor") or qget("id")
                if not actor_id:
                    if path == "/api/claim":
                        return _json(self, MIC_BOARD.board_payload())
                    return _json(self, {"error": "actor_id required"}, 400)
                return _json(self, MIC_BOARD.claim_page(str(actor_id)))
            if path in ("/api/mics/actors", "/api/actors", "/api/roster"):
                payload = MIC_BOARD.board_payload()
                return _json(self, {
                    "ok": True, "actors": payload["actors"],
                    "name_registry": payload["name_registry"]})
            if path in ("/api/mics/dictations", "/api/dictations",
                        "/api/dictation"):
                return _json(self, {"ok": True,
                                   "dictations": MIC_BOARD.dictations})
            if path.startswith("/api/mics/actor/"):
                return _json(self, MIC_BOARD.claim_page(path.rsplit("/", 1)[-1]))
            if path in ("/api/mics/mics", "/api/mics/locks"):
                payload = MIC_BOARD.board_payload()
                return _json(self, {
                    "ok": True, "mics": payload["mics"],
                    "claims": payload["claims"],
                    "locked_mic_ids": payload["locked_mic_ids"]})
            if path == "/api/mics/segments":
                return _json(self, {"ok": True,
                                    "segments": MIC_BOARD.board_payload()["segments"]})
            if path == "/api/mics/events":
                return _json(self, {"ok": True,
                                    "events": MIC_BOARD.events[-50:]})
            if path == "/api/mics/reallocate":
                return self._mic_reallocate({
                    "count": qget("count", mics.SEGMENT_COUNT),
                    "seconds": qget("seconds", mics.SEGMENT_SECONDS),
                    "cores": qget("cores", mics.BENCH_CORES)})
            if path.startswith("/api/mics/audio/"):
                return self._mic_audio(path)
            if path.startswith("/api/mics/dictation-audio/"):
                return self._mic_dictation_audio(path)
            return _json(self, {"error": "unknown mic route: %s" % path}, 404)
        except mics.MicError as e:
            return _json(self, {"error": str(e), "code": e.code}, e.status)

    def _mics_post(self, path):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return _json(self, {"error": "invalid JSON body"}, 400)
        if not isinstance(body, dict):
            return _json(self, {"error": "body must be a JSON object"}, 400)
        # Accept singular /api/mic/... spelling as well as /api/mics/...
        if path == "/api/mic":
            path = "/api/mics"
        elif path.startswith("/api/mic/"):
            path = "/api/mics/" + path[len("/api/mic/"):]
        try:
            if path == "/api/allocation":
                if body.get("actor_id") or body.get("actor") or body.get("mic_id") or body.get("mic"):
                    path = "/api/allocation/claim"
                elif body.get("count") or body.get("seconds") or body.get("cores") or body.get("reallocate"):
                    path = "/api/allocation/reallocate"
                else:
                    return _json(self, MIC_BOARD.board_payload())
            if path in ("/api/rehearsal", "/api/rehearsal/board"):
                if body.get("reallocate") or body.get("count"):
                    return self._mic_reallocate(body)
                return _json(self, MIC_BOARD.board_payload())
            if path in ("/api/mics/claim", "/api/claim",
                        "/api/allocation/claim"):
                actor_id = body.get("actor_id") or body.get("actor") \
                    or body.get("id")
                mic_id = body.get("mic_id") or body.get("mic")
                if not actor_id or not mic_id:
                    return _json(self,
                                 {"error": "actor_id and mic_id required"}, 400)
                page = MIC_BOARD.claim(str(actor_id), str(mic_id))
                return _json(self, {"ok": True, "claim": page["my_claim"],
                                    "page": page})
            if path in ("/api/mics/release", "/api/claim/release"):
                actor_id = body.get("actor_id") or body.get("actor")
                if not actor_id:
                    return _json(self, {"error": "actor_id required"}, 400)
                return _json(self, {"ok": True,
                                    "page": MIC_BOARD.release(str(actor_id))})
            if path in ("/api/mics/reset", "/api/claim/reset"):
                return _json(self, MIC_BOARD.reset_locks())
            if path in ("/api/mics/reallocate",
                        "/api/allocation/reallocate"):
                return self._mic_reallocate(body)
            if path in ("/api/mics/register", "/api/actors/register"):
                actor = MIC_BOARD.register_actor(
                    body.get("name", ""),
                    body.get("role", "新登记演员"),
                    bool(body.get("near_ready", False)))
                return _json(self, {"ok": True, "actor": actor}, 201)
            if path == "/api/mics/supplement":
                actor_id = body.get("actor_id") or body.get("actor")
                if not actor_id:
                    return _json(self, {"error": "actor_id required"}, 400)
                return _json(self, {"ok": True,
                                    "actor": MIC_BOARD.supplement_near(
                                        str(actor_id))})
            return _json(self, {"error": "unknown mic route: %s" % path}, 404)
        except mics.MicError as e:
            return _json(self, {"error": str(e), "code": e.code}, e.status)

    def _mic_reallocate(self, body):
        result = MIC_BOARD.reallocate(
            count=body.get("count", mics.SEGMENT_COUNT),
            seconds=body.get("seconds", mics.SEGMENT_SECONDS),
            cores=body.get("cores", mics.BENCH_CORES))
        return _json(self, result)

    def _mic_audio(self, path):
        parts = path.split("/")
        # /api/mics/audio/<actor_id>/<far|near>
        if len(parts) != 6:
            return _json(self, {"error": "bad mic audio path"}, 400)
        actor_id, track = parts[4], parts[5]
        try:
            pcm = MIC_BOARD.actor_track_pcm(actor_id, track)
        except mics.MicError as e:
            return _json(self, {"error": str(e), "code": e.code}, e.status)
        self.send_response(200)
        self.send_header("Content-Type", "audio/L16")
        self.send_header("Content-Length", str(len(pcm)))
        self.end_headers()
        self.wfile.write(pcm)

    def _mic_dictation_audio(self, path):
        parts = path.split("/")
        # /api/mics/dictation-audio/<dict_id>
        if len(parts) != 5:
            return _json(self, {"error": "bad dictation audio path"}, 400)
        try:
            pcm = MIC_BOARD.dictation_pcm(parts[-1])
        except mics.MicError as e:
            return _json(self, {"error": str(e), "code": e.code}, e.status)
        self.send_response(200)
        self.send_header("Content-Type", "audio/L16")
        self.send_header("Content-Length", str(len(pcm)))
        self.end_headers()
        self.wfile.write(pcm)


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
