"""Rehearsal mic allocation and claim board.

The rehearsal staff use the whisper-style (far-mic, quiet) and loud
(near-mic, close) recordings to decide who needs a near talking microphone.
One deterministic rehearsal session carries a roster where actors sharing a
name are still registered under distinct actor ids. Twenty-four independent
dictations give, per actor, the words the far mic missed; ranking by that
count assigns the six near microphones to the neediest actors.

A 300x3-second segment corpus is scored in parallel (four workers) when the
quota sheet is rearranged. Claim locks are enforced inside the board: once a
mic is locked to one actor it is filtered out of every other actor's claim
page, both in the payload and in the UI.
"""

import audioop
import multiprocessing as mp
import random
import threading
import time

from . import corpus, features

REHEARSAL_ID = "RH-2026-0314-01"
REHEARSAL_TITLE = "话剧《夜航》第三次联排 · 远麦/近麦双轨"
REHEARSAL_DATE = "2026-03-14"

DICTATION_COUNT = 24
MIC_COUNT = 6
SEGMENT_COUNT = 300
SEGMENT_SECONDS = 3
BENCH_CORES = 4
BUDGET_SECONDS = 5.0

MIC_ID_PREFIX = "NM"
SEED = 20261208

NEAR_READY = "ready"
NEAR_MISSING = "missing"
NEAR_LABEL = {NEAR_READY: "近麦录音已登记", NEAR_MISSING: "待补"}
STATUS_LABEL = {
    NEAR_READY: "录音齐备",
    NEAR_MISSING: "待补近麦录音",
}

# actor_id, display name, role, far-mic miss propensity, near recording present
ROSTER_SPEC = [
    ("A01", "林晓", "女主角 · 苏晚", 0.42, True),
    ("A02", "陈默", "男主角 · 陆舟", 0.38, True),
    ("A03", "林晓", "配角 · 侍女阿禾", 0.34, True),
    ("A04", "王磊", "配角 · 老船长", 0.30, True),
    ("A05", "赵青", "配角 · 医生", 0.26, True),
    ("A06", "王磊", "群演 · 水手甲", 0.22, True),
    ("A07", "周野", "群演 · 水手乙", 0.18, True),
    ("A08", "孙禾", "场记兼群演", 0.15, False),
    ("A09", "吴迪", "旁白", 0.12, True),
    ("A10", "郑南", "灯光兼群演", 0.09, False),
]

# 24 independent dictation lines for the rehearsal. Each line stores the
# reference word sequence used to score far-mic missed words.
DICTATION_SPEC = [
    ("第一幕 · 码头", "今晚的雾很大，渡船恐怕要晚点了。",
     ["今晚", "的", "雾", "很大", "渡船", "恐怕", "要", "晚点", "了"]),
    ("第一幕 · 码头", "老船长说，潮水在子时最稳。",
     ["老船长", "说", "潮水", "在", "子时", "最稳"]),
    ("第一幕 · 跳板", "苏晚提着灯，站在跳板尽头。",
     ["苏晚", "提着", "灯", "站在", "跳板", "尽头"]),
    ("第一幕 · 河畔", "风从河面吹来，带着潮湿的气味。",
     ["风", "从", "河面", "吹来", "带着", "潮湿", "的", "气味"]),
    ("第一幕 · 约定", "我们必须在天亮之前赶到对岸。",
     ["我们", "必须", "在", "天亮", "之前", "赶到", "对岸"]),
    ("第一幕 · 缆绳", "阿禾，把缆绳再收紧一圈。",
     ["阿禾", "把", "缆绳", "再", "收紧", "一圈"]),
    ("第二幕 · 船舱", "医生吩咐，伤员不能再受颠簸。",
     ["医生", "吩咐", "伤员", "不能", "再", "受", "颠簸"]),
    ("第二幕 · 钟声", "钟声敲过三下，夜航开始了。",
     ["钟声", "敲过", "三下", "夜航", "开始", "了"]),
    ("第二幕 · 油灯", "船舱里的油灯晃了晃，差点熄灭。",
     ["船舱", "里", "的", "油灯", "晃了晃", "差点", "熄灭"]),
    ("第二幕 · 船舵", "陆舟握住船舵，眼睛盯着远处的灯。",
     ["陆舟", "握住", "船舵", "眼睛", "盯着", "远处", "的", "灯"]),
    ("第二幕 · 灯塔", "那盏灯是灯塔，也是回家的记号。",
     ["那盏", "灯", "是", "灯塔", "也", "是", "回家", "的", "记号"]),
    ("第二幕 · 浪", "浪头打在船舷上，声音盖过了说话。",
     ["浪头", "打在", "船舷", "上", "声音", "盖过", "了", "说话"]),
    ("第三幕 · 独白", "苏晚低声说，她怕黑，也怕迟到。",
     ["苏晚", "低声", "说", "她", "怕黑", "也", "怕", "迟到"]),
    ("第三幕 · 船长", "老船长笑了笑，说年轻人胆子大。",
     ["老船长", "笑了笑", "说", "年轻人", "胆子", "大"]),
    ("第三幕 · 热汤", "阿禾把热汤端给每一个人。",
     ["阿禾", "把", "热汤", "端给", "每一个", "人"]),
    ("第三幕 · 阵雨", "雨忽然下起来，甲板很快湿了。",
     ["雨", "忽然", "下起来", "甲板", "很快", "湿了"]),
    ("第三幕 · 旁白", "吴迪的旁白从扩音器里传来。",
     ["吴迪", "的", "旁白", "从", "扩音器", "里", "传来"]),
    ("第三幕 · 灯控", "郑南在灯控台后默默数着节拍。",
     ["郑南", "在", "灯控台", "后", "默默", "数着", "节拍"]),
    ("第三幕 · 场记", "孙禾记录下每一次走位和台词。",
     ["孙禾", "记录", "下", "每一次", "走位", "和", "台词"]),
    ("第三幕 · 扬帆", "周野和水手们一起拉起了帆。",
     ["周野", "和", "水手们", "一起", "拉起", "了", "帆"]),
    ("第四幕 · 河心", "船到河心，四周只剩下水声。",
     ["船", "到", "河心", "四周", "只剩下", "水声"]),
    ("第四幕 · 破晓", "天边泛白的时候，我们看见了码头。",
     ["天边", "泛白", "的", "时候", "我们", "看见", "了", "码头"]),
    ("第四幕 · 夜航", "这一趟夜航，谁都没有掉队。",
     ["这一趟", "夜航", "谁", "都", "没有", "掉队"]),
    ("终幕 · 谢幕", "谢幕时，掌声从很远的地方传来。",
     ["谢幕", "时", "掌声", "从", "很远", "的", "地方", "传来"]),
]


class MicError(Exception):
    """Board operation error carrying an HTTP status code."""

    def __init__(self, message, status=400, code="mic_error"):
        super().__init__(message)
        self.status = status
        self.code = code


def mic_id(index):
    return "%s-%02d" % (MIC_ID_PREFIX, index + 1)


def _word_difficulty(word):
    return 0.8 + (sum(ord(ch) for ch in word) % 100) / 100.0 * 0.4


def _dictation_factor(seq):
    rng = random.Random(SEED + seq * 104729)
    return 0.85 + rng.random() * 0.30


def build_dictations():
    """The 24 independent dictations with reference words."""
    out = []
    for seq, (scene, text, words) in enumerate(DICTATION_SPEC):
        out.append({
            "dict_id": "D%02d" % (seq + 1),
            "seq": seq + 1,
            "scene": scene,
            "text": text,
            "words": list(words),
            "word_count": len(words),
            "factor": round(_dictation_factor(seq), 4),
            "heldout_clip_id": seq,
        })
    return out


def build_actors(dictations=None):
    """Register the roster. Same names stay distinct via actor_id."""
    dictations = dictations if dictations is not None else build_dictations()
    actors = []
    for idx, (aid, name, role, far_p, near_ready) in enumerate(ROSTER_SPEC):
        missed_by_dict = []
        missed_terms = {}
        total_words = 0
        total_missed = 0
        for dic in dictations:
            rng = random.Random(SEED + idx * 100003 + dic["seq"] * 977)
            terms = []
            for word in dic["words"]:
                total_words += 1
                p = min(0.95, far_p * _word_difficulty(word) * dic["factor"])
                if rng.random() < p:
                    terms.append(word)
            missed_by_dict.append(len(terms))
            if terms:
                missed_terms[dic["dict_id"]] = terms
            total_missed += len(terms)
        actors.append({
            "actor_id": aid,
            "name": name,
            "role": role,
            "far_loss_propensity": far_p,
            "near_status": NEAR_READY if near_ready else NEAR_MISSING,
            "near_status_label": NEAR_LABEL[NEAR_READY if near_ready
                                            else NEAR_MISSING],
            "status": STATUS_LABEL[NEAR_READY if near_ready else NEAR_MISSING],
            "has_far_recording": True,
            "has_near_recording": near_ready,
            "dictation_count": DICTATION_COUNT,
            "word_total": total_words,
            "missed_words": total_missed,
            "miss_rate": round(total_missed / total_words, 4) if total_words else 0.0,
            "missed_by_dict": missed_by_dict,
            "missed_terms": missed_terms,
            "acoustic_need": 0.0,
            "far_logrms": None,
            "near_logrms": None,
            "segment_count": 0,
        })
    return actors


def duplicate_name_groups(actors):
    counts = {}
    for a in actors:
        counts.setdefault(a["name"], []).append(a["actor_id"])
    return [{"name": name, "actor_ids": ids}
            for name, ids in counts.items() if len(ids) > 1]


def rank_actors(actors):
    """Most-far-missed first; actor_id breaks ties deterministically."""
    return sorted(actors, key=lambda a: (-a["missed_words"], a["actor_id"]))


def build_allocation(actors, mic_ids, segment_stats=None):
    """Assign one near mic per rank to the neediest actors."""
    ranked = rank_actors(actors)
    stats_by_actor = (segment_stats or {}).get("per_actor", {})
    rows = []
    for rank, actor in enumerate(ranked[:len(mic_ids)], start=1):
        mic = mic_ids[rank - 1]
        st = stats_by_actor.get(actor["actor_id"], {})
        rows.append({
            "rank": rank,
            "actor_id": actor["actor_id"],
            "name": actor["name"],
            "role": actor["role"],
            "mic_id": mic,
            "missed_words": actor["missed_words"],
            "miss_rate": actor["miss_rate"],
            "need_score": actor["missed_words"],
            "acoustic_need": st.get("acoustic_need", actor.get("acoustic_need", 0.0)),
            "near_status": actor["near_status"],
            "near_status_label": actor["near_status_label"],
            "same_name": any(
                g["name"] == actor["name"]
                for g in duplicate_name_groups(actors)),
            "claimed": False,
            "locked_by": None,
        })
    return rows


def actor_level_scale(actor, path):
    """Rendering gain so segment acoustics track the actor's far-mic need."""
    if path == "far":
        return round(max(0.45, 1.05 - 0.9 * actor["far_loss_propensity"]), 4)
    return 1.15


def build_segment_specs(actors, count=SEGMENT_COUNT, seconds=SEGMENT_SECONDS):
    """Deterministic 3 s segment schedule across actors and mic paths.

    Actors without a near recording contribute far segments only, so the
    300-segment corpus mirrors the roster's 待补 state.
    """
    slots = []
    for actor in actors:
        if actor["near_status"] == NEAR_READY:
            slots.extend([(actor, "far")] * 15)
            slots.extend([(actor, "near")] * 15)
        else:
            slots.extend([(actor, "far")] * 30)
    if count != len(slots):
        slots = [slots[i % len(slots)] for i in range(count)]
    specs = []
    for index, (actor, path) in enumerate(slots):
        specs.append({
            "seg_id": "S%03d" % (index + 1),
            "index": index,
            "actor_id": actor["actor_id"],
            "path": path,
            "seconds": seconds,
            "seed": SEED + index * 7919 + int(actor["actor_id"][1:]) * 131
                    + (0 if path == "far" else 17),
            "level_scale": actor_level_scale(actor, path),
        })
    return specs


def score_segment(spec):
    """Render one 3 s selection and score its far-mic loss proxy.

    Top-level so spawn workers can pickle it. Uses the same frame features as
    the training bench; labels are the segment plan's ground-truth frames.
    """
    rng = random.Random(spec["seed"])
    kind = "whisper" if spec["path"] == "far" else "spoken"
    clip = corpus._make_clip(rng, kind, int(spec["seconds"]),
                             spec["index"], "seg")
    scale = spec.get("level_scale", 1.0)
    if abs(scale - 1.0) > 1e-9:
        clip.pcm = audioop.mul(clip.pcm, 2, scale)
    feats = features.features_from_pcm(clip.pcm)
    n = min(len(feats), len(clip.labels))
    labels = clip.labels[:n]
    feats = feats[:n]
    silent_share = sum(labels) / n if n else 1.0
    mean_logrms = sum(fx[0] for fx in feats) / n if n else 0.0
    mean_zcr = sum(fx[2] for fx in feats) / n if n else 0.0
    level_gap = max(0.0, min(1.0, (5.4 - mean_logrms) / 2.2))
    loss = round(0.6 * silent_share + 0.4 * level_gap, 4)
    return {
        "seg_id": spec["seg_id"],
        "actor_id": spec["actor_id"],
        "path": spec["path"],
        "frames": n,
        "silent_share": round(silent_share, 4),
        "mean_logrms": round(mean_logrms, 4),
        "mean_zcr": round(mean_zcr, 4),
        "loss": loss,
    }


def score_segments(specs, cores=BENCH_CORES):
    """Score segments, fanning out over a spawn pool on `cores` workers."""
    t0 = time.perf_counter()
    if cores and int(cores) > 1 and len(specs) > 16:
        workers = min(int(cores), len(specs))
        ctx = mp.get_context("spawn")
        chunksize = max(1, len(specs) // (workers * 4))
        with ctx.Pool(processes=workers) as pool:
            rows = pool.map(score_segment, specs, chunksize=chunksize)
        mode = "spawn-pool-%d" % workers
    else:
        rows = [score_segment(spec) for spec in specs]
        mode = "serial"
    return rows, time.perf_counter() - t0, mode


def aggregate_segment_stats(rows, actors):
    per_actor = {}
    for actor in actors:
        aid = actor["actor_id"]
        mine = [r for r in rows if r["actor_id"] == aid]
        far = [r for r in mine if r["path"] == "far"]
        near = [r for r in mine if r["path"] == "near"]

        def avg(xs, key):
            return round(sum(r[key] for r in xs) / len(xs), 4) if xs else None

        far_logrms = avg(far, "mean_logrms")
        acoustic_need = 0.0
        if far_logrms is not None:
            acoustic_need = round(
                max(0.0, min(1.0, (5.4 - far_logrms) / 2.2)), 4)
        per_actor[aid] = {
            "segments": len(mine),
            "far_segments": len(far),
            "near_segments": len(near),
            "far_silent_share": avg(far, "silent_share"),
            "far_logrms": far_logrms,
            "near_logrms": avg(near, "mean_logrms"),
            "far_loss": avg(far, "loss"),
            "acoustic_need": acoustic_need,
        }
    return {
        "count": len(rows),
        "seconds_total": round(
            sum(r["frames"] for r in rows) * features.WIN / features.SR, 2),
        "per_actor": per_actor,
        "mean_loss": round(sum(r["loss"] for r in rows) / len(rows), 4)
        if rows else 0.0,
    }


class MicBoard:
    """Thread-safe allocation sheet plus per-actor claim locks."""

    def __init__(self):
        self._lock = threading.RLock()
        self.dictations = build_dictations()
        self.actors = build_actors(self.dictations)
        self.actor_by_id = {a["actor_id"]: a for a in self.actors}
        self.mic_ids = [mic_id(i) for i in range(MIC_COUNT)]
        self.mics = [
            {"mic_id": mid, "label": "近讲话筒 %02d" % (i + 1),
             "kind": "near-talking", "status": "free",
             "locked_by": None, "locked_by_name": None, "locked_at": None}
            for i, mid in enumerate(self.mic_ids)
        ]
        self.mic_by_id = {m["mic_id"]: m for m in self.mics}
        # actor_id -> mic_id currently locked to that actor
        self.claims = {}
        self.events = []
        self.segment_specs = None
        self.segment_rows = None
        self.segment_stats = None
        self.last_recompute = None
        self.allocation = build_allocation(self.actors, self.mic_ids)
        self._audio_cache = {}
        self._dictation_audio = None

    # ---- queries -------------------------------------------------------

    def _actor_public(self, actor):
        return {k: v for k, v in actor.items()
                if k not in ("missed_terms",)}

    def duplicate_groups(self):
        return duplicate_name_groups(self.actors)

    def board_payload(self):
        with self._lock:
            allocation = self._allocation_with_locks()
            locked_ids = sorted(m for m, a in self.claims.items())
            return {
                "ok": True,
                "rehearsal": {
                    "id": REHEARSAL_ID,
                    "title": REHEARSAL_TITLE,
                    "date": REHEARSAL_DATE,
                    "pairing": "同一 rehearsal_id 下按 actor_id 对听 far/near",
                },
                "constants": {
                    "dictation_count": DICTATION_COUNT,
                    "mic_count": MIC_COUNT,
                    "segment_count": SEGMENT_COUNT,
                    "segment_seconds": SEGMENT_SECONDS,
                    "bench_cores": BENCH_CORES,
                    "budget_seconds": BUDGET_SECONDS,
                },
                "name_registry": {
                    "rule": "同名演员按 actor_id 分别登记，领用只认编号",
                    "duplicate_groups": self.duplicate_groups(),
                },
                "actors": [self._actor_public(a) for a in self.actors],
                "dictations": [
                    {k: v for k, v in d.items() if k != "factor"}
                    for d in self.dictations
                ],
                "mics": [dict(m) for m in self.mics],
                "allocation": allocation,
                "claims": dict(self.claims),
                "locked_mic_ids": locked_ids,
                "available_mic_ids": [m["mic_id"] for m in self.mics
                                      if m["status"] == "free"],
                "claimed_count": len(self.claims),
                "segments": self._segment_summary(),
                "events": list(self.events[-20:]),
            }

    def _segment_summary(self):
        if self.last_recompute is None:
            return {
                "planned_count": SEGMENT_COUNT,
                "seconds": SEGMENT_SECONDS,
                "scored": False,
                "last_recompute": None,
            }
        stats = self.segment_stats or {}
        return {
            "planned_count": self.last_recompute["count"],
            "seconds": self.last_recompute["seconds"],
            "scored": True,
            "workers": self.last_recompute["cores_used"],
            "score_mode": self.last_recompute["mode"],
            "last_recompute": self.last_recompute,
            "per_actor": stats.get("per_actor", {}),
            "mean_loss": stats.get("mean_loss"),
        }

    def _allocation_with_locks(self):
        rows = build_allocation(
            self.actors, self.mic_ids, self.segment_stats)
        for row in rows:
            holder = self.claims.get(row["actor_id"])
            if holder:
                row["claimed"] = True
                row["locked_by"] = row["actor_id"]
                row["locked_mic"] = holder
        return rows

    def claim_page(self, actor_id):
        """Per-person claim view.

        Mics locked by other actors are omitted entirely so a locked mic can
        never appear on another person's claim page.
        """
        with self._lock:
            actor = self.actor_by_id.get(actor_id)
            if actor is None:
                raise MicError("未知演员编号: %s" % actor_id, 404,
                               "unknown_actor")
            my_mic_id = self.claims.get(actor_id)
            available = [
                {"mic_id": m["mic_id"], "label": m["label"]}
                for m in self.mics
                if m["status"] == "free"
            ]
            my_claim = None
            if my_mic_id:
                m = self.mic_by_id[my_mic_id]
                my_claim = {
                    "mic_id": m["mic_id"], "label": m["label"],
                    "locked_at": m["locked_at"], "mine": True,
                }
            allocation_row = next(
                (r for r in self._allocation_with_locks()
                 if r["actor_id"] == actor_id), None)
            return {
                "ok": True,
                "actor": dict(actor),
                "allocation_row": allocation_row,
                "my_claim": my_claim,
                "available_mics": available,
                "mics": list(available) + (
                    [{"mic_id": my_claim["mic_id"],
                      "label": my_claim["label"], "mine": True}]
                    if my_claim else []),
                "can_claim": bool(available) and my_mic_id is None,
                "pending_supplement": actor["near_status"] == NEAR_MISSING,
                "message": (
                    "近麦录音待补：可先领取分配话筒，补录后归档"
                    if actor["near_status"] == NEAR_MISSING
                    else ("已领取 %s" % my_mic_id if my_claim
                          else "选择一支未锁定的近讲话筒领取")),
            }

    # ---- mutations ------------------------------------------------------

    def claim(self, actor_id, mic_id):
        with self._lock:
            actor = self.actor_by_id.get(actor_id)
            if actor is None:
                raise MicError("未知演员编号: %s" % actor_id, 404,
                               "unknown_actor")
            mic = self.mic_by_id.get(mic_id)
            if mic is None:
                raise MicError("未知话筒编号: %s" % mic_id, 404,
                               "unknown_mic")
            current = self.claims.get(actor_id)
            if current == mic_id:
                return self.claim_page(actor_id)
            if current is not None:
                raise MicError(
                    "%s(%s) 已锁定 %s，请先退领再改领"
                    % (actor["name"], actor_id, current), 409,
                    "actor_already_claimed")
            if mic["status"] == "locked":
                holder = self.actor_by_id.get(mic["locked_by"])
                holder_name = holder["name"] if holder else mic["locked_by"]
                raise MicError(
                    "%s 已锁给 %s(%s)，不能再出现在其他人的领用页"
                    % (mic_id, holder_name, mic["locked_by"]), 409,
                    "mic_locked")
            now = time.time()
            mic["status"] = "locked"
            mic["locked_by"] = actor_id
            mic["locked_by_name"] = actor["name"]
            mic["locked_at"] = now
            self.claims[actor_id] = mic_id
            self._event("claim", actor_id, mic_id, "ok")
            return self.claim_page(actor_id)

    def release(self, actor_id):
        with self._lock:
            actor = self.actor_by_id.get(actor_id)
            if actor is None:
                raise MicError("未知演员编号: %s" % actor_id, 404,
                               "unknown_actor")
            mic_id = self.claims.pop(actor_id, None)
            if mic_id:
                mic = self.mic_by_id[mic_id]
                mic.update({"status": "free", "locked_by": None,
                             "locked_by_name": None, "locked_at": None})
                self._event("release", actor_id, mic_id, "ok")
            return self.claim_page(actor_id)

    def reset_locks(self):
        with self._lock:
            for mic in self.mics:
                mic.update({"status": "free", "locked_by": None,
                             "locked_by_name": None, "locked_at": None})
            self.claims.clear()
            self._event("reset", None, None, "ok")
            return self.board_payload()

    def register_actor(self, name, role="新登记演员", near_ready=False):
        """Register a new actor under a fresh unique id.

        Same display names are allowed; identity is the actor_id. Newly
        registered actors without a near recording carry the 待补 state.
        """
        name = (name or "").strip()
        if not name:
            raise MicError("演员姓名不能为空", 400, "empty_name")
        with self._lock:
            n = len(self.actors) + 1
            while ("A%02d" % n) in self.actor_by_id:
                n += 1
            aid = "A%02d" % n
            actor = {
                "actor_id": aid,
                "name": name,
                "role": role or "新登记演员",
                "far_loss_propensity": 0.10,
                "near_status": NEAR_READY if near_ready else NEAR_MISSING,
                "near_status_label": NEAR_LABEL[NEAR_READY if near_ready
                                                else NEAR_MISSING],
                "status": STATUS_LABEL[NEAR_READY if near_ready
                                        else NEAR_MISSING],
                "has_far_recording": True,
                "has_near_recording": bool(near_ready),
                "dictation_count": 0,
                "word_total": 0,
                "missed_words": 0,
                "miss_rate": 0.0,
                "missed_by_dict": [],
                "missed_terms": {},
                "acoustic_need": 0.0,
                "far_logrms": None,
                "near_logrms": None,
                "segment_count": 0,
                "registered": True,
            }
            self.actors.append(actor)
            self.actor_by_id[aid] = actor
            self.allocation = build_allocation(
                self.actors, self.mic_ids, self.segment_stats)
            self._event("register", aid, None, "ok", name=name)
            return dict(actor)

    def supplement_near(self, actor_id):
        with self._lock:
            actor = self.actor_by_id.get(actor_id)
            if actor is None:
                raise MicError("未知演员编号: %s" % actor_id, 404,
                               "unknown_actor")
            actor["near_status"] = NEAR_READY
            actor["near_status_label"] = NEAR_LABEL[NEAR_READY]
            actor["status"] = STATUS_LABEL[NEAR_READY]
            actor["has_near_recording"] = True
            self._audio_cache.pop((actor_id, "near"), None)
            self._event("supplement", actor_id, None, "ok")
            return self._actor_public(actor)

    # ---- quota recomputation ------------------------------------------

    def reallocate(self, count=SEGMENT_COUNT, seconds=SEGMENT_SECONDS,
                   cores=BENCH_CORES):
        """Rebuild the 300x3 s selection corpus, score it on `cores`, and
        refresh the quota sheet. Returns timing plus the new allocation."""
        count = int(count)
        seconds = int(seconds)
        cores = int(cores)
        if count <= 0 or count > 20000:
            raise MicError("segment count out of range", 400, "bad_count")
        if seconds <= 0 or seconds > 60:
            raise MicError("segment seconds out of range", 400,
                           "bad_seconds")
        if cores < 1 or cores > 64:
            raise MicError("cores out of range", 400, "bad_cores")
        t0 = time.perf_counter()
        specs = build_segment_specs(self.actors, count=count, seconds=seconds)
        build_secs = time.perf_counter() - t0
        rows, score_secs, mode = score_segments(specs, cores=cores)
        stats = aggregate_segment_stats(rows, self.actors)
        for aid, st in stats["per_actor"].items():
            actor = self.actor_by_id[aid]
            actor["acoustic_need"] = st["acoustic_need"]
            actor["far_logrms"] = st["far_logrms"]
            actor["near_logrms"] = st["near_logrms"]
            actor["segment_count"] = st["segments"]
        wall = time.perf_counter() - t0
        recompute = {
            "count": count,
            "seconds": seconds,
            "segments_total_seconds": count * seconds,
            "cores_requested": cores,
            "cores_used": min(cores, count) if mode.startswith("spawn") else 1,
            "mode": mode,
            "build_secs": round(build_secs, 4),
            "score_secs": round(score_secs, 4),
            "wall_secs": round(wall, 4),
            "budget_seconds": BUDGET_SECONDS,
            "within_budget": wall <= BUDGET_SECONDS,
            "at": time.time(),
        }
        with self._lock:
            self.segment_specs = specs
            self.segment_rows = rows
            self.segment_stats = stats
            self.last_recompute = recompute
            self.allocation = build_allocation(
                self.actors, self.mic_ids, stats)
            self._event("reallocate", None, None,
                        "ok" if recompute["within_budget"] else "slow",
                        wall=recompute["wall_secs"])
            return {
                "ok": True,
                "recompute": recompute,
                "allocation": self._allocation_with_locks(),
                "segments": self._segment_summary(),
            }

    # ---- audio ----------------------------------------------------------

    def actor_track_pcm(self, actor_id, path, seconds=12):
        """Deterministic far/near track for one actor of this rehearsal.

        far  -> whisper-style quiet breathy render (the far mic path)
        near -> spoken-style loud voiced render (the near mic path).
        """
        if path not in ("far", "near"):
            raise MicError("audio path must be far|near", 400, "bad_path")
        actor = self.actor_by_id.get(actor_id)
        if actor is None:
            raise MicError("未知演员编号: %s" % actor_id, 404,
                           "unknown_actor")
        if path == "near" and not actor["has_near_recording"]:
            raise MicError(
                "%s(%s) 缺近麦录音，状态：待补" % (actor["name"], actor_id),
                404, "near_recording_missing")
        key = (actor_id, path, seconds)
        cached = self._audio_cache.get(key)
        if cached is not None:
            return cached
        rng = random.Random(SEED + int(actor_id[1:]) * 1009
                            + (0 if path == "far" else 5003))
        kind = "whisper" if path == "far" else "spoken"
        clip = corpus._make_clip(rng, kind, int(seconds),
                                 int(actor_id[1:]), "mic-" + path)
        scale = actor_level_scale(actor, path)
        pcm = audioop.mul(clip.pcm, 2, scale) if abs(scale - 1.0) > 1e-9 \
            else clip.pcm
        self._audio_cache[key] = pcm
        return pcm

    def dictation_pcm(self, dict_id):
        """The independent dictation's far-mic blind sample (corpus heldout)."""
        dic = next((d for d in self.dictations if d["dict_id"] == dict_id),
                   None)
        if dic is None:
            raise MicError("未知听写编号: %s" % dict_id, 404,
                           "unknown_dictation")
        if self._dictation_audio is None:
            self._dictation_audio = corpus.heldout_whisper()
        return self._dictation_audio[dic["heldout_clip_id"]].pcm

    # ---- event log ------------------------------------------------------

    def _event(self, action, actor_id, mic_id, result, **extra):
        ev = {"seq": len(self.events) + 1, "at": time.time(),
              "action": action, "actor_id": actor_id, "mic_id": mic_id,
              "result": result}
        ev.update(extra)
        self.events.append(ev)
        if len(self.events) > 200:
            self.events = self.events[-200:]
