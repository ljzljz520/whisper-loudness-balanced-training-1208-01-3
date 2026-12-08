"""End-to-end acceptance check for the mic allocation / claim panel.

Usage: python3 -I tests/mic_check.py [PORT]
Start the workbench first, e.g.  python3 -I app.py --port 8767
"""

import json
import sys
import time
import urllib.error
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8767
B = "http://127.0.0.1:%d" % PORT


def post(path, body, raw=False):
    data = json.dumps(body).encode() if not raw else body
    req = urllib.request.Request(
        B + path, data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def get(path, expect_raw=False):
    try:
        with urllib.request.urlopen(B + path, timeout=30) as r:
            status, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    if expect_raw:
        return status, body
    return status, json.loads(body.decode("utf-8"))


def must(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok -", msg)


def main():
    print("== reset board ==")
    st, board = post("/api/mics/reset", {})
    must(st == 200 and board["ok"], "reset locks -> 200")

    print("== html panel markers ==")
    st, html = get("/", expect_raw=True)
    page = html.decode("utf-8")
    must(st == 200, "GET / -> 200")
    for marker in ("领用面板", "待补", "远麦", "近麦", "话筒", "同名",
                   "重排配额", "300"):
        must(marker in page, "index.html contains %r" % marker)

    print("== board invariants ==")
    st, board = get("/api/mics/board")
    must(st == 200 and board["ok"], "GET /api/mics/board -> 200")
    must(board["constants"]["dictation_count"] == 24
         and len(board["dictations"]) == 24, "24 independent dictations")
    must(board["constants"]["mic_count"] == 6
         and len(board["mics"]) == 6, "six near-talking mics")
    actors = board["actors"]
    ids = [a["actor_id"] for a in actors]
    must(len(ids) == len(set(ids)), "actor ids unique")
    groups = board["name_registry"]["duplicate_groups"]
    must(len(groups) >= 1, "same-name groups registered separately")
    for g in groups:
        must(len(g["actor_ids"]) == 2
             and all(a["name"] == g["name"] for a in actors
                     if a["actor_id"] in g["actor_ids"]),
             "same name %s -> distinct ids %s" % (g["name"], g["actor_ids"]))
    pending = [a for a in actors if a["near_status"] == "missing"]
    must(len(pending) >= 1 and all("待补" in a["near_status_label"]
                                   for a in pending),
         "missing near recordings show 待补 (%s)"
         % [(a["actor_id"], a["name"]) for a in pending])

    alloc = board["allocation"]
    must(len(alloc) == 6 and len({r["mic_id"] for r in alloc}) == 6,
         "allocation sheet has 6 distinct mics")
    ranked = sorted(actors, key=lambda a: (-a["missed_words"],
                                           a["actor_id"]))
    must([r["actor_id"] for r in alloc] ==
         [a["actor_id"] for a in ranked[:6]],
         "allocation follows far-mic missed-word ranking")
    print("  allocation:",
          [(r["rank"], r["actor_id"], r["name"], r["mic_id"],
            r["missed_words"]) for r in alloc])

    print("== reallocate 300x3s on 4 cores (5s budget) ==")
    t0 = time.perf_counter()
    st, rec = post("/api/mics/reallocate",
                   {"count": 300, "seconds": 3, "cores": 4})
    dt = time.perf_counter() - t0
    must(st == 200 and rec["ok"], "POST /api/mics/reallocate -> 200")
    rc = rec["recompute"]
    print("  recompute", rc)
    must(dt < 5.0, "full reallocate HTTP round-trip %.2fs < 5s" % dt)
    must(rc["within_budget"], "server reports within budget")
    must(rc["count"] == 300 and rc["seconds"] == 3, "300 three-second segments")

    print("== claim isolation ==")
    row0, row1 = alloc[0], alloc[1]
    st, resp = post("/api/mics/claim",
                    {"actor_id": row0["actor_id"], "mic_id": row0["mic_id"]})
    must(st == 200 and resp["ok"],
         "claim %s for %s -> 200" % (row0["mic_id"], row0["actor_id"]))
    must(resp["claim"]["mic_id"] == row0["mic_id"], "claim echoes locked mic")

    st, page_b = get("/api/mics/claim?actor_id=%s" % row1["actor_id"])
    must(st == 200, "GET claim page for %s -> 200" % row1["actor_id"])
    page_b_text = json.dumps(page_b, ensure_ascii=False)
    must(row0["mic_id"] not in {m["mic_id"] for m in page_b["mics"]},
         "locked %s absent from %s's claim choices"
         % (row0["mic_id"], row1["actor_id"]))
    must(row0["mic_id"] not in page_b_text,
         "locked mic id absent from other actor's page payload")

    st, page_a = get("/api/mics/claim?actor_id=%s" % row0["actor_id"])
    must(page_a["my_claim"] and page_a["my_claim"]["mic_id"] == row0["mic_id"],
         "claimer sees own locked mic")

    outsider = next(a for a in actors
                    if a["actor_id"] not in board["claims"]
                    and a["actor_id"] != row0["actor_id"])
    st, conflict = post("/api/mics/claim",
                       {"actor_id": outsider["actor_id"],
                        "mic_id": row0["mic_id"]})
    must(st == 409 and conflict["code"] == "mic_locked",
         "second actor claiming locked mic -> 409 mic_locked")

    # Idempotent repeat claim by the same actor is accepted.
    st, again = post("/api/mics/claim",
                     {"actor_id": row0["actor_id"], "mic_id": row0["mic_id"]})
    must(st == 200, "repeat claim by same actor idempotent -> 200")

    print("== same-name registration ==")
    run_tag = str(int(time.time() * 1000))[-7:]
    same_name = "验收同名" + run_tag
    st, r1 = post("/api/mics/register", {"name": same_name, "role": "验收甲"})
    must(st == 201 and r1["actor"]["actor_id"],
         "register %s #1 -> 201" % same_name)
    id1 = r1["actor"]["actor_id"]
    st, r2 = post("/api/mics/register", {"name": same_name, "role": "验收乙"})
    must(st == 201 and r2["actor"]["actor_id"] != id1,
         "register %s #2 gets distinct id %s != %s"
         % (same_name, r2["actor"]["actor_id"], id1))
    st, board2 = get("/api/mics/board")
    same = [a for a in board2["actors"] if a["name"] == same_name]
    must(len(same) == 2 and len({a["actor_id"] for a in same}) == 2,
         "two same-name registrations coexist with separate ids")
    must(r1["actor"]["near_status"] == "missing"
         and "待补" in r1["actor"]["near_status_label"],
         "newly registered actor without near recording shows 待补")

    print("== pending supplement round-trip ==")
    st, sup_actor = post("/api/mics/register",
                         {"name": "补录流程" + run_tag, "role": "待补验收"})
    sup_id = sup_actor["actor"]["actor_id"]
    st, before = get("/api/mics/audio/%s/near" % sup_id, expect_raw=True)
    must(st == 404, "near audio of fresh 待补 actor -> 404 before supplement")
    st, sup = post("/api/mics/supplement", {"actor_id": sup_id})
    must(st == 200 and sup["actor"]["near_status"] == "ready",
         "supplement near recording for %s -> ready" % sup_id)
    st, near_after = get("/api/mics/audio/%s/near" % sup_id, expect_raw=True)
    must(st == 200 and len(near_after) > 16000 * 2,
         "near audio streamable after supplement")

    print("== audio pairing ==")
    st, far = get("/api/mics/audio/%s/far" % row0["actor_id"],
                  expect_raw=True)
    must(st == 200 and len(far) > 16000 * 2, "far-mic PCM streamed")
    st, near = get("/api/mics/audio/%s/near" % row0["actor_id"],
                   expect_raw=True)
    must(st == 200 and len(near) > 16000 * 2, "near-mic PCM streamed")
    st, missing_raw = get("/api/mics/audio/A10/near", expect_raw=True)
    missing = json.loads(missing_raw.decode("utf-8"))
    must(st == 404 and missing["code"] == "near_recording_missing",
         "fixture pending actor A10 near audio -> 404 待补")
    st, dic = get("/api/mics/dictation-audio/D01", expect_raw=True)
    must(st == 200 and len(dic) == 16000 * 2, "dictation D01 1s PCM")

    print("== release / reset ==")
    st, rel = post("/api/mics/release", {"actor_id": row0["actor_id"]})
    must(st == 200 and rel["page"]["my_claim"] is None,
         "release clears actor lock")
    st, board3 = post("/api/mics/reset", {})
    must(st == 200 and board3["claimed_count"] == 0
         and all(m["status"] == "free" for m in board3["mics"]),
         "reset frees every mic")

    print("\nMIC API CHECK OK against %s" % B)


if __name__ == "__main__":
    main()
