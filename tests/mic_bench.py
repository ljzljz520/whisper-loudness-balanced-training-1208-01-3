"""Mic allocation acceptance bench.

Checks the deterministic sheet invariants and the performance budget:
with 300 three-second selections rearranging the quota on four cores, the
whole allocation sheet must be ready (and claimable) within 5 seconds.

Run: python3 -I tests/mic_bench.py [cores]
"""

import sys
import time

sys.path.insert(0, "/workspace")

from quietlab import mics


def main():
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else mics.BENCH_CORES
    board = mics.MicBoard()

    assert len(board.dictations) == mics.DICTATION_COUNT == 24
    assert len(board.mics) == mics.MIC_COUNT == 6
    ids = [a["actor_id"] for a in board.actors]
    assert len(ids) == len(set(ids)), "actor ids must be unique"
    groups = board.duplicate_groups()
    assert groups, "same-name actors must be registered separately"
    for g in groups:
        assert len(g["actor_ids"]) == len(set(g["actor_ids"])) == 2
    pending = [a for a in board.actors
               if a["near_status"] == mics.NEAR_MISSING]
    assert pending, "actors missing near recordings must exist"
    print("roster %d actors, same-name groups %s, pending-near %s"
          % (len(board.actors),
             [(g["name"], g["actor_ids"]) for g in groups],
             [(a["actor_id"], a["name"]) for a in pending]))

    t0 = time.perf_counter()
    result = board.reallocate(count=mics.SEGMENT_COUNT,
                               seconds=mics.SEGMENT_SECONDS, cores=cores)
    sheet_wall = time.perf_counter() - t0
    rec = result["recompute"]
    print("reallocate mode=%s workers=%s build=%.3fs score=%.3fs "
          "reported=%.3fs outer=%.3fs budget=%.0fs within=%s"
          % (rec["mode"], rec["cores_used"], rec["build_secs"],
             rec["score_secs"], rec["wall_secs"], sheet_wall,
             mics.BUDGET_SECONDS, rec["within_budget"]))
    assert sheet_wall <= mics.BUDGET_SECONDS, (
        "allocation sheet took %.2fs" % sheet_wall)

    allocation = board.allocation
    assert len(allocation) == 6
    assert len({r["mic_id"] for r in allocation}) == 6
    ranked = mics.rank_actors(board.actors)
    assert [r["actor_id"] for r in allocation] == \
        [a["actor_id"] for a in ranked[:6]], "top-6 by far-missed words"
    print("allocation:")
    for r in allocation:
        print("  #%d %s %s -> %s  missed=%d  near=%s"
              % (r["rank"], r["actor_id"], r["name"], r["mic_id"],
                 r["missed_words"], r["near_status_label"]))

    # The whole sheet must be claimable quickly, and locks must isolate pages.
    claim_t0 = time.perf_counter()
    pages = {}
    for row in allocation:
        pages[row["actor_id"]] = board.claim(row["actor_id"], row["mic_id"])
    claim_wall = time.perf_counter() - claim_t0
    print("claiming all 6 rows took %.4fs" % claim_wall)
    assert claim_wall < 1.0

    first = allocation[0]
    second = allocation[1]
    page_b = board.claim_page(second["actor_id"])
    page_b_ids = {m["mic_id"] for m in page_b["mics"]}
    assert first["mic_id"] not in page_b_ids, \
        "locked mic leaked onto another actor's claim page"
    page_a = board.claim_page(first["actor_id"])
    assert page_a["my_claim"]["mic_id"] == first["mic_id"]
    # An actor who holds no mic yet must be blocked from a mic locked to A01.
    outsider = next(a for a in board.actors
                    if a["actor_id"] not in board.claims)
    try:
        board.claim(outsider["actor_id"], first["mic_id"])
    except mics.MicError as e:
        assert e.status == 409 and e.code == "mic_locked"
        print("cross-claim blocked for %s: %s"
              % (outsider["actor_id"], e))
    else:
        raise AssertionError("cross-claim of a locked mic must fail")

    # Pending-near actor has a visible 待补 state on their page.
    p = pending[0]
    page_p = board.claim_page(p["actor_id"])
    assert page_p["pending_supplement"] is True
    assert "待补" in page_p["actor"]["near_status_label"]
    print("pending page %s %s: %s"
          % (p["actor_id"], p["name"], page_p["message"]))

    # Audio pairing providers work; missing near track is a clear error.
    far_pcm = board.actor_track_pcm(first["actor_id"], "far", seconds=3)
    assert len(far_pcm) >= 2 * 16000 * 2
    near_pcm = board.actor_track_pcm(first["actor_id"], "near", seconds=3)
    assert len(near_pcm) >= 2 * 16000 * 2
    try:
        board.actor_track_pcm(p["actor_id"], "near", seconds=3)
    except mics.MicError as e:
        assert e.code == "near_recording_missing"
        print("missing near audio reports 待补: %s" % e)
    else:
        raise AssertionError("missing near recording must error")

    print("MIC BENCH OK  (sheet %.3fs, claims %.4fs)"
          % (sheet_wall, claim_wall))


if __name__ == "__main__":
    main()
