"""Checks dual vs single equivalence and basic timing. Run: python3 -I tests/check_dual.py"""

import sys
import time

sys.path.insert(0, "/workspace")
from quietlab import corpus, model, runtime


def main():
    t = time.perf_counter()
    d = runtime.train("dual", epochs=model.EPOCHS, cores=(0, 1))
    print("dual wall", round(d["wall"], 2),
          "throughput", round(d["throughput"], 2))
    s = runtime.train("single", epochs=model.EPOCHS, cores=(2,))
    print("single wall", round(s["wall"], 2),
          "throughput", round(s["throughput"], 2))
    pd, ps = d["params"], s["params"]
    print("param max diff", max(abs(a - b) for a, b in zip(pd, ps)))
    h = corpus.heldout_whisper()
    ra = runtime.heldout_eval(pd, d["stats"], h)
    rb = runtime.heldout_eval(ps, s["stats"], h)
    print("cmp", runtime.compare_outputs(ra, rb))
    print("heldout", [(r["clip_id"], r["verdict_silent"],
                       round(r["output"], 5)) for r in ra][:8])
    print("elapsed", round(time.perf_counter() - t, 1))


if __name__ == "__main__":
    main()
