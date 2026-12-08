"""One-shot acceptance check: equivalence, RSS, throughput. Run: python3 -I tests/bench.py"""

import sys

sys.path.insert(0, "/workspace")
from quietlab import corpus, model, runtime


def main():
    dual = runtime.train("dual", epochs=model.EPOCHS, cores=(0, 1),
                         sample_rss=True)
    single = runtime.train("single", epochs=model.EPOCHS, cores=(2,),
                           sample_rss=True)
    h = corpus.heldout_whisper()
    ra = runtime.heldout_eval(dual["params"], dual["stats"], h)
    rb = runtime.heldout_eval(single["params"], single["stats"], h)
    cmp = runtime.compare_outputs(ra, rb)

    print("max param diff   %.3g" % max(abs(a - b) for a, b in
                                       zip(dual["params"], single["params"])))
    print("max output diff  %.6f  (diff %.6f)"
          % (cmp["max_output_diff"], 0.0005))
    print("silent verdicts  dual %d / single %d  same=%s same-clips=%s"
          % (cmp["silent_count_dual"], cmp["silent_count_single"],
             cmp["same_silent_count"], cmp["same_silent_clips"]))
    print("truth silent     %d of %d"
          % (sum(1 for c in h if corpus.truth_silent(c)), len(h)))

    for run in (dual, single):
        mb = (run["rss_end"] - run["rss_start"]) / (1024 * 1024)
        print("%-6s wall %.2fs  audio %.1fs  throughput %.0fx seat (%.1f fps)"
              % (run["mode"], run["wall"], run["audio_secs"],
                 run["throughput"] / (run["audio_secs"] /
                                      sum(e["wall"] for e in run["epochs"])),
                 run["throughput"]))
        print("       rss start %.1f MiB  end %.1f MiB  net %.1f MiB"
              % (run["rss_start"] / 2**20, run["rss_end"] / 2**20, mb))
    print("epoch wall dual  %s" % [round(e["wall"], 3)
                                     for e in dual["epochs"]])
    print("epoch wall single %s" % [round(e["wall"], 3)
                                      for e in single["epochs"]])


if __name__ == "__main__":
    main()
