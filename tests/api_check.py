"""End-to-end API check against a running server. Usage: python3 -I tests/api_check.py PORT"""

import json
import sys
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8767
B = "http://127.0.0.1:%d" % PORT


def post(path, body):
    req = urllib.request.Request(B + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def get(path):
    return json.load(urllib.request.urlopen(B + path))


def run(mode, cores):
    job = post("/api/start", {"mode": mode, "epochs": 8, "cores": cores})
    while True:
        st = get("/api/job/" + job["job_id"])
        if st["status"] != "running":
            return st
        time.sleep(0.2)


def main():
    print("cores", get("/api/cores"))
    results = {}
    for mode, cores in (("single", [2]), ("dual", [0, 1])):
        st = run(mode, cores)
        assert st["status"] == "ok", st.get("error")
        results[mode] = st["result"]
        r = st["result"]
        print("%-6s wall %.2f thr %.0f fps rss_net %.1f MiB peak %.1f MiB "
              "silent %d/%d" % (
                  mode, r["wall"], r["throughput"],
                  (r["rss"]["end"] - r["rss"]["start"]) / 2 ** 20,
                  r["rss"]["peak"] / 2 ** 20,
                  sum(1 for h in r["heldout"] if h["verdict_silent"]),
                  len(r["heldout"])))
    d, s = results["dual"], results["single"]
    diff = max(abs(a["output"] - b["output"])
               for a, b in zip(d["heldout"], s["heldout"]))
    same = [a["verdict_silent"] for a in d["heldout"]] == \
           [b["verdict_silent"] for b in s["heldout"]]
    print("max output diff %.6f  same verdicts %s  thr ratio %.2fx"
          % (diff, same, d["throughput"] / s["throughput"]))
    print("train clips", [(c["kind"], c["seconds"]) for c in d["train_clips"]])
    print("heldout pcm samples", len(d["heldout_clips"][0]["pcm"]),
          "truth silent", d["truth_silent"])


if __name__ == "__main__":
    main()
