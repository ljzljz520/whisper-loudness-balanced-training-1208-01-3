import sys, time
sys.path.insert(0, "/workspace")
from quietlab import runtime, model


def main():
    run()


def run():
    # instrument dual step
    orig = runtime.DualRunner.step
    def step(self, epoch, p, stats):
        t0 = time.perf_counter()
        wplan, splan = runtime.epoch_plans(None, self.layout, epoch, self.whisper, self.spoken)
        self.tq[0].put((epoch, p, wplan, stats))
        self.tq[1].put((epoch, p, splan, stats))
        t1 = time.perf_counter()
        sums = []
        t2 = time.perf_counter()
        for qi, q in enumerate(self.rq):
            part, el = q.get()
            print("  worker %d elapsed %.3f" % (qi, el))
            sums.extend(part)
        t3 = time.perf_counter()
        g, b = runtime._merge(sums)
        t4 = time.perf_counter()
        print("epoch %d send %.3f wait %.3f merge %.3f" % (epoch, t1-t0, t3-t2, t4-t3))
        return g, b
    runtime.DualRunner.step = step

    d = runtime.train("dual", epochs=3, cores=(0,1))
    print("wall", d["wall"])

    orig_s = runtime.SingleRunner.step
    def sstep(self, epoch, p, stats):
        t0 = time.perf_counter()
        wplan, splan = runtime.epoch_plans(None, self.layout, epoch, self.whisper, self.spoken)
        sums = runtime._clip_sums(self.whisper, wplan, p, stats)
        t1 = time.perf_counter()
        sums += runtime._clip_sums(self.spoken, splan, p, stats)
        t2 = time.perf_counter()
        g, b = runtime._merge(sums)
        print("single epoch %d w %.3f s %.3f merge %.3f" % (epoch, t1-t0, t2-t1, time.perf_counter()-t2))
        return g, b
    runtime.SingleRunner.step = sstep
    s = runtime.train("single", epochs=3, cores=(2,))
    print("wall", s["wall"])


if __name__ == "__main__":
    main()
