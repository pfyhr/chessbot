import json, sys, glob, os
import numpy as np
d = sys.argv[1]
ref = json.load(open(f"{d}/ref.json"))["visits"]
def compare(a, b):
    na, nb = max(1, sum(a.values())), max(1, sum(b.values()))
    return max(a, key=a.get) == max(b, key=b.get), 0.5 * sum(abs(a.get(m, 0) / na - b.get(m, 0) / nb) for m in set(a) | set(b))
for f in sorted(glob.glob(f"{d}/*.json"), key=os.path.getmtime):
    x = json.load(open(f)); xs = x["visits"]
    c = [compare(a, b) for a, b in zip(ref, xs)]
    print("%-34s same %.3f  tv %.4f  top share %.3f  %4.0f s" % (os.path.basename(f)[:-5], np.mean([s for s, _ in c]), np.mean([t for _, t in c]), np.mean([max(v.values()) / sum(v.values()) for v in xs]), x["seconds"]), " fill %.0f" % x["fill"] if "fill" in x else "")
