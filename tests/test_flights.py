"""Audit the recorded run against the original evaluation and raw telemetry."""
import csv
import gzip
import math
from itertools import groupby
from statistics import mean

with open("results/run1/flights.csv") as f:
    summary = list(csv.DictReader(f))
assert [int(s["seed"]) for s in summary] == list(range(30000, 30100))
assert math.isclose(mean(float(s["score"]) for s in summary), 256.0043399914939)
assert sum(s["outcome"] == "landed" for s in summary) == 94
with gzip.open("results/run1/telemetry.csv.gz", "rt") as f:
    groups = groupby(csv.DictReader(f), key=lambda r: r["seed"])
    for s, (seed, group) in zip(summary, groups, strict=True):
        rows = list(group)
        assert seed == s["seed"]
        assert [int(r["step"]) for r in rows] == list(range(int(s["steps"])+1))
        assert math.isclose(sum(float(r["reward"]) for r in rows[1:]), float(s["score"]))
        a, b = [next(i for i, r in enumerate(rows) if float(r[leg])) for leg in ("left","right")]
        i = min(a,b)
        assert (a,b,abs(a-b)) == tuple(int(s[k]) for k in ("left_step","right_step","gap_steps"))
        assert math.isclose(abs(float(rows[i-1]["vy"])), float(s["speed"]), rel_tol=1e-6)
        assert math.isclose(abs(math.degrees(float(rows[i]["angle_rad"]))), float(s["tilt_deg"]), rel_tol=1e-6)
        assert math.isclose(abs(float(rows[i]["x"])), float(s["offset"]), rel_tol=1e-6)
        if s["outcome"] == "timeout":
            assert rows[-1]["truncated"] == "True" and rows[-1]["terminated"] == "False"
            print(seed, rows[-1]["left"], rows[-1]["right"], sum(r["action"] != "0" for r in rows[-100:]))
        else:
            assert float(rows[-1]["reward"]) == 100
