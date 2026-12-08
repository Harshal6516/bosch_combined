"""python tests/test_precursors.py   (after agents/bgl_stage.py)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

r = json.load(open(ROOT / "outputs" / "precursors.json", encoding="utf-8"))
for p in ("train", "test"):
    w = r["warnable"][p]
    assert 0 < w["with_a_log_line_in_the_hour_before"] <= w["failure_moments"], w
d = r["detector_warned_among_warnable"]
assert 0 <= d["warned"] <= d["of"] == r["warnable"]["test"]["with_a_log_line_in_the_hour_before"], d
# messages are picked on training data only, by the stated rule
assert all(m["lift"] >= r["settings"]["min_lift"] and m["moments"] >= r["settings"]["min_moments"] for m in r["chosen_messages"])
assert all(e["minutes_before"] >= 0 for m in r["chosen_messages"] for e in m["test_examples"])
print("all precursor tests passed")
