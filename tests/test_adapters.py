"""The two merged detectors hand the Correlation Agent the same record shape as the Log Analysis Agent.
    python tests/test_adapters.py   (after agents/run_demo.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
import correlation as C  # noqa: E402
from anomaly_detector.to_signals import signals as rack_signals  # noqa: E402

KEYS = set(C.signals_from(C.json.load(open(C.ROOT / "outputs/log_agent/OpenStack.json", encoding="utf-8"))["findings"], "OpenStack")[0])
for name, got in (("rack", rack_signals()), ("openstack timing", C.openstack_signals())):
    assert got, name
    assert all(KEYS - {"source"} <= set(s) and s["start"].tzinfo is None and s["lines"] for s in got), name
    assert C.correlate(got[:50], C.pd.Timedelta("2h"), got[0]["dataset"]), name
cut = rack_signals()[0]["end"]
assert all(s["end"] <= cut for s in rack_signals(before=cut))          # the story replay sees no future alerts
print("all adapter tests passed")
