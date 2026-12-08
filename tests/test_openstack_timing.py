"""python tests/test_openstack_timing.py  (needs the OpenStack recordings in data/raw/openstack)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agents"))
from openstack_timing.run import run  # noqa: E402

r = run()
assert r["caught"] == r["failures"] == 4, r["caught"]
assert r["holdout_alarms"] == 0, r["holdout_alarms"]
assert all(a["lines"] and a["lead_vs_boot_s"] > 0 for a in r["alerts"])
print("ok")
