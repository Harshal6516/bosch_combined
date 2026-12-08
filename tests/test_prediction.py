"""Run: python tests/test_prediction.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agents"))
import prediction as P  # noqa: E402
import recommend as R  # noqa: E402

# NO FUTURE DATA: changing lines after hour t must not change any feature at or before t
rng = np.random.default_rng(0)
rows = [(h, m, bool(rng.random() < .2), False, False, f"msg{rng.integers(6)}") for h in range(100, 160) for m in ("R00-M0", "R01-M1")
        for _ in range(5)]
df = pd.DataFrame(rows, columns=["hour", "mid", "bad", "fatal", "alert", "tpl"])
later = df.copy()
later.loc[later.hour > 130, ["bad", "alert"]] = True
later.loc[later.hour > 130, "tpl"] = "brand new failure"
a, b = P.bgl_table(df.copy()), P.bgl_table(later.copy())
cols = [n for n, _ in P.BGL_FEATURES]
past = lambda t: t[t.hour <= 130].set_index(["hour", "mid"])[cols].sort_index()
pd.testing.assert_frame_equal(past(a), past(b))
# the target looks ONLY forward: an alert burst in hour 140 marks hours 137-139, not 140
burst = df.copy()
extra = pd.DataFrame([(140, "R00-M0", True, True, True, "boom")] * 20, columns=df.columns)
t = P.bgl_table(pd.concat([burst, extra], ignore_index=True))
y = t[t["mid"] == "R00-M0"].set_index("hour").y
assert [int(y[h]) for h in (136, 137, 138, 139, 140)] == [0, 1, 1, 1, 0], y.loc[135:141]

# NO FUTURE DATA in the detector inputs: changing windows or alerts after hour t changes nothing at or before t
wins = pd.DataFrame([(r, h * 3600 + m * 300, float(rng.random() * 9), float(rng.random()), 0.0, bool(rng.random() < .3))
                     for r in ("R00", "R01") for h in range(100, 160) for m in range(12)],
                    columns=["rack", "epoch", "z_error_ratio", "z_rare_templates", "z_new_templates", "flag"])
alerts = pd.DataFrame([("R00", 120 * 3600 + 300), ("R01", 131 * 3600), ("R00", 150 * 3600 + 300)], columns=["rack", "epoch"])
w2 = wins.copy()
w2.loc[w2.epoch >= 131 * 3600, ["z_error_ratio", "flag"]] = [99.0, True]
a2 = pd.concat([alerts, pd.DataFrame([("R00", 131 * 3600 + 300)] * 5, columns=alerts.columns)])
new = [n for n, _ in P.Z_INPUTS + P.SPREAD_INPUTS]
f1, f2 = P.detector_features(a, wins, alerts), P.detector_features(a, w2, a2)
upto = lambda f: f[f.hour <= 130].set_index(["hour", "mid"])[new].sort_index()
pd.testing.assert_frame_equal(upto(f1), upto(f2))
assert not f1[f1.hour > 131][new].equals(f2[f2.hour > 131][new])
at = f1.set_index(["hour", "mid"])
assert at.loc[(120, "R00-M0"), "rack_alerts_24h"] == 1 and at.loc[(130, "R01-M1"), "rack_alerts_24h"] == 1   # alert at the hour end counts
assert at.z_error.max() <= 50 and (at.racks_flagged >= 0).all()

# explanation is exact: contributions + intercept == the model's logit
X, yy = rng.normal(size=(200, 3)), rng.integers(0, 2, 200)
sc, lr = P.fit(X, yy)
assert np.isclose(P.contributions(sc, lr, X[0]).sum() + lr.intercept_[0], lr.decision_function(sc.transform(X[:1]))[0])
# tiers rise with probability
order = {"Low": 0, "Medium": 1, "High": 2}
levels = [order[P.tier(p, P.BGL_HIGH, P.BGL_MEDIUM)] for p in np.linspace(0, 1, 50)]
assert levels == sorted(levels)

# outputs: metrics beside baselines, evidence and actions on every forecast, honesty labels
bgl = json.load(open(ROOT / "outputs/risk/BGL.json", encoding="utf-8"))
v = bgl["metrics"]["variants"]
assert bgl["metrics"]["chosen"] == max(v, key=lambda n: v[n]["validation"]["pr_auc"])        # picked on validation only
assert {"model", "persistence (last hour bad)", "trend (rising)", "while_still_quiet", "came_true_by_tier"} <= set(bgl["metrics"])
for f in bgl["forecasts"]:
    assert f["why"] and f["actions"] and isinstance(f["happened"], bool)
assert json.load(open(ROOT / "outputs/risk/HDFS.json", encoding="utf-8"))["validated"] is False
boot = json.load(open(ROOT / "outputs/risk/OpenStack.json", encoding="utf-8"))
assert boot["validated"] and boot["metrics"]["model"]["recall"] == 1.0
assert all(f["evidence"] and f["actions"] and f["actions"][0]["unknown"] for f in boot["forecasts"])
acts = R.recommend([dict(text="data TLB error interrupt")], driver="rising errors", probability=.4, level="High")
assert acts[0]["type"] == "drain node" and acts[0]["urgency"] == "now" and all(x["unknown"] for x in acts)
print("all prediction tests passed")
