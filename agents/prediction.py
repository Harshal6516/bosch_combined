"""Prediction Agent: which server is likely to fail in the next few windows, and why.
    python agents/prediction.py            # trains, scores honestly against baselines, writes outputs/risk/*.json
BGL (real): unit = midplane x hour, all 4.7M lines. Target = an alert burst (>= BURST labelled alerts) in the next K hours.
Features use only what is visible at that moment (log levels, templates, metrics). BGL alert labels are used ONLY as the target.
Logistic regression on purpose: every feature's push on the score is weight x value, so each forecast explains itself.
OpenStack: boot-step watchdog, scored on 4 injected failures. HDFS has no usable failures here: trend rule, "not validated".
"""
# Reads and writes forecast files as JSON.
import json
# Used to collapse numbers in messages so repeats look alike.
import re
# Python's import path.
import sys
# Portable file paths.
from pathlib import Path

# Arrays and maths for features and metrics.
import numpy as np
# Tables for the midplane x hour data.
import pandas as pd
# The model: logistic regression, chosen because every score can be explained exactly.
from sklearn.linear_model import LogisticRegression
# Honest metrics for rare events: area under precision-recall, and the curve itself.
from sklearn.metrics import average_precision_score, precision_recall_curve
# Puts every feature on the same scale before fitting.
from sklearn.preprocessing import StandardScaler

# Allow importing sibling agents when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# HANDOVER OUT: each forecast asks the Recommendation Agent for actions.
import recommend as R  # noqa: E402

# Repository root.
ROOT = Path(__file__).resolve().parents[1]
# Where this agent writes: one risk file per dataset.
OUT = ROOT / "outputs" / "risk"
# Create it on first run.
OUT.mkdir(parents=True, exist_ok=True)
# The full real BGL log.
BGL = ROOT / "data" / "raw" / "bgl" / "BGL.log"
# Forecast horizon K = 3 hours; a "failure" is BURST = 10 or more alert lines.
K, BURST = 3, 10
# Log levels that count as bad.
BAD = ("ERROR", "FATAL", "SEVERE", "WARNING", "FAILURE")


# ---------------------------------------------------------------- shared helpers
# Train helper shared with the lab and live predictors.
def fit(Xtr, ytr):
    # Learn each feature's mean and spread from training rows only.
    sc = StandardScaler().fit(Xtr)
    # Fit the regression; C=0.5 keeps weights small so one feature cannot dominate.
    lr = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(Xtr), ytr)
    # Return both: new rows must be scaled the same way.
    return sc, lr


# EXPLAINABILITY: how much each feature pushed this one score.
def contributions(sc, lr, row):
    """each feature's push on the log-odds. sum(push) + intercept == the model's logit."""
    # weight x scaled value, per feature. Exact, not an approximation.
    return lr.coef_[0] * sc.transform(row.reshape(1, -1))[0]


# Pick the alarm level from validation data.
def best_f1_threshold(y, s):
    # Precision and recall at every possible level.
    p, r, t = precision_recall_curve(y, s)
    # Combine them into F1, guarding against division by zero.
    f = 2 * p * r / np.clip(p + r, 1e-12, None)
    # The level with the best F1; 1.0 (never alarm) if there is none.
    return float(t[np.argmax(f[:-1])]) if len(t) else 1.0


# Turn a probability into the High / Medium / Low the brief asks for.
def tier(p, high, medium):
    # Two thresholds, three tiers.
    return "High" if p >= high else "Medium" if p >= medium else "Low"


# Fixed meaning for BGL tiers, so "High" is a real chance and not just "above the alarm level".
BGL_HIGH, BGL_MEDIUM = 0.25, 0.08          # plain probabilities: "High" must not mean a 9% chance


# Score any predictor the same way, so the model and baselines are comparable.
def scores(y, s, thr):
    # Which rows alarm.
    pred = s >= thr
    # Correct alarms.
    tp = int((pred & (y == 1)).sum())
    # Precision (alarms that were right) and recall (failures caught).
    prec, rec = tp / max(int(pred.sum()), 1), tp / max(int(y.sum()), 1)
    # PR-AUC is only defined if there is at least one failure.
    return dict(pr_auc=round(float(average_precision_score(y, s)), 4) if y.sum() else None, precision=round(prec, 4),
                # Recall, F1 and the number of alarms.
                recall=round(rec, 4), f1=round(2 * prec * rec / max(prec + rec, 1e-12), 4), alarms=int(pred.sum()),
                # How many real failures and rows were scored.
                positives=int(y.sum()), rows=int(len(y)))


# Time-to-failure guess used by the lab predictor.
def eta(values, limit, min_slope):
    """straight-line guess of the steps left until `values` reaches `limit`, only while it is clearly rising.
    -> (steps, earliest, latest or None) or None. A guess, not a model: real growth is rarely straight."""
    # Readings as numbers.
    v = np.asarray(values, dtype=float)
    # Too few points, or already over the limit.
    if len(v) < 5 or v[-1] >= limit:
        # No guess.
        return None
    # Time axis 0, 1, 2, ...
    x = np.arange(len(v))
    # Fit a straight line: slope and starting value.
    slope, start = np.polyfit(x, v, 1)
    # Flat or falling.
    if slope <= min_slope:
        # No guess.
        return None
    # Uncertainty of the slope.
    err = np.sqrt(((v - (slope * x + start)) ** 2).sum() / max(len(v) - 2, 1) / ((x - x.mean()) ** 2).sum())
    # Distance still to go.
    left = limit - v[-1]
    # Slowest plausible slope.
    low = slope - 2 * err
    # Steps left: best, earliest and latest (None when the rise may stall).
    return float(left / slope), float(left / (slope + 2 * err)), float(left / low) if low > min_slope / 4 else None


# Put the guess into words.
def eta_text(what, guess, unit="s"):
    # No guess.
    if not guess:
        # Say nothing.
        return None
    # Unpack best, early, late.
    steps, early, late = guess
    # Open-ended case.
    if late is None:
        # "X or later".
        span = f" ({early:.0f} {unit} or later)"
    # Normal case.
    else:
        # Show the range only if it is wider than one unit.
        span = f" ({early:.0f}-{late:.0f} {unit})" if round(late) > round(early) else ""
    # Always labelled as a straight-line guess.
    return f"{what} in about {steps:.0f} {unit}{span}, straight-line guess"


# Build the "why this risk" list from feature pushes.
def why_text(names, push, values, n=3):
    # Biggest positive pushes first.
    order = np.argsort(-push)[:n]
    # Keep only features that raised the risk and were non-zero, each as a readable sentence.
    return [dict(feature=names[i][0], text=names[i][1].format(v=values[i]), push=round(float(push[i]), 2)) for i in order if push[i] > 0 and values[i] > 0]


# ---------------------------------------------------------------- BGL
# THE MODEL INPUTS for BGL: name plus the sentence used to explain it.
BGL_FEATURES = [("bad_now", "{v:,.0f} warnings/errors in the last hour"), ("bad_3h", "{v:,.0f} warnings/errors over 3 hours"),
                # Errors over a day, and fatal messages now.
                ("bad_24h", "{v:,.0f} warnings/errors over 24 hours"), ("fatal_now", "{v:,.0f} fatal messages in the last hour"),
                # Log volume, and message types never seen before.
                ("lines_now", "{v:,.0f} log lines in the last hour"), ("new_now", "{v:,.0f} never-seen message type(s) in the last hour"),
                # New types over a day, and variety this hour.
                ("new_24h", "{v:,.0f} never-seen message type(s) in 24 hours"), ("kinds_now", "{v:,.0f} different message types in the last hour"),
                # Is the error count rising?
                ("slope", "warnings/errors changed by {v:+,.0f} against 3 hours ago"),
                # What the whole machine is doing, not only this midplane.
                ("system_now", "{v:,.0f} warnings/errors across the whole system in the last hour"),
                # System-wide over a day, and how long this midplane has been quiet.
                ("system_24h", "{v:,.0f} system-wide warnings/errors over 24 hours"), ("quiet_for", "{v:,.0f} hour(s) since this midplane last complained")]
# what the rack detector (agents/anomaly_detector) adds; the rack is the first three characters of the midplane
# Optional inputs from the rack detector: how unusual this rack is against itself.
Z_INPUTS = [("z_error", "this rack's error share was {v:.0f} deviations above its last 24 hours"),
            # Rare messages.
            ("z_rare", "rare messages on this rack were {v:.0f} deviations above its last 24 hours"),
            # New message types.
            ("z_new", "new message types on this rack were {v:.0f} deviations above its last 24 hours")]
# Optional inputs: alert history of this rack.
SPREAD_INPUTS = [("rack_alerts_24h", "{v:,.0f} detector alert(s) on this rack in 24 hours"),
                 # And how many other racks are alerting at the same time.
                 ("racks_flagged", "{v:,.0f} other rack(s) flagged in the same hour")]
# Count-like features are log-scaled so huge bursts do not swamp the model.
LOGGED = {"bad_now", "bad_3h", "bad_24h", "fatal_now", "lines_now", "system_now", "system_24h",
          # The detector inputs are counts or heavy-tailed too.
          *(n for n, _ in Z_INPUTS + SPREAD_INPUTS)}
# Four input sets to compare fairly.
VARIANTS = {"current inputs": BGL_FEATURES, "with detector z-scores": BGL_FEATURES + Z_INPUTS,
            # Spread and history only.
            "with rack spread and alert history": BGL_FEATURES + SPREAD_INPUTS,
            # Everything.
            "with all detector inputs": BGL_FEATURES + Z_INPUTS + SPREAD_INPUTS}


# Step 1 of the BGL lifecycle: read the raw log into one row per line.
def read_bgl():
    # Numbers are replaced so "error 12" and "error 45" are one message type.
    num = re.compile(r"\d+")
    # Rows, and the last bad line per midplane and hour (used as evidence).
    rows, last = [], {}
    # Open the full log.
    with open(BGL, encoding="utf-8", errors="replace") as f:
        # Line by line, keeping line numbers.
        for n, line in enumerate(f, 1):
            # Split into the 10 BGL fields; the last is the message.
            p = line.rstrip("\n").split(None, 9)
            # Skip malformed lines.
            if len(p) < 10 or not p[1].isdigit():
                # Skip.
                continue
            # Which node, and its severity.
            node, level = p[3], p[8]
            # Midplane name such as R12-M0; other hardware is grouped as "other".
            mid = node[:6] if node[:1] == "R" and node[3:5] == "-M" else "other"
            # The message type.
            tpl = num.sub("#", p[9][:60])
            # Is it a bad level?
            bad = level in BAD
            # Hour number, midplane, bad, fatal, the dataset's alert label, and type. The label is used only as the target.
            rows.append((int(p[1]) // 3600, mid, bad, level in ("FATAL", "FAILURE"), p[0] != "-", tpl))
            # Keep evidence for later citations.
            if bad:                                              # remember a recent bad line per (midplane, hour) as evidence
                # Line number, node, level and text.
                last[(mid, int(p[1]) // 3600)] = (n, node, level, p[9][:200])
    # Return the table and the evidence index.
    return pd.DataFrame(rows, columns=["hour", "mid", "bad", "fatal", "alert", "tpl"]), last


# Step 2: turn lines into one row per midplane per hour with features and the target.
def bgl_table(df):
    # The first hour each message type ever appeared.
    first = df.groupby("tpl").hour.min()
    # Mark lines whose type is brand new at that hour (looks only at the past).
    df["new"] = df.hour.values == first.reindex(df.tpl).values
    # Group by hour and midplane.
    g = df.groupby(["hour", "mid"])
    # Counts: bad, fatal, alert lines and total lines.
    a = g.agg(bad=("bad", "sum"), fatal=("fatal", "sum"), alerts=("alert", "sum"), lines=("bad", "size"))
    # Distinct message types.
    a["kinds"] = g.tpl.nunique()
    # Distinct new types.
    a["new"] = df[df.new].groupby(["hour", "mid"]).tpl.nunique()
    # Every hour, including silent ones.
    hours = np.arange(df.hour.min(), df.hour.max() + 1)
    # One table per measure: hours down, midplanes across, silence as zero.
    wide = {c: a[c].unstack("mid").reindex(hours).fillna(0) for c in a.columns}
    # Real midplanes only.
    mids = [m for m in wide["bad"].columns if m != "other"]
    # The per-midplane tables.
    W = {c: wide[c][mids] for c in wide}
    # Bad lines per midplane, and for the whole system.
    bad, system = W["bad"], wide["bad"].sum(axis=1)
    # Hours since each midplane last complained.
    since = pd.DataFrame({m: np.arange(len(hours)) - pd.Series(np.where(bad[m] > 0, np.arange(len(hours)), np.nan)).ffill().values
                          # Capped at one week.
                          for m in mids}, index=hours).fillna(168).clip(upper=168)
    # Copy a system-wide series into every midplane column.
    spread = lambda s: pd.DataFrame(np.repeat(s.values[:, None], len(mids), 1), index=hours, columns=mids)
    # Features use rolling windows that end at the current hour.
    feats = {"bad_now": bad, "bad_3h": bad.rolling(3, min_periods=1).sum(), "bad_24h": bad.rolling(24, min_periods=1).sum(),
             # Fatal, volume and novelty.
             "fatal_now": W["fatal"], "lines_now": W["lines"], "new_now": W["new"], "new_24h": W["new"].rolling(24, min_periods=1).sum(),
             # Variety, trend over 3 hours, and system totals.
             "kinds_now": W["kinds"], "slope": bad - bad.shift(3).fillna(0), "system_now": spread(system),
             # System totals over a day, and quiet time.
             "system_24h": spread(system.rolling(24, min_periods=1).sum()), "quiet_for": since}
    # 1 where an hour has a failure burst.
    burst = (W["alerts"] >= BURST).astype(int)
    # THE TARGET: is there a burst in any of the next K hours? Strictly future.
    future = burst[::-1].rolling(K, min_periods=1).max()[::-1].shift(-1)          # hours t+1 .. t+K only
    # Stack back into one row per (hour, midplane).
    t = pd.DataFrame({k: v.stack() for k, v in feats.items()})
    # Add current burst and future target.
    t["burst"], t["y"] = burst.stack(), future.stack()
    # Name the index.
    t.index.names = ["hour", "mid"]
    # Drop the last hours, which have no known future.
    return t.dropna(subset=["y"]).reset_index()


# Optional step: attach the rack detector's output as extra inputs.
def detector_features(t, windows, alerts):
    """add the detector inputs to table t. windows: rack, epoch (window start, s), z_error_ratio, z_rare_templates,
    z_new_templates, flag. alerts: rack, epoch (the moment the alert could be raised, s).
    A forecast is made at the END of hour h, so only windows and alerts that finished by then are used."""
    # Put each 5-minute window into its hour.
    w = windows.assign(hour=windows.epoch // 3600)
    # Per rack and hour: the highest unusualness scores.
    per = w.groupby(["rack", "hour"]).agg(z_error=("z_error_ratio", "max"), z_rare=("z_rare_templates", "max"),
                                          # And whether it was flagged at all.
                                          z_new=("z_new_templates", "max"), flagged=("flag", "max"))
    # Clip extreme scores to 0..50.
    per[["z_error", "z_rare", "z_new"]] = per[["z_error", "z_rare", "z_new"]].fillna(0).clip(0, 50)
    # Flag as 0 or 1.
    per["flagged"] = per.flagged.astype(int)
    # All hours.
    hours = np.arange(t.hour.min(), t.hour.max() + 1)
    # Alerts per rack in the last 24 hours; an alert ending on the hour counts for the hour before.
    counts = (alerts.assign(hour=(alerts.epoch - 1) // 3600).groupby(["rack", "hour"]).size().unstack("rack")
              # Rolling day, past only.
              .reindex(hours).fillna(0).rolling(24, min_periods=1).sum())
    # How many racks were flagged in each hour.
    everyone = per.flagged.groupby("hour").sum()
    # A midplane belongs to the rack named by its first three characters.
    out = t.assign(rack=t["mid"].str[:3]).join(per, on=["rack", "hour"])
    # Alert history as a long table (empty if there were no alerts).
    last24 = counts.stack().rename("rack_alerts_24h") if counts.shape[1] else pd.Series(dtype=float, name="rack_alerts_24h")
    # Attach it.
    out = out.join(last24.rename_axis(["hour", "rack"]), on=["hour", "rack"])
    # Other racks flagged, not counting this one.
    out["racks_flagged"] = out.hour.map(everyone).fillna(0) - out.flagged.fillna(0)
    # Names of the new columns.
    new = [n for n, _ in Z_INPUTS + SPREAD_INPUTS]
    # Missing means nothing happened.
    out[new] = out[new].fillna(0)
    # Drop helper columns.
    return out.drop(columns=["rack", "flagged"])


# Run the detector again, trained only up to this model's training cut, so nothing leaks from the future.
def detector_inputs(t, cut_hour):
    """run the rack detector with the same training share as this model, so nothing later than the training cut shapes
    what counts as 'rare'. -> table with the extra columns, or None when the parsed BGL data is not there."""
    # The detector package is imported from the repository root.
    if str(ROOT) not in sys.path:
        # Add it to the path.
        sys.path.insert(0, str(ROOT))
    # Parsed data in, separate output folder so the graded detector is untouched.
    data, out = ROOT / "data" / "processed", ROOT / "outputs" / "bgl_detector_forecast"
    # No parsed data.
    if not (data / "windows_5m_rack.parquet").exists():
        # Skip the extra inputs.
        return None
    # Only needed here.
    import polars as pl

    # The detector's settings.
    from agents.anomaly_detector.config import Config
    # Its data preparation.
    from agents.anomaly_detector.detect import prepare
    # Its entry point.
    from agents.anomaly_detector.run import run

    # Per-rack windows.
    windows = pl.read_parquet(data / "windows_5m_rack.parquet")
    # First and last time.
    t0, t1 = windows["ts"].min().timestamp(), windows["ts"].max().timestamp()
    # Choose the training share so its split lands on the model's cut.
    cfg = Config(train_fraction=(cut_hour * 3600 - t0) / (t1 - t0))      # the detector's split lands on the model's cut
    # Where it would split.
    split = prepare(windows, cfg)[1]
    # Refuse to continue if the detector would see later data than the model.
    assert int(split.timestamp()) <= cut_hour * 3600, "detector learned from later data than the model"
    # HANDOVER IN: run the rack detector.
    result = run({"data_dir": str(data), "out_dir": str(out), "config": cfg})
    # Columns needed from its score table.
    cols = ["rack", "ts", "z_error_ratio", "z_rare_templates", "z_new_templates", "flag"]
    # Read them with window start in seconds.
    w = pl.read_parquet(out / "scores.parquet", columns=cols).with_columns(pl.col("ts").dt.epoch("s").alias("epoch"))
    # Convert to a pandas table.
    w = pd.DataFrame({c: w[c].to_numpy() for c in ["rack", "epoch", *cols[2:]]})
    # Start times of its alerts.
    starts = pd.to_datetime([a["window"]["start"] for a in result["anomalies"]], utc=True)
    # Which rack each alert is on.
    alerts = pd.DataFrame(dict(rack=[a["service"] for a in result["anomalies"]],
                               # The moment the alert could really be raised: end of its first window.
                               epoch=(starts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1s") + 60 * cfg.window_min))
    # Attach as features.
    return detector_features(t, w, alerts)


# Build the numeric input matrix for a chosen feature list.
def X_of(t, features=BGL_FEATURES):
    # Log-scale the count features, keep others as they are.
    return np.column_stack([np.log1p(t[n].values) if n in LOGGED else t[n].values for n, _ in features]).astype(float)


# THE BGL LIFECYCLE: read, build features, split by time, fit, choose, score, forecast.
def run_bgl():
    # Step 1: raw lines.
    df, last = read_bgl()
    # Step 2: midplane-hour table.
    t = bgl_table(df)
    # Time range.
    h0, h1 = t.hour.min(), t.hour.max()
    # Split points: 60% train, 20% validation, 20% test, in time order.
    c1, c2 = h0 + int((h1 - h0) * .6), h0 + int((h1 - h0) * .8)
    # Try to get the detector inputs.
    wide = detector_inputs(t, c1)
    # Use them if available.
    t = t if wide is None else wide
    # Gaps of K hours so no target reaches into the next part.
    tr, va, te = t[t.hour < c1 - K], t[(t.hour >= c1) & (t.hour < c2 - K)], t[t.hour >= c2]   # gaps so targets don't leak
    # True answers for validation and test.
    yv, yt = va.y.values.astype(int), te.y.values.astype(int)
    # One entry per input set.
    tried = {}
    # Compare each set.
    for name, features in VARIANTS.items():
        # Without detector data only the base inputs can be tried.
        if wide is None and features is not BGL_FEATURES:
            # Skip.
            continue
        # Fit on training data only.
        sc, lr = fit(X_of(tr, features), tr.y.values)
        # Predict validation and test.
        pv, pt = (lr.predict_proba(sc.transform(X_of(x, features)))[:, 1] for x in (va, te))
        # Alarm level from validation.
        thr = best_f1_threshold(yv, pv)
        # Keep the model and its predictions.
        tried[name] = dict(features=features, sc=sc, lr=lr, pv=pv, pt=pt, thr=thr,
                           # Score on both.
                           validation=scores(yv, pv, thr), test=scores(yt, pt, thr))
    # Choose by validation only. Test numbers are reported, never used to choose.
    chosen = max(tried, key=lambda n: tried[n]["validation"]["pr_auc"])        # validation only; test is never used to pick
    # Unpack the winner.
    features, sc, lr, pv, pt, thr = (tried[chosen][k] for k in ("features", "sc", "lr", "pv", "pt", "thr"))
    # Describe the task and the split.
    metrics = dict(unit="midplane x hour", target=f">= {BURST} alert lines in the next {K} hours", split="time order 60/20/20",
                   # Test and validation scores, and how rare failures are.
                   base_rate=round(float(yt.mean()), 4), model=scores(yt, pt, thr), validation=scores(yv, pv, thr),
                   # All variants, so the dashboard can show the comparison.
                   chosen=chosen, variants={n: dict(validation=v["validation"], test=v["test"]) for n, v in tried.items()})
    # Two simple baselines a model must beat: "the last hour was bad" and "errors are rising".
    base = {"persistence (last hour bad)": ("bad_now", te.bad_now.values), "trend (rising)": ("slope", te.slope.values)}
    # Score each.
    for name, (col, st) in base.items():
        # With its own best level from validation.
        metrics[name] = scores(yt, st.astype(float), best_f1_threshold(va.y.values, va[col].values.astype(float)))
    # Hours where nothing looked wrong yet.
    quiet = (te.bad_3h.values == 0) & (te.burst.values == 0)                      # alarm raised while nothing looked wrong
    # How the model does there.
    metrics["while_still_quiet"] = dict(model=scores(yt[quiet], pt[quiet], thr))
    # And the baseline.
    metrics["while_still_quiet"]["persistence"] = scores(yt[quiet], te.bad_now.values[quiet].astype(float), 1.0)

    # Attach probabilities to the test rows.
    te = te.assign(p=pt, quiet=quiet)
    # Count of failures that started, and warnings before them.
    onsets, leads, quiet_leads = 0, [], []
    # Per midplane.
    for mid, g in te.groupby("mid"):
        # In time order.
        g = g.sort_values("hour").reset_index(drop=True)
        # Each hour where a burst starts.
        for i in np.where((g.burst.values == 1) & (g.burst.shift(1).fillna(0).values == 0))[0]:
            # One more failure.
            onsets += 1
            # The K hours before it.
            prior = g.iloc[max(i - K, 0):i]
            # Did the model alarm then?
            hit = prior[prior.p >= thr]
            # Warned in advance.
            if len(hit):
                # How many hours ahead.
                leads.append(int(g.hour[i] - hit.hour.iloc[0]))
                # Was everything still quiet at that moment?
                if hit.quiet.iloc[0]:
                    # Count those separately.
                    quiet_leads.append(int(g.hour[i] - hit.hour.iloc[0]))
    # Lead-time summary.
    metrics["lead_time"] = dict(bursts_started=onsets, warned_before=len(leads), median_hours=float(np.median(leads)) if leads else None,
                                # Including warnings raised while quiet.
                                warned_while_quiet=len(quiet_leads))

    # Tier every test row.
    tiers = np.where(pt >= BGL_HIGH, "High", np.where(pt >= BGL_MEDIUM, "Medium", "Low"))
    # How often each tier came true.
    metrics["came_true_by_tier"] = {k: f"{int(yt[tiers == k].sum())} of {int((tiers == k).sum())}" for k in ("High", "Medium", "Low")}

    # forecasts to show: the strongest alarms in the unseen test period, hits AND misses, one per midplane
    # Forecasts to show on the dashboard.
    alarms, seen = [], set()
    # Strongest alarms first, only where no failure is happening yet.
    for r in te[(te.p >= thr) & (te.burst == 0)].sort_values("p", ascending=False).itertuples():
        # One per midplane.
        if r.mid in seen:
            # Skip.
            continue
        # Remember it.
        seen.add(r.mid)
        # The full row.
        row = te.loc[r.Index]
        # Its inputs.
        x = X_of(te.loc[[r.Index]], features)[0]
        # HANDOVER: explain this exact score from the feature pushes.
        why = why_text(features, contributions(sc, lr, x), np.array([row[n] for n, _ in features], dtype=float))
        # Evidence: recent bad lines of this midplane.
        ev = [dict(file="BGL.log", lineStart=n, lineEnd=n, service=node, severity=lvl, text=msg)
              # Up to three, looking back 24 hours.
              for h in range(int(r.hour), int(r.hour) - 24, -1) if (r.mid, h) in last for n, node, lvl, msg in [last[(r.mid, h)]]][:3]
        # Errors over the last six hours.
        recent = te[(te["mid"] == r.mid) & (te.hour <= r.hour) & (te.hour > r.hour - 6)].sort_values("hour").bad_now.values
        # Their trend.
        slope = float(np.polyfit(range(len(recent)), recent, 1)[0]) if len(recent) > 2 else 0.0
        # Rough time to the failure level, only if rising.
        eta = f"about {max(int((BURST - recent[-1]) / slope), 1)} hour(s) at the current rise (rough estimate)" if slope > 0 and recent[-1] < BURST else None
        # Check what really happened in the next K hours.
        later = te[(te["mid"] == r.mid) & (te.hour > r.hour) & (te.hour <= r.hour + K) & (te.burst == 1)]
        # The forecast record: server, time and probability.
        alarms.append(dict(server=r.mid, at=str(pd.Timestamp((int(r.hour) + 1) * 3600, unit="s")), probability=round(float(r.p), 3),
                           # Tier, reasons, evidence and horizon.
                           tier=tier(r.p, BGL_HIGH, BGL_MEDIUM), why=why, evidence=ev, time_to_threshold=eta, horizon=f"next {K} hours",
                           # Whether it came true, and when. Misses are shown too.
                           happened=bool(len(later)), happened_after_hours=int(later.hour.min() - r.hour) if len(later) else None,
                           # HANDOVER: actions from the Recommendation Agent.
                           actions=R.recommend(ev, driver="rising errors" if slope > 0 else "recent errors", probability=float(r.p), level=tier(r.p, BGL_HIGH, BGL_MEDIUM))))
        # Eight forecasts are enough.
        if len(alarms) == 8:
            # Stop.
            break
    # HANDOVER OUT: result for outputs/risk/BGL.json.
    return dict(dataset="BGL", validated=True, threshold=round(thr, 4), metrics=metrics, forecasts=alarms,
                # The note shown beside it.
                note="Replayed on the last 20% of BGL, which the model never saw. 'happened' is checked against BGL's own labels.")


# ---------------------------------------------------------------- OpenStack boot-step watchdog
# THE OPENSTACK LIFECYCLE: forecasts from the boot-step watchdog.
def run_openstack():
    """alert while a VM is still booting: the 'VM Started' event is overdue (agents/openstack_timing)."""
    # HANDOVER IN: the OpenStack Timing Agent's alerts.
    p = ROOT / "outputs" / "openstack_timing.json"
    # Not available.
    if not p.exists():
        # Fall back to the trend rule.
        return run_trend("OpenStack")
    # Load it.
    r = json.load(open(p, encoding="utf-8"))
    # Forecast list.
    forecasts = []
    # One forecast per alert.
    for a in r["alerts"]:
        # Reason: the expected event is overdue.
        why = [dict(feature="boot step", text=f"'VM Started' had not appeared {r['limit_s']} s after 'Creating image' "
                                              # Compared with the healthy median.
                                              f"(healthy median {r['healthy_median_s']} s)", push=None)]
        # Did another slow boot follow?
        if a["followed_by"]:
            # Add that as a second reason.
            why.append(dict(feature="burst", text=f"another VM on this host booted slowly {a['next_after_s']} s later", push=None))
        # Forecast record on the compute service.
        forecasts.append(dict(server="nova-compute", at=a["at"], probability=None, tier="High", why=why, evidence=a["lines"],
                              # Whether it was one of the labelled failures (used only to report).
                              time_to_threshold=None, horizon=f"VM {a['instance_id'][:8]} boot", happened=a["labelled"],
                              # How long before the boot finished.
                              happened_after_seconds=round(a["lead_vs_boot_s"]) if a["labelled"] else None,
                              # Wording for the dashboard.
                              what_happened="one of the injected failures" if a["labelled"] else None,
                              # HANDOVER: ask for slow-boot actions.
                              actions=R.recommend(a["lines"], driver="slow boot", category="slow boot", level="High",
                                                  # State where confidence comes from.
                                                  basis="boot-step limit learned on healthy runs")))
    # Alerts that were real failures.
    hits = [a for a in r["alerts"] if a["labelled"]]
    # Describe the task.
    metrics = dict(unit="VM boot", target="injected failure", base_rate=None,
                   # Precision and recall on the few labelled cases.
                   model=dict(precision=round(len(hits) / max(len(r["alerts"]), 1), 3), recall=round(len(hits) / r["failures"], 3), pr_auc=None),
                   # How many failures were warned.
                   lead_time=dict(failures=r["failures"], warned_before=len(hits),
                                  # And how early.
                                  median_seconds=round(float(np.median([a["lead_vs_boot_s"] for a in hits])), 1) if hits else None))
    # HANDOVER OUT: result for outputs/risk/OpenStack.json.
    return dict(dataset="OpenStack", validated=True, forecasts=forecasts, metrics=metrics, note=r["note"])


# ---------------------------------------------------------------- datasets too small to learn from
# THE FALLBACK LIFECYCLE: a plain trend rule where there is nothing to learn from.
def run_trend(name):
    # HANDOVER IN: server trends from the Log Analysis Agent.
    s = json.load(open(ROOT / "outputs" / "log_agent" / f"{name}.json", encoding="utf-8"))
    # Forecast list.
    out = []
    # One per server.
    for t in s["server_trends"]:
        # Last six windows, and the usual level.
        tail, usual = t["series"][-6:], float(np.median(t["series"]))
        # Recent average.
        level = float(np.mean(tail))
        # Rising?
        rising = len(tail) > 2 and np.polyfit(range(len(tail)), tail, 1)[0] > 0
        # Tier from level and direction.
        risk = "High" if level > 3 * usual + 3 and rising else "Medium" if level > usual + 2 or rising else "Low"
        # Forecast without a probability.
        out.append(dict(server=t["server"], at=s["time_range"][1], probability=None, tier=risk,
                        # Say what was compared.
                        why=[dict(feature="trend", text=f"last windows averaged {level:.0f} against a usual {usual:.0f}"
                                                        # Add "rising" if so.
                                                        + (", and rising" if rising else ""), push=None)],
                        # No time estimate and no outcome.
                        evidence=t["evidence"], time_to_threshold=None, horizon="not estimated", happened=None,
                        # HANDOVER: actions.
                        actions=R.recommend(t["evidence"], driver="rising errors" if rising else "recent errors", probability=None, level=risk)))
    # Worst first.
    out.sort(key=lambda x: {"High": 0, "Medium": 1, "Low": 2}[x["tier"]])
    # Marked not validated.
    return dict(dataset=name, validated=False, forecasts=out, metrics=None,
                # And the reason why.
                note="NOT VALIDATED: too few failures in this data to train or score a predictor. Risk is a simple trend rule.")


# Entry point when the orchestrator runs this agent.
if __name__ == "__main__":
    # Produce all three datasets.
    for res in [run_bgl(), run_openstack(), run_trend("HDFS")]:
        # HANDOVER OUT: outputs/risk/<dataset>.json.
        json.dump(res, open(OUT / f"{res['dataset']}.json", "w", encoding="utf-8"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
        # Console summary.
        print(f"\n{res['dataset']}: {len(res['forecasts'])} forecasts, validated={res['validated']}")
        # If scored.
        if res["metrics"]:
            # Each metric.
            for k, v in res["metrics"].items():
                # Print it.
                print(f"  {k}: {v}")
