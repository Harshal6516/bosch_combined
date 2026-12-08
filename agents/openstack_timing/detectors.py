# Numeric work.
import numpy as np
# Tables.
import pandas as pd
# Isolation Forest, used only as a comparison method.
from sklearn.ensemble import IsolationForest

# VM step definitions and robust statistics.
from .signals import PHASES, PHASE_LABEL, robust_stats

# A step must be this many typical deviations above normal.
Z_FLOOR = 6.0

# Did a flagged minute overlap a VM's creation?
def _instance_hits(L_test: pd.DataFrame, flagged_minutes: pd.Series) -> set:
    """A VM counts as caught if any flagged minute overlaps its creation path (claim to spawned)."""
    # VMs caught.
    hits = set()
    # Flagged minutes in order.
    fm = pd.to_datetime(pd.Series(flagged_minutes)).sort_values().values
    # Each VM.
    for inst, row in L_test.iterrows():
        # From resource claim to spawned.
        start, end = row["claim"].floor("min"), (row["spawned"] if pd.notna(row["spawned"]) else row["vm_started"])
        # Any flagged minute inside?
        if ((fm >= np.datetime64(start)) & (fm <= np.datetime64(end))).any():
            # Count it.
            hits.add(inst)
    # Return.
    return hits


# Score a method the same way as the others.
def score(name, L, flagged_test_instances, holdout_alerts, holdout_hours, how, detect_ts=None):
    # The failure run only.
    test = L[L["role"] == "test"]
    # The truly failed VMs (used only for scoring).
    truth = set(test.index[test["labeled_failure"]])
    # VMs the method flagged.
    flagged = set(flagged_test_instances)
    # Right, wrong and missed.
    tp, fp, fn = len(flagged & truth), len(flagged - truth), len(truth - flagged)
    # Result row.
    return {"detector": name, "how": how, "tp": tp, "fp": fp, "fn": fn,
            # Precision.
            "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            # Recall.
            "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
            # False alarms on the healthy run.
            "holdout_false_alarms": int(holdout_alerts),
            # Per day.
            "false_alarms_per_day": round(24 * holdout_alerts / holdout_hours, 1) if holdout_hours else None}

# Comparison method: error or warning spikes.
def error_spike_detector(minutes: pd.DataFrame):
    # Normal warning level from healthy A.
    base = robust_stats(minutes.loc[minutes.role == "train", "warnings"])
    # Copy.
    m = minutes.copy()
    # How far above normal.
    m["warn_z"] = (m["warnings"] - base["median"]) / base["scale"]
    # Alarm on any error or a large warning jump.
    m["alert"] = (m["errors"] > 0) | (m["warn_z"] > Z_FLOOR)
    # Return.
    return m, base

# Comparison method: Isolation Forest over message mix per minute.
def iforest_detector(tmm: pd.DataFrame, seed: int = 7):
    # Copy.
    X = tmm.copy()
    # Lines per minute.
    total = X.sum(axis=1).replace(0, 1)
    # Share of each message type.
    P = X.div(total, axis=0)
    # Plus volume.
    P["log_total"] = np.log1p(total)
    # Which run each row belongs to.
    roles = P.index.get_level_values("role")
    # The forest.
    model = IsolationForest(n_estimators=300, random_state=seed, contamination="auto")
    # Learn healthy A.
    model.fit(P[roles == "train"])
    # Score every minute.
    s = -model.score_samples(P)  # higher = more anomalous
    # Alarm level from healthy A.
    thr = float(np.quantile(s[roles == "train"], 0.995))
    # Flags.
    out = pd.DataFrame({"score": s, "alert": s > thr}, index=P.index).reset_index()
    # Return.
    return out, thr

# Comparison method: unseen combination of events per VM.
def sequence_novelty(L: pd.DataFrame):
    # Combinations seen when healthy.
    seen = set(L.loc[L.role == "train", "template_bag"])
    # New ones are flagged.
    flags = ~L["template_bag"].isin(seen)
    # Return.
    return flags

# OUR METHOD, learning part: normal duration of each VM step.
def phase_baselines(L: pd.DataFrame) -> dict:
    # Healthy A only.
    train = L[L.role == "train"]
    # Median and spread per step.
    return {col: robust_stats(train[col]) for _, _, col, _ in PHASES}


# How far each VM's step is from normal.
def phase_zscores(L: pd.DataFrame, base: dict) -> pd.DataFrame:
    # One column per step.
    Z = pd.DataFrame(index=L.index)
    # Each step.
    for col, b in base.items():
        # Deviations from the median.
        Z[col] = (L[col] - b["median"]) / b["scale"]
    # Return.
    return Z


# A step must also be at least this many seconds slower.
MIN_EXCESS_S = 2.0  
# And at least this much slower in proportion.
MIN_EXCESS_REL = 0.25 


# The alarm limit for one step.
def phase_limit(b: dict) -> float:
    # Statistically unusual AND practically slower.
    return max(b["median"] + Z_FLOOR * b["scale"], b["median"] + max(MIN_EXCESS_S, MIN_EXCESS_REL * b["median"]))


# Flag VMs with any step over its limit.
def timing_detector(L: pd.DataFrame, base: dict, skip=("ready_to_delete",), gated: bool = True):
    # Deviations.
    Z = phase_zscores(L, base)
    # Skip the VM's lifetime, which is chosen by the user.
    cols = [c for c in Z.columns if c not in skip]
    # Gated version.
    if gated:
        # Over the practical limit.
        over = pd.DataFrame({c: L[c] > phase_limit(base[c]) for c in cols})
    # Or plain statistics.
    else:
        # For comparison.
        over = Z[cols] > Z_FLOOR
    # How much slower, in proportion.
    excess = pd.DataFrame({c: (L[c] - base[c]["median"]) / base[c]["median"] for c in cols})
    # Any step over.
    flags = over.any(axis=1)
    # The worst step.
    worst_phase = excess.where(over).fillna(-np.inf).idxmax(axis=1).where(flags)
    # Strongest deviation.
    worst_z = Z[cols].max(axis=1)
    # Return.
    return flags, worst_phase, worst_z, Z


# 5. ours: missing event watchdog (replay, uses only past events) -----------------------------
# THE WATCHDOG: alert while the VM is still booting.
def watchdog(L: pd.DataFrame, base: dict, phase: str = "image_to_boot"):
    # Normal for that step.
    b = base[phase]
    # Its limit.
    limit = phase_limit(b)
    # Alerts.
    rows = []
    # Each VM.
    for inst, r in L.iterrows():
        # How long the step took.
        dur = r[phase]
        # Over the limit.
        if pd.notna(dur) and dur > limit:
            # The alert moment is when the limit passed, not when the boot finished.
            alert_ts = r["image"] + pd.Timedelta(seconds=limit)
            # Record it.
            rows.append({"instance_id": inst, "role": r["role"], "run": r["run"],
                         # Whether it really failed (used only to report).
                         "labeled_failure": bool(r["labeled_failure"]),
                         # Event times.
                         "image_ts": r["image"], "alert_ts": alert_ts, "vm_started_ts": r["vm_started"],
                         # Duration and limit.
                         "spawned_ts": r["spawned"], "phase_seconds": dur, "limit_seconds": limit})
    # Table.
    W = pd.DataFrame(rows)
    # If any.
    if len(W):
        # How early we were against boot completion.
        W["lead_vs_boot_s"] = (W["vm_started_ts"] - W["alert_ts"]).dt.total_seconds()
        # And against the system's own report.
        W["lead_vs_spawn_report_s"] = (W["spawned_ts"] - W["alert_ts"]).dt.total_seconds()
    # Return.
    return W, limit


# Does one slow boot predict the next?
def burst_precursor(L: pd.DataFrame, slow: pd.Series, limit: float, horizon_min: int = 5):
    # Rows.
    rows = []
    # Per run.
    for role, grp in L.assign(slow=slow).groupby("role"):
        # In time order.
        g = grp.sort_values("image")
        # Slow VMs.
        s = g[g["slow"]]
        # Each one.
        for inst, r in s.iterrows():
            # When it would alert.
            alert_ts = r["image"] + pd.Timedelta(seconds=limit)
            # Slow VMs starting within five minutes after.
            nxt = s[(s["image"] > r["image"]) & (s["image"] <= r["image"] + pd.Timedelta(minutes=horizon_min))]
            # Record.
            rows.append({"role": role, "instance_id": inst, "image_ts": r["image"], "alert_ts": alert_ts,
                         # How many followed.
                         "followed_by": len(nxt),
                         # Which.
                         "next_slow_ids": list(nxt.index),
                         # And how much warning that gave.
                         "warning_before_next_s": [round((t - alert_ts).total_seconds(), 1) for t in nxt["image"]]})
    # Table.
    B = pd.DataFrame(rows)
    # Number of five-minute windows per run.
    windows = {role: max(1, int((g["image"].max() - g["image"].min()).total_seconds() // (60 * horizon_min)))
               # Per run.
               for role, g in L.groupby("role")}
    # Return.
    return B, windows


# Was something else busy on the host during slow boots?
def concurrent_activity(df: pd.DataFrame, L: pd.DataFrame, slow: pd.Series, phase=("image", "vm_started")):
    # Compute service lines.
    comp = df[(df["service"] == "nova-compute")]
    # Results.
    out = {}
    # Slow and normal VMs separately.
    for label, ids in [("slow", L.index[slow & (L.role == "test")]), ("normal", L.index[~slow & (L.role == "test")])]:
        # Seconds and counts.
        secs, counts = 0.0, {}
        # Each VM.
        for inst in ids:
            # Step window.
            a, b = L.at[inst, phase[0]], L.at[inst, phase[1]]
            # Missing times.
            if pd.isna(a) or pd.isna(b):
                # Skip.
                continue
            # Other VMs' activity in that window.
            w = comp[(comp["ts"] > a) & (comp["ts"] < b) & (comp["instance_id"] != inst)]
            # Add the duration.
            secs += (b - a).total_seconds()
            # Count message types.
            for t, n in w["template_id"].value_counts().items():
                # Accumulate.
                counts[t] = counts.get(t, 0) + n
        # Store.
        out[label] = (secs, counts)
    # Compare.
    rows = []
    # Each type.
    for t in set(out["slow"][1]) | set(out["normal"][1]):
        # Rate during slow boots.
        rs = out["slow"][1].get(t, 0) / max(out["slow"][0], 1e-9)
        # Rate during normal boots.
        rn = out["normal"][1].get(t, 0) / max(out["normal"][0], 1e-9)
        # Row.
        rows.append({"template_id": t, "slow_rate_per_min": round(60 * rs, 2), "normal_rate_per_min": round(60 * rn, 2),
                     # How much more often.
                     "lift": round(rs / rn, 2) if rn > 0 else None, "slow_count": out["slow"][1].get(t, 0)})
    # Table.
    R = pd.DataFrame(rows)
    # If any.
    if len(R):
        # Sort.
        R = R.sort_values("slow_rate_per_min", ascending=False)
    # Return.
    return R, out["slow"][0], out["normal"][0]


# Which signal separates the failure run from healthy runs?
def signal_discovery(L: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    # Rows.
    rows = []
    # Per-VM measures.
    inst_cols = [c for _, _, c, _ in PHASES] + [c for c in L.columns if c.startswith("took_")]
    # Per-minute measures.
    min_cols = ["lines", "errors", "warnings", "api_p95", "api_req", "api_404_rate", "api_5xx"]
    # Both levels.
    for level, frame, cols in [("per VM", L, inst_cols), ("per minute", minutes, min_cols)]:
        # Each measure.
        for c in cols:
            # Learn on healthy A.
            tr = frame.loc[frame.role == "train", c].dropna()
            # No data.
            if tr.empty:
                # Skip.
                continue
            # Normal.
            b = robust_stats(tr)
            # Deviations everywhere.
            z = (frame[c] - b["median"]) / b["scale"]
            # Healthy B.
            hz = z[frame.role == "holdout"].dropna()
            # Failure run.
            tz = z[frame.role == "test"].dropna()
            # Worst healthy value.
            hmax = float(hz.max()) if len(hz) else 0.0
            # The bar to beat.
            bar = max(Z_FLOOR, hmax)
            # Row.
            rows.append({"signal": c, "level": level, "label": PHASE_LABEL.get(c, c),
                         # Normal values.
                         "healthy_median": round(b["median"], 3), "healthy_p99": round(b["p99"], 3),
                         # Maximum deviations.
                         "holdout_max_z": round(hmax, 1), "test_max_z": round(float(tz.max()), 1) if len(tz) else 0.0,
                         # Points beyond anything healthy.
                         "test_points_beyond_healthy": int((tz > bar).sum()),
                         # How surprising.
                         "surprise": round(float(tz.max()) / max(hmax, 1.0), 2) if len(tz) else 0.0})
    # Rank.
    R = pd.DataFrame(rows).sort_values(["test_points_beyond_healthy", "surprise"], ascending=False)
    # Return.
    return R.reset_index(drop=True)
