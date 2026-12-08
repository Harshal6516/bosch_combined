"""OpenStack timing agent -> outputs/openstack_timing.json
    python -m agents.openstack_timing.run        (from agents/ on sys.path: python agents/openstack_timing/run.py)
Learns each VM boot phase on healthy run A, checks false alarms on unseen healthy run B, then replays the failure run.
The 4 labelled VMs are used only to score. Also reads API latency and host RAM / vCPU out of the log messages.
"""
# Writes the result file.
import json
# Import path.
import sys
# File paths.
from pathlib import Path

# Time series handling.
import pandas as pd

# Repository root.
ROOT = Path(__file__).resolve().parents[2]
# Import the agents folder.
sys.path.insert(0, str(ROOT / "agents"))
# The detection methods.
from openstack_timing import detectors as D  # noqa: E402
# Signal extraction from message text.
from openstack_timing import signals as S  # noqa: E402
# Parser for the three OpenStack recordings and the failure list.
from openstack_timing.ingest import load_labels, load_openstack  # noqa: E402
# Message templates.
from openstack_timing.templates import mine_templates  # noqa: E402

# Where the recordings are.
RAW = ROOT / "data" / "raw" / "openstack"
# HANDOVER OUT: read by Correlation, Prediction, the Advisor, the API and the slides.
OUT = ROOT / "outputs" / "openstack_timing.json"
# The honest note shown beside the result.
NOTE = ("Real OpenStack logs with {n} injected failures, so these scores rest on very few cases. Limits are learned on "
        # The hand-set gate sizes are stated.
        "healthy run A; the gate sizes ({z:g} deviations, {s:g} s, {rel:.0%}) were set by hand, and the boot step was "
        # As is how the boot step was chosen.
        "singled out after looking at the failure run.")


# How uncertain is a share measured on very few cases?
def wilson(k, n, z=1.96):
    """95% interval for a share measured on n cases: how little a handful of cases can tell."""
    # No cases.
    if not n:
        # Anything is possible.
        return [0.0, 1.0]
    # Observed share and a correction term.
    p, d = k / n, 1 + z * z / n
    # Wilson interval centre and half-width.
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    # Clipped to 0..1.
    return [round(max(mid - half, 0.0), 3), round(min(mid + half, 1.0), 3)]


# Cite the log lines of one VM in a time range.
def lines_of(df, instance, start, end, n=4):
    # That VM, in the window, first four.
    d = df[(df.instance_id == instance) & df.ts.between(start, end)].head(n)
    # File and line number for each.
    return [dict(file=r.file, lineStart=int(r.line_no), lineEnd=int(r.line_no), service=r.service, severity=r.level,
                 # With text and time.
                 text=r.content[:220], timestamp=str(r.ts)) for r in d.itertuples()]


# Readings over time for one run.
def series(api, res, role):
    """per-minute API p95 and host use for one run, thinned to at most 120 points."""
    # 95th percentile API response time per minute.
    p95 = api[api.role == role].set_index("ts").rt.resample("1min").quantile(0.95).dropna()
    # Peak RAM and CPU use per minute.
    host = res[res.role == role].set_index("ts")[["ram_pct", "vcpu_pct"]].resample("1min").max().dropna()
    # At most about 120 points.
    thin = lambda s: [round(float(v), 3) for v in s.iloc[::max(len(s) // 120, 1)]]
    # Return the three series.
    return dict(api_p95_s=thin(p95), ram_pct=thin(host.ram_pct), vcpu_pct=thin(host.vcpu_pct))


# THE LIFECYCLE: parse, learn normal, detect, score, publish.
def run():
    # Load healthy A (learn), healthy B (check) and the failure run (test).
    df, _ = load_openstack(RAW)
    # Turn messages into event types.
    df, _ = mine_templates(df)
    # Which VMs really failed; used only for scoring.
    labels = load_labels(RAW)
    # API latency and host resources read out of the messages.
    api, res = S.api_requests(df), S.resource_views(df)
    # Rebuild each VM's life as timed steps.
    L = S.lifecycles(df, labels)
    # Per-minute counts for the comparison methods.
    minutes = S.minute_frame(df, api)
    # VMs of the failure run.
    test = L[L.role == "test"]
    # Hours in each run.
    hours = {r: (g.ts.max() - g.ts.min()).total_seconds() / 3600 for r, g in df.groupby("role")}
    # Learn normal duration of each step from healthy A only.
    base = D.phase_baselines(L)
    # Flag steps far slower than normal.
    flags, worst, _, _ = D.timing_detector(L, base)
    # Watchdog: alert as soon as the expected next event is overdue.
    W, limit = D.watchdog(L, base)
    # Which boots were slow.
    slow = L.image_to_boot > limit
    # Did another slow boot follow soon?
    bursts, _ = D.burst_precursor(L, slow, limit)

    # Comparison method 1: error and warning spikes.
    m, _ = D.error_spike_detector(minutes)
    # Comparison method 2: Isolation Forest on message counts.
    forest, _ = D.iforest_detector(S.template_minute_matrix(df))
    # Score all three the same way.
    board = [D.score(name, L, hits, healthy, hours["holdout"], how) for name, hits, healthy, how in (
        # Method 1's hits.
        ("Error / warning spikes", D._instance_hits(test, m[(m.role == "test") & m.alert].minute),
         # And its false alarms on healthy B.
         int(m[m.role == "holdout"].alert.sum()), "any ERROR line, or warnings far above normal"),
        # Method 2's hits.
        ("Template counts + Isolation Forest", D._instance_hits(test, forest[(forest.role == "test") & forest.alert].minute),
         # And its false alarms.
         int(forest[forest.role == "holdout"].alert.sum()), "unusual message mix per minute"),
        # Our method.
        ("Boot-step timing", set(test.index[flags[test.index]]), int(flags[L.role == "holdout"].sum()),
         # And what it means.
         "a VM phase much slower than on healthy run A"))]

    # Alerts to publish.
    alerts = []
    # Each watchdog alert in the failure run, in time order.
    for r in W[W.role == "test"].sort_values("alert_ts").itertuples():
        # Its follow-up information.
        nxt = bursts[bursts.instance_id == r.instance_id].iloc[0]
        # Seconds until the next slow boot.
        wait = nxt.warning_before_next_s
        # The alert: VM, time, observed seconds.
        alerts.append(dict(instance_id=r.instance_id, at=str(r.alert_ts), observed_s=round(r.phase_seconds, 1),
                           # How early, and whether it was a real failure.
                           lead_vs_boot_s=round(r.lead_vs_boot_s, 1), labelled=bool(r.labeled_failure),
                           # Whether more followed.
                           followed_by=int(nxt.followed_by), next_after_s=round(wait[0]) if wait else None,
                           # Cited log lines.
                           lines=lines_of(df, r.instance_id, r.image_ts, r.spawned_ts)))
    # Healthy VMs.
    healthy = L[L.role.isin(["train", "holdout"])]
    # Resources in the failure run.
    near = res[res.role == "test"]
    # API latency by run.
    api_q = api.groupby("role").rt.quantile(0.95)
    # Resources in healthy runs.
    hr = res[res.role != "test"]
    # Real failures caught.
    caught = int((test.labeled_failure & flags[test.index]).sum())
    # The result record.
    out = dict(
        # The uncertainty of the catch rate.
        recall_interval=wilson(caught, len(labels)),
        # Note, VM counts and the alarm level.
        note=NOTE.format(n=len(labels), z=D.Z_FLOOR, s=D.MIN_EXCESS_S, rel=D.MIN_EXCESS_REL), vms=int(len(L)), healthy_vms=int(len(healthy)), limit_s=round(limit, 1),
        # Healthy median and number of failures.
        healthy_median_s=round(base["image_to_boot"]["median"], 1), failures=int(len(labels)),
        # Caught and flagged.
        caught=caught, flagged=int(flags[test.index].sum()),
        # False alarms, method comparison and alerts.
        holdout_alarms=int(flags[L.role == "holdout"].sum()), board=board, alerts=alerts,
        # Burst behaviour.
        followed=dict(of=len(alerts), followed=sum(a["followed_by"] > 0 for a in alerts)),
        # API latency healthy against failure.
        host=dict(api_p95_healthy_s=round(float(api_q.drop("test").max()), 3), api_p95_failure_s=round(float(api_q["test"]), 3),
                  # RAM.
                  ram_healthy_max=round(float(hr.ram_pct.max()), 1), ram_failure_max=round(float(near.ram_pct.max()), 1),
                  # CPU.
                  vcpu_healthy_max=round(float(hr.vcpu_pct.max()), 1), vcpu_failure_max=round(float(near.vcpu_pct.max()), 1),
                  # Time series.
                  series=series(api, res, "test")))
    # Ensure the folder exists.
    OUT.parent.mkdir(exist_ok=True)
    # HANDOVER OUT: outputs/openstack_timing.json.
    json.dump(out, open(OUT, "w", encoding="utf-8"), default=str)
    # Return it.
    return out


# Entry point.
if __name__ == "__main__":
    # Run.
    r = run()
    # Print the headline.
    print(f"caught {r['caught']} of {r['failures']}, flagged {r['flagged']}, healthy-run alarms {r['holdout_alarms']}, "
          # And host readings.
          f"alerts followed by another {r['followed']}, host {({k: v for k, v in r['host'].items() if k != 'series'})}")
    # Each alert.
    for a in r["alerts"]:
        # One line each.
        print(" ", a["at"][:19], a["instance_id"][:8], a["observed_s"], "s lead", a["lead_vs_boot_s"], "labelled", a["labelled"])
