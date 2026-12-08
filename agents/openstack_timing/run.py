"""OpenStack timing agent -> outputs/openstack_timing.json
    python -m agents.openstack_timing.run        (from agents/ on sys.path: python agents/openstack_timing/run.py)
Learns each VM boot phase on healthy run A, checks false alarms on unseen healthy run B, then replays the failure run.
The 4 labelled VMs are used only to score. Also reads API latency and host RAM / vCPU out of the log messages.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agents"))
from openstack_timing import detectors as D  # noqa: E402
from openstack_timing import signals as S  # noqa: E402
from openstack_timing.ingest import load_labels, load_openstack  # noqa: E402
from openstack_timing.templates import mine_templates  # noqa: E402

RAW = ROOT / "data" / "raw" / "openstack"
OUT = ROOT / "outputs" / "openstack_timing.json"
NOTE = ("Real OpenStack logs with {n} injected failures, so these scores rest on very few cases. Limits are learned on "
        "healthy run A; the gate sizes ({z:g} deviations, {s:g} s, {rel:.0%}) were set by hand, and the boot step was "
        "singled out after looking at the failure run.")


def wilson(k, n, z=1.96):
    """95% interval for a share measured on n cases: how little a handful of cases can tell."""
    if not n:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(mid - half, 0.0), 3), round(min(mid + half, 1.0), 3)]


def lines_of(df, instance, start, end, n=4):
    d = df[(df.instance_id == instance) & df.ts.between(start, end)].head(n)
    return [dict(file=r.file, lineStart=int(r.line_no), lineEnd=int(r.line_no), service=r.service, severity=r.level,
                 text=r.content[:220], timestamp=str(r.ts)) for r in d.itertuples()]


def series(api, res, role):
    """per-minute API p95 and host use for one run, thinned to at most 120 points."""
    p95 = api[api.role == role].set_index("ts").rt.resample("1min").quantile(0.95).dropna()
    host = res[res.role == role].set_index("ts")[["ram_pct", "vcpu_pct"]].resample("1min").max().dropna()
    thin = lambda s: [round(float(v), 3) for v in s.iloc[::max(len(s) // 120, 1)]]
    return dict(api_p95_s=thin(p95), ram_pct=thin(host.ram_pct), vcpu_pct=thin(host.vcpu_pct))


def run():
    df, _ = load_openstack(RAW)
    df, _ = mine_templates(df)
    labels = load_labels(RAW)
    api, res = S.api_requests(df), S.resource_views(df)
    L = S.lifecycles(df, labels)
    minutes = S.minute_frame(df, api)
    test = L[L.role == "test"]
    hours = {r: (g.ts.max() - g.ts.min()).total_seconds() / 3600 for r, g in df.groupby("role")}
    base = D.phase_baselines(L)
    flags, worst, _, _ = D.timing_detector(L, base)
    W, limit = D.watchdog(L, base)
    slow = L.image_to_boot > limit
    bursts, _ = D.burst_precursor(L, slow, limit)

    m, _ = D.error_spike_detector(minutes)
    forest, _ = D.iforest_detector(S.template_minute_matrix(df))
    board = [D.score(name, L, hits, healthy, hours["holdout"], how) for name, hits, healthy, how in (
        ("Error / warning spikes", D._instance_hits(test, m[(m.role == "test") & m.alert].minute),
         int(m[m.role == "holdout"].alert.sum()), "any ERROR line, or warnings far above normal"),
        ("Template counts + Isolation Forest", D._instance_hits(test, forest[(forest.role == "test") & forest.alert].minute),
         int(forest[forest.role == "holdout"].alert.sum()), "unusual message mix per minute"),
        ("Boot-step timing", set(test.index[flags[test.index]]), int(flags[L.role == "holdout"].sum()),
         "a VM phase much slower than on healthy run A"))]

    alerts = []
    for r in W[W.role == "test"].sort_values("alert_ts").itertuples():
        nxt = bursts[bursts.instance_id == r.instance_id].iloc[0]
        wait = nxt.warning_before_next_s
        alerts.append(dict(instance_id=r.instance_id, at=str(r.alert_ts), observed_s=round(r.phase_seconds, 1),
                           lead_vs_boot_s=round(r.lead_vs_boot_s, 1), labelled=bool(r.labeled_failure),
                           followed_by=int(nxt.followed_by), next_after_s=round(wait[0]) if wait else None,
                           lines=lines_of(df, r.instance_id, r.image_ts, r.spawned_ts)))
    healthy = L[L.role.isin(["train", "holdout"])]
    near = res[res.role == "test"]
    api_q = api.groupby("role").rt.quantile(0.95)
    hr = res[res.role != "test"]
    caught = int((test.labeled_failure & flags[test.index]).sum())
    out = dict(
        recall_interval=wilson(caught, len(labels)),
        note=NOTE.format(n=len(labels), z=D.Z_FLOOR, s=D.MIN_EXCESS_S, rel=D.MIN_EXCESS_REL), vms=int(len(L)), healthy_vms=int(len(healthy)), limit_s=round(limit, 1),
        healthy_median_s=round(base["image_to_boot"]["median"], 1), failures=int(len(labels)),
        caught=caught, flagged=int(flags[test.index].sum()),
        holdout_alarms=int(flags[L.role == "holdout"].sum()), board=board, alerts=alerts,
        followed=dict(of=len(alerts), followed=sum(a["followed_by"] > 0 for a in alerts)),
        host=dict(api_p95_healthy_s=round(float(api_q.drop("test").max()), 3), api_p95_failure_s=round(float(api_q["test"]), 3),
                  ram_healthy_max=round(float(hr.ram_pct.max()), 1), ram_failure_max=round(float(near.ram_pct.max()), 1),
                  vcpu_healthy_max=round(float(hr.vcpu_pct.max()), 1), vcpu_failure_max=round(float(near.vcpu_pct.max()), 1),
                  series=series(api, res, "test")))
    OUT.parent.mkdir(exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), default=str)
    return out


if __name__ == "__main__":
    r = run()
    print(f"caught {r['caught']} of {r['failures']}, flagged {r['flagged']}, healthy-run alarms {r['holdout_alarms']}, "
          f"alerts followed by another {r['followed']}, host {({k: v for k, v in r['host'].items() if k != 'series'})}")
    for a in r["alerts"]:
        print(" ", a["at"][:19], a["instance_id"][:8], a["observed_s"], "s lead", a["lead_vs_boot_s"], "labelled", a["labelled"])
