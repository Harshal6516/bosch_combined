"""Log Analysis Agent (Day 1): raw log -> structured records -> baselines -> anomalies with line-numbered evidence.
    python agents/log_agent.py                    # runs HDFS, OpenStack, BGL and writes outputs/log_agent/
Detects: error spikes, early warnings (rising warn/error trend), new/rare error patterns, and tells a harmless volume
spike apart from an anomaly. Unsupervised: BGL labels are used ONLY to score the result afterwards.
"""
# Writes results.
import json
# Line formats.
import re
# Command-line dataset names.
import sys
# Timing.
import time
# Parsing timestamps.
from datetime import datetime, timezone
# Read only the first N lines.
from itertools import islice
# File paths.
from pathlib import Path

# Numeric work.
import numpy as np
# Tables.
import pandas as pd
# Drain3: learns message templates from free text.
from drain3 import TemplateMiner
# Masking rules for variable parts.
from drain3.masking import MaskingInstruction
# Its settings.
from drain3.template_miner_config import TemplateMinerConfig

# Import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# HANDOVER OUT: explanations for each finding.
import explain as X  # noqa: E402
# Guarded local LLM, only for marked-unverified guesses.
from llm_client import Client  # noqa: E402

# Repository root.
ROOT = Path(__file__).resolve().parents[1]
# Output folder.
OUT = ROOT / "outputs" / "log_agent"
# Create it.
OUT.mkdir(parents=True, exist_ok=True)
# LogHub samples.
HUB = ROOT / "loghub"

# dataset -> (files, max lines per file, time bucket)
# THE INPUTS: files, line limit and window size per dataset.
DATASETS = {
    # HDFS.
    "HDFS": ([HUB / "HDFS" / "HDFS_2k.log"], None, "1h"),
    # OpenStack.
    "OpenStack": ([ROOT / "data/raw/openstack" / f for f in ("openstack_normal1.log", "openstack_abnormal.log", "openstack_normal2.log")], None, "5min"),
    # BGL: first 400,000 lines.
    "BGL": ([ROOT / "data/raw/bgl/BGL.log"], 400_000, "1h"),
}
# OpenStack line format.
OS_LINE = re.compile(r"^(\S+) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \d+ (\w+) (\S+) (.*)$")
# HDFS line format.
HDFS_LINE = re.compile(r"^(\d{6}) (\d{6}) \d+ (\w+) ([^:]+): (.*)$")
# Anything that looks like a secret.
SECRET = re.compile(r"(?i)\b(password|passwd|token|api[_-]?key|secret)\b(\s*[=:]\s*)\S+")
# Email addresses.
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
# Map severities to a common set.
SEV = {"WARNING": "WARN", "SEVERE": "ERROR", "FAILURE": "FATAL", "CRITICAL": "FATAL", "TRACE": "ERROR"}
# Levels that mean failure.
BAD = ("ERROR", "FATAL")


# Mask secrets and emails before anything is stored or shown.
def mask(text):
    # Replace both.
    return EMAIL.sub("<EMAIL>", SECRET.sub(r"\1\2<SECRET>", text))


# STEP 1: one raw line into fields.
def parse_line(dataset, line):
    """one raw line -> dict(timestamp, service, severity, content, host, label) or None (continuation line)."""
    # HDFS.
    if dataset == "HDFS":
        # Match.
        m = HDFS_LINE.match(line)
        # Not a log record.
        if not m:
            # Skip.
            return None
        # Fields.
        d, t, lvl, comp, msg = m.groups()
        # Common shape.
        return dict(timestamp=datetime.strptime(d + t, "%y%m%d%H%M%S"), service=comp.split("$")[0], severity=SEV.get(lvl, lvl),
                    # With message.
                    content=msg, host=None, label=None)
    # OpenStack.
    if dataset == "OpenStack":
        # Match.
        m = OS_LINE.match(line)
        # Continuation line such as a traceback.
        if not m:
            # Skip.
            return None
        # Fields.
        src, ts, lvl, comp, msg = m.groups()
        # Common shape.
        return dict(timestamp=datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f"), service=src.split(".log")[0], severity=SEV.get(lvl, lvl),
                    # Drop the request prefix.
                    content=re.sub(r"^\[req-[^\]]*\] ", "", msg), host=comp, label=None)
    # BGL fields split by spaces.
    p = line.split(None, 9)                                          # BGL
    # Malformed.
    if len(p) < 10 or not p[1].isdigit():
        # Skip.
        return None
    # Common shape.
    return dict(timestamp=datetime.fromtimestamp(int(p[1]), timezone.utc).replace(tzinfo=None), service=p[7],
                # The dataset's label is kept only for scoring.
                severity=SEV.get(p[8], p[8]), content=p[9], host=p[3], label=int(p[0] != "-"))


# Template miner settings.
def miner(dataset=None):
    # New config.
    c = TemplateMinerConfig()
    # No profiling.
    c.profiling_enabled = False
    # OpenStack messages differ by one word ("VM Paused" / "VM Resumed"), so it needs a stricter, deeper tree
    # Stricter for OpenStack.
    c.drain_sim_th, c.drain_depth = (0.8, 8) if dataset == "OpenStack" else (0.5, 4)
    # Mask block ids.
    c.masking_instructions = [MaskingInstruction(r"blk_-?\d+", "BLK"),
                              # VM ids.
                              MaskingInstruction(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "ID"),
                              # IP addresses.
                              MaskingInstruction(r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", "IP"),
                              # Hex values.
                              MaskingInstruction(r"0x[0-9a-fA-F]+", "HEX"),
                              # And numbers.
                              MaskingInstruction(r"(?<![A-Za-z0-9])[-+]?\d+(\.\d+)?(?![A-Za-z0-9])", "NUM")]
    # Build it.
    return TemplateMiner(config=c)


# STEP 2: parse whole files into a table.
def structure(dataset, files, max_lines=None):
    """-> DataFrame, one row per log record, with original line numbers (lineStart..lineEnd covers continuation lines)."""
    # Miner and rows.
    tm, rows = miner(dataset), []
    # Each file.
    for f in files:
        # Open leniently.
        with open(f, encoding="utf-8", errors="replace") as fh:
            # Keep line numbers.
            for n, raw in enumerate(islice(fh, max_lines), 1):
                # Strip newline.
                raw = raw.rstrip("\n")
                # Parse.
                r = parse_line(dataset, raw)
                # Continuation line.
                if r is None:
                    # Belongs to the previous record.
                    if rows and rows[-1]["file"] == f.name:
                        # Extend its line range.
                        rows[-1]["lineEnd"] = n                       # traceback etc. belongs to the previous record
                    # Next.
                    continue
                # Mask.
                r["content"] = mask(r["content"])
                # Keep position and raw text.
                r.update(dataset=dataset, file=f.name, lineNumber=n, lineStart=n, lineEnd=n, raw=mask(raw)[:400],
                         # Assign a template.
                         cluster=tm.add_log_message(r["content"])["cluster_id"])
                # Collect.
                rows.append(r)
    # Template texts.
    templates = {c.cluster_id: c.get_template() for c in tm.drain.clusters}
    # Table.
    df = pd.DataFrame(rows)
    # Template ids.
    df["EventId"] = "E" + df.cluster.astype(str)
    # Template text.
    df["EventTemplate"] = df.cluster.map(templates)
    # Return.
    return df.drop(columns="cluster"), tm


# STEP 3: how unusual is a count against earlier windows only?
def robust_z(x, window=48, minp=6):
    """z-score of each value against the median/MAD of PAST buckets only (no look-ahead)."""
    # Shift so the current value is excluded.
    past = x.shift(1)
    # Past median.
    med = past.rolling(window, min_periods=minp).median()
    # Past spread.
    mad = (past - med).abs().rolling(window, min_periods=minp).median()
    # Floor the spread for quiet series.
    scale = np.maximum(1.4826 * mad, np.sqrt(med.clip(lower=0)) + 1)
    # alarm level in plain counts: the smallest value with z >= 4 (and at least 5 events)
    # Score, usual level and alarm level.
    return ((x - med) / scale).fillna(0), med.fillna(0), np.ceil(med + 4 * scale).fillna(5).clip(lower=5)


# Pick representative log lines.
def evidence(rows, n=5):
    # Worst severity first.
    order = rows.assign(rank=rows.severity.map({"FATAL": 0, "ERROR": 1, "WARN": 2}).fillna(3))
    # One per message type.
    order = order.sort_values(["rank", "lineNumber"]).drop_duplicates("EventId").head(n)
    # Cite file and lines.
    return [dict(file=r.file, lineStart=int(r.lineStart), lineEnd=int(r.lineEnd), timestamp=str(r.timestamp), service=r.service,
                 # With text.
                 severity=r.severity, EventId=r.EventId, text=r.content[:220]) for r in order.itertuples()]


# What counts as a "server".
def server_of(df):
    """'server' = the node for BGL, otherwise the service/component."""
    # Node for BGL, else service.
    return df.host.fillna(df.service) if df.dataset.iloc[0] == "BGL" else df.service


# Trend per server, used by the HDFS forecast and the dashboard.
def server_trends(df, bucket, top=5):
    """for the servers with most warnings/errors: trend shape, plus reason / likely meaning for their worst window."""
    # Add server and window.
    d = df.assign(server=server_of(df), win=df.timestamp.dt.floor(bucket))
    # Warnings and errors.
    bad = d[d.severity.isin(BAD + ("WARN",))]
    # Windows that have logs.
    wins = np.sort(d.win.unique())                                      # only windows that have logs (files have gaps)
    # Results.
    out = []
    # Busiest servers.
    for name, total in bad.server.value_counts().head(top).items():
        # Their lines.
        mine = bad[bad.server == name]
        # Count per window.
        series = mine.groupby("win").size().reindex(wins, fill_value=0)
        # Peak and usual.
        peak, med = series.idxmax(), float(series.median())
        # Thirds of the period.
        third = max(len(series) // 3, 1)
        # Early against late.
        first, last = series.iloc[:third].mean(), series.iloc[-third:].mean()
        # Name the shape.
        shape = ("spike" if series[peak] >= max(5, 5 * med + 5) else "rising" if last > 1.5 * first + 1
                 # Or steady.
                 else "falling" if first > 1.5 * last + 1 else "steady")
        # Which lines explain it.
        rows = mine[mine.win == peak] if shape == "spike" else mine
        # Likely meaning.
        e = X.points_to(rows)
        # Words for the shape.
        words = {"spike": f"mostly quiet, then {int(series[peak]):,} in one window on {pd.Timestamp(peak):%d %b %H:%M}",
                 # Rising.
                 "rising": f"growing: about {first:.0f} per window early, {last:.0f} late",
                 # Falling.
                 "falling": f"shrinking: about {first:.0f} per window early, {last:.0f} late",
                 # Steady.
                 "steady": f"steady at about {series.mean():.0f} per window"}[shape]
        # Thin the series.
        step = max(len(series) // 60, 1)
        # Record.
        out.append(dict(server=str(name), records=int(total), trend=shape, reason=f"{name}: {int(total):,} warnings/errors, {words}.",
                        # The series.
                        series=[int(series.iloc[i:i + step].max()) for i in range(0, len(series), step)],
                        # Drivers, meaning and evidence.
                        drivers=X.drivers(rows, 3), points_to=e, evidence=evidence(rows, 3)))
    # Return.
    return out


# STEP 4: ANOMALY DETECTION.
def detect(df, bucket):
    # Findings and timeline.
    findings, timeline = [], []
    # Assign windows.
    df = df.assign(win=df.timestamp.dt.floor(bucket))
    # When each message type first appeared.
    first_seen = df.groupby("EventId").win.min()
    # Each file has its own baseline.
    for fname, g in df.groupby("file", sort=False):                   # files are separate recordings: separate baselines
        # All windows.
        idx = pd.date_range(g.win.min(), g.win.max(), freq=bucket)
        # Counts table.
        c = pd.DataFrame(index=idx)
        # All lines.
        c["total"] = g.groupby("win").size().reindex(idx, fill_value=0)
        # Errors.
        c["errors"] = g[g.severity.isin(BAD)].groupby("win").size().reindex(idx, fill_value=0)
        # Warnings.
        c["warns"] = g[g.severity == "WARN"].groupby("win").size().reindex(idx, fill_value=0)
        # Both.
        c["bad"] = c.errors + c.warns
        # Scores for errors, bad lines and volume.
        ze, base_e, thr_e = robust_z(c.errors); zb, base_b, thr_b = robust_z(c.bad); zt, base_t, _ = robust_z(c.total)
        # the raw counts themselves must climb over three windows (an average also "rises" after one burst that is already over)
        # Rising three windows in a row.
        rising = (c.bad >= c.bad.shift(1)) & (c.bad.shift(1) >= c.bad.shift(2)) & (c.bad > c.bad.shift(2))
        # Ignore "new" patterns during the first fifth.
        warmup = idx[int(len(idx) * 0.2)] if len(idx) > 5 else idx[-1]
        # Rows per window.
        groups = {w: x for w, x in g.groupby("win")}
        # Each window.
        for i, w in enumerate(idx):
            # Its rows.
            rows, kind = groups.get(w), None
            # Timeline point.
            timeline.append(dict(t=str(w), file=fname, total=int(c.total[w]), errors=int(c.errors[w]), warns=int(c.warns[w])))
            # Empty window.
            if rows is None:
                # Skip.
                continue
            # Problem lines.
            bad_rows = rows[rows.severity.isin(BAD + ("WARN",))]

            # Helper to record a finding.
            def add(type_, sev, score, why, ev_rows, **x):
                # Main service.
                top = ev_rows.service.value_counts().index[0]
                # Servers involved.
                srv = server_of(ev_rows).value_counts()
                # Where, in words.
                where = f"{top} (mostly node {srv.index[0]})" if ev_rows.dataset.iloc[0] == "BGL" else top
                # The finding.
                findings.append(dict(type=type_, severity=sev, window_start=str(w), window_end=str(w + pd.Timedelta(bucket)),
                                     # Window, file and server.
                                     file=fname, service=top, server=srv.index[0], servers_affected=int(len(srv)),
                                     # Strength, reason and evidence.
                                     score=round(float(score), 2), why=why, evidence=evidence(ev_rows),
                                     # HANDOVER: explainability fields.
                                     **X.explain(type_, ev_rows, where=where, start=w, bucket=bucket, severity=sev,
                                                 # With recent history.
                                                 before=c.bad.iloc[max(i - 3, 0):i].tolist(), **x)))

            # Error spike.
            if ze[w] >= 4 and c.errors[w] >= 5:
                # Mark.
                kind = "spike"
                # High severity.
                add("error_spike", "High", ze[w], f"{int(c.errors[w])} errors in this window; normal is about {base_e[w]:.0f}", rows[rows.severity.isin(BAD)],
                    # With the numbers behind it.
                    observed=c.errors[w], normal=base_e[w], threshold=thr_e[w])
            # Warning spike.
            elif zb[w] >= 4 and c.bad[w] >= 5:
                # Mark.
                kind = "spike"
                # Medium.
                add("warning_spike", "Medium", zb[w], f"{int(c.bad[w])} warnings+errors; normal is about {base_b[w]:.0f}", bad_rows,
                    # Numbers.
                    observed=c.bad[w], normal=base_b[w], threshold=thr_b[w])
            # Early warning: rising but not yet a spike.
            elif rising[w] and c.bad[w] >= max(3, 1.5 * base_b[w]) and zb[w] >= 1.5:
                # Medium.
                add("early_warning", "Medium", zb[w], f"warnings+errors rising 3 windows in a row, now {int(c.bad[w])} vs normal {base_b[w]:.0f} (below spike level)", bad_rows,
                    # History.
                    observed=c.bad[w], normal=base_b[w], history=c.bad.iloc[max(i - 2, 0):i + 1].tolist())
            # Volume jump without errors.
            if zt[w] >= 4 and kind is None and c.bad[w] <= base_b[w] + 2:
                # Recorded as normal load, no alarm.
                add("normal_spike", "Info", zt[w], f"log volume jumped to {int(c.total[w])} but errors did not rise: treated as normal load, no alarm", rows,
                    # Numbers.
                    observed=c.total[w], normal=base_t[w])
            # After warm-up.
            if w > warmup:
                # Message types never seen before.
                new = bad_rows[bad_rows.EventId.map(first_seen) == w]
                # If any.
                if len(new):
                    # Finding.
                    add("new_error_pattern", "Medium" if len(new) < 20 else "High", len(new),
                        # Count of new types.
                        f"{new.EventId.nunique()} warning/error template(s) never seen before in this data", new,
                        # Numbers.
                        observed=len(new), normal=0)
    # Return.
    return findings, timeline


# Did something warn before each spike?
def lead_times(findings):
    """for each error/warning spike: was there an early_warning or new pattern on the same file shortly BEFORE it?"""
    # Lead times.
    out = []
    # Spikes.
    spikes = [f for f in findings if f["type"].endswith("_spike") and f["type"] != "normal_spike"]
    # Early signals.
    early = [f for f in findings if f["type"] in ("early_warning", "new_error_pattern")]
    # Each spike.
    for s in spikes:
        # Its time.
        t = pd.Timestamp(s["window_start"])
        # Signals in the 12 hours before, same file.
        prior = [pd.Timestamp(e["window_start"]) for e in early if e["file"] == s["file"] and
                 # Strictly before.
                 pd.Timedelta(0) < t - pd.Timestamp(e["window_start"]) <= pd.Timedelta("12h")]
        # If any.
        if prior:
            # Minutes ahead.
            s["early_signal_minutes_before"] = int((t - max(prior)).total_seconds() // 60)
            # Keep.
            out.append(s["early_signal_minutes_before"])
    # Summary.
    return dict(spikes=len(spikes), spikes_with_earlier_signal=len(out), median_lead_min=int(np.median(out)) if out else None)


# Check the parser against LogHub's hand-checked sample.
def parser_check(dataset):
    """grouping accuracy of our Drain3 setup against LogHub's hand-checked 2k sample."""
    # The answer file.
    gold = pd.read_csv(HUB / dataset / f"{dataset}_2k.log_structured.csv")
    # Same miner.
    tm = miner(dataset)
    # Our grouping.
    pred = [tm.add_log_message(c)["cluster_id"] for c in gold.Content.astype(str)]
    # Attach.
    gold = gold.assign(pred=pred)
    # True group sizes.
    gsize = gold.groupby("EventId").size()
    # Lines grouped exactly right.
    ok = sum(len(g) for _, g in gold.groupby("pred") if g.EventId.nunique() == 1 and gsize[g.EventId.iloc[0]] == len(g))
    # Accuracy.
    return round(ok / len(gold), 3)


# THE AGENT'S LIFECYCLE for one dataset.
def analyse(name):
    # Settings.
    files, max_lines, bucket = DATASETS[name]
    # Start timer.
    t0 = time.time()
    # Parse.
    df, tm = structure(name, files, max_lines)
    # Detect.
    findings, timeline = detect(df, bucket)
    # Each finding.
    for f in findings:
        # Tag dataset.
        f["dataset"] = name
    # Severity order.
    rank = {"High": 0, "Medium": 1, "Low": 2, "Info": 3}
    # Worst first.
    findings.sort(key=lambda f: (rank[f["severity"]], -f["score"]))
    # Number them.
    for i, f in enumerate(findings, 1):
        # Stable ids.
        f["id"] = f"{name}-{i}"
    # Optional LLM guess for unknown causes, marked unverified.
    X.add_llm_hypotheses(findings, Client())
    # Problem lines.
    top = df[df.severity.isin(BAD + ("WARN",))]
    # The summary record.
    summary = dict(
        # Size.
        dataset=name, lines=int(df.lineEnd.sub(df.lineStart).add(1).sum()), records=len(df), files=[f.name for f in files],
        # Time range.
        time_range=[str(df.timestamp.min()), str(df.timestamp.max())], bucket=bucket,
        # Services.
        services={k: int(v) for k, v in df.service.value_counts().head(10).items()},
        # Severities.
        severity={k: int(v) for k, v in df.severity.value_counts().items()},
        # Templates and parser accuracy.
        templates=int(df.EventId.nunique()), parser_grouping_accuracy_2k=parser_check(name),
        # Top problem messages.
        top_error_templates=[dict(EventId=e, template=t, count=int(n)) for (e, t), n in
                             # Counted.
                             top.groupby(["EventId", "EventTemplate"]).size().sort_values(ascending=False).head(8).items()],
        # Samples for the dashboard.
        sample=[dict(raw=r.raw, lineNumber=int(r.lineNumber), timestamp=str(r.timestamp), service=r.service, severity=r.severity,
                     # With template.
                     EventId=r.EventId, EventTemplate=r.EventTemplate, content=r.content[:200],
                     # And extracted parameters.
                     params=[p.value for p in (tm.extract_parameters(r.EventTemplate, r.content, exact_matching=False) or [])][:6],
                     # And position.
                     dataset=name, file=r.file, lineStart=int(r.lineStart), lineEnd=int(r.lineEnd))
                # One per template.
                for r in df.drop_duplicates("EventId").head(8).itertuples()],
        # Findings by type.
        findings_by_type={k: int(v) for k, v in pd.Series([f["type"] for f in findings]).value_counts().items()},
        # Findings, trends and timeline.
        early_warning=lead_times(findings), findings=findings[:200], server_trends=server_trends(df, bucket), timeline=timeline, seconds=None)
    # BGL only: score against its labels, after detection.
    if name == "BGL":                                                 # labels used only here, to score the detector
        # Labelled alerts per window.
        alerts = df[df.label == 1].groupby(df.timestamp.dt.floor(bucket)).size()
        # Large bursts.
        bursts = set(str(t) for t in alerts[alerts >= 50].index)
        # Flagged windows.
        flagged = set(f["window_start"] for f in findings if f["type"] != "normal_spike")
        # Windows with alerts.
        with_alert = set(str(t) for t in alerts.index)
        # Quiet volume spikes.
        quiet = set(f["window_start"] for f in findings if f["type"] == "normal_spike") - flagged
        # Scores.
        summary["evaluation"] = dict(
            # Quiet spikes and how many held alerts.
            normal_spike_windows=len(quiet), normal_spike_windows_with_real_alerts=len(quiet & with_alert),
            # Bursts caught.
            labelled_alert_bursts=len(bursts), bursts_flagged=len(bursts & flagged),
            # Recall.
            burst_recall=round(len(bursts & flagged) / max(len(bursts), 1), 3), flagged_windows=len(flagged),
            # Flagged windows with alerts.
            flagged_windows_with_real_alerts=len(flagged & with_alert),
            # Precision.
            precision=round(len(flagged & with_alert) / max(len(flagged), 1), 3),
            # Base rate.
            share_of_all_windows_with_alerts=round(len(with_alert) / max(len(timeline), 1), 3))
    # Duration.
    summary["seconds"] = round(time.time() - t0, 1)
    # HANDOVER OUT: outputs/log_agent/<dataset>.json for Correlation, Advisor, Evaluator and UI.
    json.dump(summary, open(OUT / f"{name}.json", "w", encoding="utf-8"), default=str)
    # HANDOVER OUT: parsed lines, with the label removed.
    df.drop(columns="label").to_parquet(OUT / f"{name}_structured.parquet")
    # Return.
    return summary


# Entry point.
if __name__ == "__main__":
    # Chosen datasets, or all.
    for name in sys.argv[1:] or DATASETS:
        # Analyse.
        s = analyse(name)
        # Print size.
        print(f"\n{name}: {s['lines']} lines, {s['records']} records, {s['templates']} templates, {s['seconds']}s, "
              # And parser accuracy.
              f"parser accuracy(2k)={s['parser_grouping_accuracy_2k']}")
        # Findings.
        print("  findings:", s["findings_by_type"], "| early warning:", s["early_warning"])
        # If scored.
        if "evaluation" in s:
            # Print.
            print("  evaluation:", s["evaluation"])
        # Two examples.
        for f in s["findings"][:2]:
            # First evidence line.
            e = f["evidence"][0]
            # Print.
            print(f"  [{f['severity']}] {f['type']} {f['window_start']} {f['service']}: {f['why']} | {e['file']}:{e['lineStart']} {e['text'][:80]}")
