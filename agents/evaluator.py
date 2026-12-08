"""Evaluator agent (skeleton, deterministic). Reads every agent's findings, weights them by measured skill, fuses ONLY within
one dataset, delegates localisation (fetch original lines), and writes diagnoses with cited evidence.
    python agents/evaluator.py [--llm]
`narrative()` is a rule template; with --llm the local model (Ollama, rules as fallback) may reword it from the cited
evidence only; `validate()` rejects any diagnosis citing a line that does not exist.
"""
# Command-line options.
import argparse
# Grouping and counting.
import collections
# Dataclass helpers for the shared Finding record.
import dataclasses as dc
# Reads metrics and writes diagnoses.
import json
# Pulls numbers out of evidence notes.
import re
# Import path.
import sys
# File paths.
from pathlib import Path

# Weighted averages.
import numpy as np
# Tables of original log lines.
import pandas as pd

# The shared Finding format lives in the training folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
# And sibling agents are importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# HANDOVER IN: the common record every ML model writes, and the output folder.
from common import OUT, read_findings  # noqa: E402
# HANDOVER OUT: plain-English "why" for each diagnosis.
from explain import explain_diagnosis  # noqa: E402

# findings file stem -> metrics name (agent name inside the file can differ from the metrics file)
# Registry of models: findings file name -> the file holding its test metrics.
REG = {"A_openstack_seq_kalaki": "A_openstack_seq_kalaki", "A_openstack_seq": "A_openstack_seq",
       # Models B, C and D.
       "B_openstack_ts": "B_ts_iforest", "C_hdfs_pca": "C_hdfs_pca", "C_hdfs_lstm": "C_hdfs_lstm", "D_bgl_line": "D_bgl_line"}
# THE TRUST GATE: a model must beat chance by at least this much to count.
MIN_W = 0.10          # agents below this skill are shown but never fused (e.g. loghub sequences: ceiling)
# Fallback actions per driving signal.
ACTIONS = {"cpu": "scale out compute / evict noisy workloads", "mem": "free memory, check leaks, restart the service if it keeps growing",
           # For latency and error signals.
           "latency_ms": "add workers or shed load, check DB connection pool", "errors": "inspect service logs, restart if errors persist"}
# Service name -> logger prefix.
COMP = {"nova-api": "nova.api", "nova-compute": "nova.compute", "nova-scheduler": "nova.scheduler"}


# How good is a model, measured on its own test set?
def skill(stem):
    """0..1 = how far PR-AUC beats the base rate. Measured on TEST by the training scripts, not assumed."""
    # Its metrics file.
    p = OUT / f"{REG[stem]}_metrics.json"
    # No measurement.
    if not p.exists():
        # No trust.
        return 0.0
    # Load the metrics.
    m = json.load(open(p))
    # Chance level = share of failures in the test set.
    base = m["n_pos"] / max(m["n"], 1)
    # Skill = how far PR-AUC rises above chance, from 0 to 1.
    return float(max(0.0, ((m.get("pr_auc") or 0) - base) / (1 - base)))


# HANDOVER IN: read every model's findings with its skill.
def load():
    # Only models whose findings file exists.
    return {s: (skill(s), read_findings(OUT / f"{s}_findings.jsonl")) for s in REG if (OUT / f"{s}_findings.jsonl").exists()}


# Combine models that looked at the same thing.
def fuse(agents):
    """group by (dataset, level, unit_id); NEVER across datasets. score = skill-weighted mean over reliable agents."""
    # (dataset, level, unit) -> what each model said.
    units = collections.defaultdict(list)
    # Each model.
    for stem, (w, fs) in agents.items():
        # Each of its findings.
        for f in fs:
            # File it under the thing it describes.
            units[(f.dataset, f.level, f.unit_id)].append((stem, w, f))
    # Combined candidates.
    out = []
    # Each unit.
    for (ds, lv, uid), v in units.items():
        # Keep only trusted models.
        rel = [x for x in v if x[1] >= MIN_W]
        # Nothing trusted flagged it.
        if not rel or not any(f.is_anomaly for _, _, f in rel):
            # Drop it.
            continue
        # Their scores.
        sc = [f.score for _, _, f in rel]
        # Combined score is the skill-weighted mean.
        out.append(dict(dataset=ds, level=lv, unit=uid, score=float(np.average(sc, weights=[w for _, w, _ in rel])),
                        # Who flagged it and who stayed silent.
                        agents=[s for s, _, f in rel if f.is_anomaly], silent=[s for s, _, f in rel if not f.is_anomaly],
                        # Mark disagreement instead of averaging it away.
                        disagreement=bool(any(f.is_anomaly for *_, f in rel) and not all(f.is_anomaly for *_, f in rel)),
                        # Remember which models were ignored as too weak.
                        findings=[f for _, _, f in rel], ignored=[s for s, w, _ in v if w < MIN_W]))
    # many calibrated scores saturate at 1.00: break ties by how many agents agree, then by the raw surprise / z-score
    # Tie-breaker: how surprised the model was.
    raw = lambda c: max((float(x) for f in c["findings"] for e in f.evidence for x in re.findall(r"(?:surprise|\|z\|)=([\d.]+)", e.get("note") or "")), default=0.0)
    # Rank: more models agreeing, then score, then surprise.
    return sorted(out, key=lambda c: (-len(c["agents"]), -round(c["score"], 3), -raw(c)))


# Cache of loaded line tables.
_tables = {}


# Load a table once.
def table(name):
    # Not cached yet.
    if name not in _tables:
        # Where it would be.
        p = OUT / name
        # Load it, or remember that it does not exist.
        _tables[name] = pd.read_parquet(p) if p.exists() else None
    # Return it.
    return _tables[name]


# Find the exact original log lines for a candidate.
def localise(c):
    """Delegate: fetch the ORIGINAL lines for a candidate and rank by template rarity. Returns [] when no line map exists."""
    # Its first finding.
    f = c["findings"][0]
    # Line-level models already carry the line.
    if f.level == "line":
        # Use it.
        return [dict(file=f.file, line=e["line"], text=e["text"], rarity=None) for e in f.evidence if e.get("line")]
    # Session models give event positions.
    if f.level == "session" and f.dataset == "openstack":            # A (Kalaki): event position -> original line
        # Map position -> line.
        t = table("session_lines_kalaki.parquet")
        # No map.
        if t is None:
            # Return nothing rather than guess.
            return []
        # Lines found.
        out = []
        # Each piece of evidence.
        for e in f.evidence:
            # Parse the event position.
            m = re.match(r"event#(\d+) id=(\d+) surprise=([\d.]+)", e.get("note", ""))
            # Look up that position.
            r = t[(t.seq_id == f.unit_id) & (t.pos == int(m.group(1)))] if m else t.iloc[0:0]
            # If found.
            if len(r):
                # First match.
                r = r.iloc[0]
                # Cite file, line and text.
                out.append(dict(file=r.file, line=int(r.line_no), text=r.text[:200], rarity=None, surprise=float(m.group(3))))
        # Return them.
        return out
    # Window models give a line range.
    if f.file and f.line_start:                                   # real OpenStack window -> raw line range
        # The parsed OpenStack table.
        t = table("openstack_parsed.parquet")
        # Not available.
        if t is None:
            # No lines.
            return []
        # Lines in that range.
        d = t[(t.file == f.file) & t.line_no.between(f.line_start, f.line_end)]
        # Which file.
        src = f.file
    # Anything else.
    else:
        # No line map: cite nothing.
        return []                                                   # sessions (C): no raw-line map yet. Do not invent one.
    # Template frequencies.
    p = table("openstack_parsed.parquet")
    # Rare templates are more informative.
    freq = p.tpl.value_counts() if p is not None else pd.Series(dtype=int)
    # Keep the five rarest lines.
    d = d.assign(r=[1 / np.log2(2 + freq.get(x, 0)) for x in d.tpl]).sort_values("r", ascending=False).head(5)
    # Return them with their rarity.
    return [dict(file=src, line=int(x.line_no), text=x.msg[:200], rarity=round(float(x.r), 3)) for x in d.itertuples()]


# How strong a window alarm is.
def strength(c):
    """peak level-shift |z| of the window (slope-only evidence = a drift/recovery blip, not a failure)."""
    # Level-shift z-scores in its evidence.
    z = [float(e["note"].split("=")[1]) for f in c["findings"] for e in f.evidence
         # Ignore slope-only blips.
         if "|z|=" in e["note"] and not e["note"].split()[0].endswith("_slope")]
    # The largest.
    return max(z, default=0.0)


# Root-cause candidate across services for window alarms.
def root_cause(cands, gap_min=15, rel=0.25):
    """Among alarm windows overlapping in time across services, the earliest STRONG one is the root-cause candidate.
    Strong = level-shift strength >= rel * the strongest window in the burst; this stops a weak stray alarm that happens
    to fire a few minutes earlier from stealing the label (it did for S4)."""
    # Window alarms in time order.
    w = sorted([c for c in cands if c["level"] == "window" and c["findings"][0].ts_start], key=lambda c: c["findings"][0].ts_start)
    # Bursts of alarms, and the current one.
    groups, cur = [], []
    # Each alarm.
    for c in w:
        # Its start.
        s = pd.Timestamp(c["findings"][0].ts_start)
        # More than 15 minutes after the burst began?
        if cur and (s - pd.Timestamp(cur[0]["findings"][0].ts_start)) > pd.Timedelta(minutes=gap_min):
            # Close the burst and start a new one.
            groups.append(cur); cur = []
        # Add to the current burst.
        cur.append(c)
    # The last one.
    if cur:
        # Keep it.
        groups.append(cur)
    # Each burst.
    for g in groups:
        # Strongest alarm.
        top = max(strength(c) for c in g)
        # Earliest of the strong ones wins.
        strong = [c for c in g if strength(c) >= rel * top] or g
        # Its service is the candidate.
        rc = strong[0]["unit"].split("|")[0]
        # How many services were involved.
        n = len({c["unit"].split("|")[0] for c in g})
        # Label every alarm in the burst.
        for c in g:
            # With the candidate.
            c["root_cause"] = rc
            # And say it is a heuristic.
            c["root_cause_note"] = f"earliest strong alarm in a {n}-service burst (heuristic)"
    # Return the candidates.
    return cands


# Rule-written explanation (the LLM may later reword it).
def narrative(c, lines):
    # The signal that drove the alarm.
    top = next((e["note"].split()[0] for f in c["findings"] for e in f.evidence if e["note"]), None)
    # A matching action.
    act = ACTIONS.get(top, "investigate the cited evidence")
    # Root cause, if known.
    rc = f" Root cause candidate: {c['root_cause']} ({c['root_cause_note']})." if "root_cause" in c else ""
    # Warn when trusted models disagree.
    dis = " Reliable agents DISAGREE; verify manually." if c["disagreement"] else ""
    # One readable sentence.
    return f"{c['dataset']} {c['level']} {c['unit']} flagged by {', '.join(c['agents'])} (score {c['score']:.2f}).{rc}{dis} Suggested action: {act}."


# Safety check on citations.
def validate(d):
    """every cited line must exist in its source table"""
    # Every cited line.
    for l in d["lines"]:
        # For OpenStack, it must exist in a source table.
        if d["dataset"] == "openstack":
            # Look it up.
            ok = any(t is not None and ((t.file == l["file"]) & (t.line_no == l["line"])).any()
                     # In either table.
                     for t in (table("openstack_parsed.parquet"), table("session_lines_kalaki.parquet")))
        # BGL lines carry their own text.
        else:
            # Accept.
            ok = True                                               # BGL lines cite their own finding evidence
        # One bad citation.
        if not ok:
            # Rejects the diagnosis.
            return False
    # All citations exist.
    return True


# THE LIFECYCLE: fuse, rank, localise, explain, validate.
def diagnose(agents, top=5):
    # Combine models and add root-cause candidates.
    cands = root_cause(fuse(agents))
    # Group by dataset.
    by_ds = collections.defaultdict(list)
    # Each candidate.
    for c in cands:
        # File it.
        by_ds[c["dataset"]].append(c)
    # Diagnoses.
    out = []
    # Per dataset.
    for ds, cs in by_ds.items():
        # Only the top five.
        for c in cs[:top]:
            # Fetch their lines.
            lines = localise(c)
            # The diagnosis record.
            d = dict(dataset=ds, level=c["level"], unit=c["unit"], score=round(c["score"], 3), agents=c["agents"], silent=c["silent"],
                     # Including ignored models and disagreement.
                     ignored_unreliable=c["ignored"], disagreement=c["disagreement"], root_cause=c.get("root_cause"), lines=lines,
                     # Evidence and the rule-written text.
                     evidence=[e for f in c["findings"] for e in f.evidence][:6], text=narrative(c, lines))
            # Check citations.
            d["citations_valid"] = validate(d)
            # Add why and what it could point to.
            d["why"], d["points_to"] = explain_diagnosis(d)
            # Keep it.
            out.append(d)
    # Return diagnoses and candidates.
    return out, cands


# Entry point.
if __name__ == "__main__":
    # Option: reword with the local model.
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", action="store_true", help="rewrite diagnosis text with the local model")
    # Read options.
    a = ap.parse_args()
    # Load model findings.
    agents = load()
    # Show each model's skill.
    print({s: f"skill={w:.2f} n={len(fs)}" for s, (w, fs) in agents.items()})
    # Build diagnoses.
    ds, _ = diagnose(agents)
    # If any model exists.
    if agents:
        # HANDOVER OUT: agent_trust.json, read by the orchestrator, Correlation, API and slides.
        json.dump([dict(agent=s, skill=round(w, 2), used=w >= MIN_W, findings=len(fs)) for s, (w, fs) in agents.items()],
                  # File to write.
                  open(OUT / "agent_trust.json", "w"))
    # Optional rewording.
    if a.llm:
        # The guarded LLM client.
        from llm_client import Client
        # Create it.
        cl = Client()
        # Each diagnosis.
        for d in ds:
            # Keep the rule text too, and record who wrote the shown text.
            r = cl.explain(d); d["text_rules"], d["text"], d["text_source"], d["flagged_injections"] = d["text"], r["text"], r["source"], r["flagged_injections"]
        # Report which source was used.
        print("llm sources:", collections.Counter(d["text_source"] for d in ds), "| log:", cl.log[-5:])
    # HANDOVER OUT: outputs/diagnoses.jsonl.
    with open(OUT / "diagnoses.jsonl", "w", encoding="utf-8") as f:
        # One diagnosis per line.
        for d in ds:
            # Write it.
            f.write(json.dumps(d, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    # Console preview.
    for d in ds[:12]:
        # With citation status.
        print(f"- [{d['dataset']}/{d['level']}] {d['text']} cites={len(d['lines'])} valid={d['citations_valid']}")
    # Total written.
    print(f"{len(ds)} diagnoses -> {OUT / 'diagnoses.jsonl'}")
