"""Correlation Agent: groups related anomalies into incidents, orders them, and names a root-cause CANDIDATE.
    python agents/correlation.py            # writes outputs/incidents_corr/<dataset>.json
Two signals are linked when they are close in time AND share something: the same server or service, a service that calls the
other (OpenStack request path), the same rack (BGL), the same VM / data block / address, or the same kind of cause.
This is co-occurrence, not proof of causation. Datasets are never linked to each other.
"""
# Standard library: counters used to find service pairs and shared addresses.
import collections
# Reads detector results and writes incident files as JSON.
import json
# Regular expressions pick request IDs, VM IDs, block IDs and IP addresses out of log text.
import re
# Used to extend Python's import path below.
import sys
# File paths that work on Windows and Linux.
from pathlib import Path

# Tables and timestamps: all time arithmetic uses pandas Timestamps and Timedeltas.
import pandas as pd

# Let this script import its sibling agent modules when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# HANDOVER IN: the Evaluator's trust gate decides which ML models may contribute alarms.
import evaluator as E  # noqa: E402
# HANDOVER IN: the rule table (causes.json) that turns a log message into a likely cause.
import explain as X  # noqa: E402
# HANDOVER IN: the Log Analysis Agent's line parser and secret masking, reused so both read logs the same way.
import log_agent as L  # noqa: E402
# HANDOVER OUT: every incident built here asks the Recommendation Agent for actions.
import recommend as R  # noqa: E402

# Repository root, two levels above this file.
ROOT = Path(__file__).resolve().parents[1]
# Where this agent writes its result: one incidents file per dataset.
OUT = ROOT / "outputs" / "incidents_corr"
# Create the output folder on the first run.
OUT.mkdir(parents=True, exist_ok=True)
# Cache for the service dependency map; filled the first time it is needed.
DEPENDS = None      # service pairs that call each other, learned from the real logs on first use
# What counts as a shared "thing" between two alarms: HDFS block, VM UUID or IP address.
ENTITY = re.compile(r"blk_-?\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|(?:\d{1,3}\.){3}\d{1,3}")


# Learn which services call each other from real traffic instead of hand-writing a map.
def learn_depends(files=None, min_requests=50):
    """service pairs that handled the same request id, read from raw OpenStack logs."""
    # request id -> set of services that logged it.
    seen = {}
    # Read every raw OpenStack log (or the files passed in).
    for f in files or sorted((ROOT / "data" / "raw" / "openstack").glob("openstack_*.log")):
        # Open leniently: one bad byte must not stop the run.
        with open(f, encoding="utf-8", errors="replace") as fh:
            # One line at a time, so large files do not need much memory.
            for line in fh:
                # Pull the service name and the request id from the line.
                s, r = re.match(r"(nova-\w+)\.log", line), re.search(r"\[(req-[0-9a-f-]{36})", line)
                # Only lines that have both are useful.
                if s and r:
                    # Remember that this service took part in this request.
                    seen.setdefault(r[1], set()).add(s[1])
    # Count, per pair of services, how many requests they handled together.
    pairs = collections.Counter(frozenset((a, b)) for v in seen.values() for a in v for b in v if a < b)
    # Keep pairs seen often enough to be a real dependency, not a coincidence.
    return {p: n for p, n in pairs.items() if n >= min_requests}


# Lazy accessor so the raw logs are only scanned if a comparison actually needs the map.
def depends():
    # The cache lives at module level.
    global DEPENDS
    # First call only.
    if DEPENDS is None:
        # Learn the pairs once and keep just the pairs.
        DEPENDS = set(learn_depends())
    # Every later call returns the cached set.
    return DEPENDS


# THE CORE RELATION: why do two alarms belong to the same incident? Returns the reasons.
def links(a, b):
    """-> list of reasons why two signals belong together (empty = unrelated)."""
    # Alarms from different datasets are different systems.
    if a["dataset"] != b["dataset"]:
        # So they are never linked.
        return []
    # Collect every reason that applies; the dashboard shows them on the arrows.
    out = []
    # Reason 1: both alarms are on the same server.
    if a["server"] == b["server"]:
        # Record it.
        out.append("same server")
    # Reason 2: one service calls the other (learned from shared request IDs).
    elif frozenset((a["service"], b["service"])) in depends():
        # Record it.
        out.append("one service calls the other")
    # Reason 3 (BGL only): both nodes sit in the same rack; the first three characters name the rack.
    elif a["dataset"] == "BGL" and a["server"][:3] == b["server"][:3]:
        # Record it.
        out.append("same rack")
    # Reason 4: both log lines mention the same block, VM or address.
    shared = a["entities"] & b["entities"]
    # If anything overlaps.
    if shared:
        # Name what is shared, so the explanation reads naturally.
        out.append(f"same {'data block' if next(iter(shared)).startswith('blk') else 'VM or address'}")
    # Reason 5: both look like the same kind of fault; vague categories do not count.
    if a["category"] == b["category"] and a["category"] not in ("unknown", "error trace", "crash dump"):
        # Record it with the category name.
        out.append(f"same kind of cause ({a['category']})")
    # An empty list means "unrelated".
    return out


# Turn a flat stream of alarms into incidents (a chain, built in time order).
def group(signals, gap):
    """chain signals in time order into incidents; a signal joins an incident it is linked to and that is still 'open'."""
    # Open and closed incidents so far.
    incidents = []
    # Process alarms oldest first, as they would have arrived.
    for s in sorted(signals, key=lambda x: x["start"]):
        # Try to attach this alarm to an existing incident.
        for inc in incidents:
            # Join only if it is close in time (within the gap) AND linked to at least one alarm already inside.
            if s["start"] - inc["end"] <= gap and any(links(s, m) for m in inc["signals"]):
                # Add the alarm to that incident.
                inc["signals"].append(s)
                # The incident now lasts at least until this alarm ends.
                inc["end"] = max(inc["end"], s["end"])
                # Stop searching: an alarm belongs to one incident.
                break
        # Runs only if no incident accepted the alarm.
        else:
            # Start a new incident with this alarm as its first member.
            incidents.append(dict(signals=[s], start=s["start"], end=s["end"]))
    # Hand the groups to the describe step.
    return incidents


# Build the picture of evidence behind the root-cause candidate.
def evidence_graph(sig, root, limit=10):
    """what supports the root-cause candidate: signals (who saw what, when), the log line behind each, and why they are linked."""
    # Show the earliest and strongest alarms only; a graph of a thousand boxes is unreadable.
    shown = sorted(sig, key=lambda s: (s["start"], -s["strength"]))[:limit]
    # The candidate itself must always be visible.
    if root not in shown:
        # If it fell outside the cut, put it in and drop the last one.
        shown = [root] + shown[:limit - 1]
        # Keep time order.
        shown.sort(key=lambda s: s["start"])
    # Graph = boxes (nodes) plus arrows (edges).
    nodes, edges = [], []
    # One pass over the alarms that will be shown.
    for i, s in enumerate(shown):
        # A box for the alarm: what it is, where, when, which agent saw it.
        nodes.append(dict(id=f"s{i}", type="signal", label=s["what"], server=s["server"], agent=s.get("source", "?"), at=str(s["start"]),
                          # Mark the root candidate so the dashboard can outline it.
                          severity=s["severity"], root=s is root))
        # If the alarm has a log line behind it.
        if s["lines"]:
            # Take the first cited line.
            l = s["lines"][0]
            # A box for the log line, labelled file:line so a person can check it.
            nodes.append(dict(id=f"l{i}", type="line", label=f"{l['file']}:{l['lineStart']}", text=l.get("text", "")[:200], server=s["server"]))
            # Arrow from the line to the alarm it supports.
            edges.append(dict(source=f"l{i}", target=f"s{i}", why="cited by", minutes=0))
        # Look backwards for the closest earlier alarm this one is related to.
        for j in range(i - 1, -1, -1):                      # nearest earlier signal it is linked to
            # Reuse the same linking rules; stop at the first match.
            if why := links(shown[j], s):
                # Arrow from the earlier alarm to this one, labelled with the reasons.
                edges.append(dict(source=f"s{j}", target=f"s{i}", why=", ".join(why),
                                  # Minutes between the two, shown on the arrow.
                                  minutes=int((s["start"] - shown[j]["start"]).total_seconds() // 60)))
                # One parent per alarm is enough.
                break
    # Also report how many alarms were hidden, so the picture is not mistaken for everything.
    return dict(nodes=nodes, edges=edges, signals_shown=len(shown), signals_total=len(sig))


# Turn one group of alarms into the incident record every later step reads.
def describe(inc, dataset, n):
    # All alarms in the group.
    sig = inc["signals"]
    # Strength of the loudest alarm.
    top = max(s["strength"] for s in sig)
    # Alarms at least a quarter as strong; weak strays cannot become the root cause.
    strong = [s for s in sig if s["strength"] >= 0.25 * top] or sig             # weak stray alarms never become root cause
    # Root-cause candidate: the earliest strong alarm, strongest first on ties.
    root = min(strong, key=lambda s: (s["start"], -s["strength"]))
    # First strong alarm seen on each server.
    firsts = {}
    # Walk in time order.
    for s in sorted(strong, key=lambda x: x["start"]):
        # Keep only the first per server.
        firsts.setdefault(s["server"], s)
    # The spread: which server, how many minutes after the root candidate.
    chain = [dict(server=k, after_minutes=int((v["start"] - root["start"]).total_seconds() // 60)) for k, v in firsts.items()]
    # Arrows between servers in the order they were hit.
    edges = []
    # Those first alarms, in order.
    order = list(firsts.values())
    # Pair each server with the next one.
    for a, b in zip(order, order[1:]):
        # Record the hop and its delay.
        edges.append(dict(source=a["server"], target=b["server"], minutes=int((b["start"] - a["start"]).total_seconds() // 60),
                          # Say why the two are linked, or that only timing connects them.
                          why=links(a, b) or ["close in time"]))
    # The most serious alarm decides the incident's category and meaning.
    worst = max(sig, key=lambda s: ({"High": 2, "Medium": 1}.get(s["severity"], 0), s["strength"]))
    # High if any alarm was High, or if the fault spread to 20 or more servers.
    severity = "High" if any(s["severity"] == "High" for s in sig) or len(firsts) >= 20 else "Medium"
    # Up to six cited log lines, earliest first.
    lines = [l for s in sorted(strong, key=lambda x: x["start"]) for l in s["lines"][:2]][:6]
    # Does the incident involve more than one server?
    many = len(firsts) > 1
    # How many servers alarmed in the very first window.
    at_start = sum(c["after_minutes"] == 0 for c in chain)
    # If several did, the logs cannot tell which was first; say so instead of guessing.
    tied = at_start > 1                                   # several servers in the very first window: order unknown
    # Plain-English summary: counts and time span.
    summary = (f"{len(sig)} related alarm(s) on {len(firsts)} server(s) between {inc['start']:%d %b %H:%M} and {inc['end']:%H:%M}. "
               # When there is a tie, state it.
               + (f"{at_start} servers alarmed in the same first window, so none can be called first." if tied
                  # Otherwise name where it started and where it went next.
                  else f"It showed up first on {root['server']} and then on {', '.join(c['server'] for c in chain[1:4])}."
                  # Single-server incidents need no order.
                  if many else f"All on {root['server']}."))
    # The block, VM or address mentioned by the most alarms.
    shared = collections.Counter(e for s in sig for e in s["entities"]).most_common(1)
    # If most alarms name the same one, that is the best lead.
    if many and shared and shared[0][1] >= max(3, 0.8 * len(sig)):
        # Add it to the summary.
        summary += f" {shared[0][1]} of {len(sig)} alarms name {shared[0][0]}: look there first."
    # HANDOVER OUT: the incident record (read by API, dashboard, Advisor, health board and indexer).
    return dict(id=f"{dataset}-INC{n}", dataset=dataset, start=str(inc["start"]), end=str(inc["end"]), severity=severity,
                # Servers involved, summary text and the root-cause candidate.
                servers=list(firsts), summary=summary, root_cause=root["server"],
                # Which agents saw it, and the evidence graph.
                agents=sorted({s.get("source", "?") for s in sig}), graph=evidence_graph(sig, root),
                # Number of tied servers, used by the Advisor when asked what failed first.
                tied=at_start if tied else 0,
                # How much to trust the root cause, in words.
                root_cause_note=("listed first only because the log windows tie; not shown to be the cause" if tied
                                 # Normal case: a candidate, not proof.
                                 else "earliest strong signal among linked servers; a candidate, not proven" if many
                                 # One server only.
                                 else "only one server involved"),
                # Category, likely meaning, spread and server-to-server arrows.
                category=worst["category"], meaning=worst["meaning"], chain=chain, edges=edges,
                # Timeline of what happened.
                timeline=[dict(at=str(s["start"]), server=s["server"], what=s["what"], severity=s["severity"])
                          # Oldest first, capped at twelve entries.
                          for s in sorted(sig, key=lambda x: x["start"])][:12],
                # HANDOVER: ask the Recommendation Agent what to do, giving it the evidence lines and severity.
                evidence=lines, actions=R.recommend(lines, driver="recent errors", category=worst["category"], level=severity,
                                               # State that this describes something that happened; it is not a forecast.
                                               basis="seen in the logs (an incident that happened, not a forecast)"))


# Load the Log Analysis Agent's findings for one dataset.
def log_signals(name):
    # HANDOVER IN: outputs/log_agent/<dataset>.json.
    s = json.load(open(ROOT / "outputs" / "log_agent" / f"{name}.json", encoding="utf-8"))
    # Return alarms plus the allowed time gap: two of that dataset's windows.
    return signals_from(s["findings"], name), 2 * pd.Timedelta(s["bucket"])


# Convert findings into the common "signal" shape every source must produce.
def signals_from(findings, name):
    # Signals collected from this source.
    out = []
    # One finding at a time.
    for f in findings:
        # A volume spike without errors is normal load.
        if f["type"] == "normal_spike":
            # Do not raise it.
            continue
        # The common fields: dataset and time window.
        out.append(dict(dataset=name, start=pd.Timestamp(f["window_start"]), end=pd.Timestamp(f["window_end"]),
                        # Where it happened and what kind of fault it looks like.
                        server=str(f["server"]), service=f["service"], category=f["points_to"]["category"],
                        # IDs and addresses found in its lines (used for linking), and a capped strength.
                        entities={m for e in f["evidence"] for m in ENTITY.findall(e["text"])}, strength=float(min(f["score"], 50)),
                        # Severity, evidence lines and readable wording.
                        severity=f["severity"], lines=f["evidence"], what=f["story"]["what"], meaning=f["points_to"]["cause"],
                        # Name of the agent that produced it.
                        source="Log Analysis"))
    # Hand back the converted signals.
    return out


# Gate shared with the Evaluator.
def trusted(stem):
    """same gate as the Evaluator: a model that does not beat chance on its own test set adds nothing."""
    # A model may contribute only if it has results and beats chance on its own test set.
    return (E.OUT / f"{stem}_findings.jsonl").exists() and E.skill(stem) >= E.MIN_W


# Stream a model's positive results.
def flagged(stem):
    """a model's anomalies. Its 'label' field is never read."""
    # Open the model's findings file.
    with open(E.OUT / f"{stem}_findings.jsonl", encoding="utf-8") as fh:
        # Line by line: some files are large.
        for line in fh:
            # Cheap text check before parsing JSON.
            if '"is_anomaly": true' in line:
                # Yield the anomaly records one at a time.
                yield json.loads(line)


# Choose the most informative cause for a set of log lines.
def meaning_of(texts, fallback):
    # Match each line against the rules; ignore noise rules with zero weight.
    rules = [r for r in map(X.rule_for, texts) if r and r["weight"] > 0]
    # The heaviest rule wins.
    r = max(rules, key=lambda r: r["weight"], default=None)
    # Return category, issue and cause, or "unknown" with a fallback sentence.
    return (r["category"], r["issue"], r["cause"]) if r else ("unknown", fallback, fallback)


# Alarms from team model D (BGL line classifier). `before` hides the future when replaying a case.
def team_signals_bgl(before=None):
    """D's line model: its flagged lines, with time and node read from BGL.log, one signal per node and hour."""
    # Failing the trust gate means no signals at all.
    if not trusted("D_bgl_line"):
        # Contribute nothing.
        return []
    # Line numbers the model flagged.
    wanted = {f["line_start"] for f in flagged("D_bgl_line")}
    # Group container, and the last line we need to read.
    groups, last = {}, max(wanted, default=0)
    # Go back to the raw log for the time and node of those lines.
    with open(ROOT / "data" / "raw" / "bgl" / "BGL.log", encoding="utf-8", errors="replace") as fh:
        # Count lines so numbers match the model's.
        for n, raw in enumerate(fh, 1):
            # Past the last flagged line.
            if n > last:
                # Stop reading early.
                break
            # Not flagged by the model.
            if n not in wanted:
                # Skip it.
                continue
            # Parse with the same parser as the Log Analysis Agent.
            r = L.parse_line("BGL", raw.rstrip("\n"))
            # Skip unreadable lines, and anything at or after the replay cut-off.
            if r is None or (before is not None and r["timestamp"] >= before):
                # Skip.
                continue
            # One signal per node per hour, not one per line.
            groups.setdefault((r["host"], pd.Timestamp(r["timestamp"]).floor("1h")), []).append(
                # Keep the citation: file, line number, time, service.
                dict(file="BGL.log", lineStart=n, lineEnd=n, timestamp=str(r["timestamp"]), service=r["service"],
                     # Severity and the masked message text.
                     severity=r["severity"], text=L.mask(r["content"])[:200]))
    # Signals to return.
    out = []
    # Oldest groups first.
    for (node, _), lines in sorted(groups.items(), key=lambda kv: kv[0][1]):
        # Work out the likely cause from the lines.
        cat, issue, cause = meaning_of([l["text"] for l in lines], "Lines the D line model classes as alerts")
        # Common signal shape: dataset, time span and node.
        out.append(dict(dataset="BGL", start=pd.Timestamp(lines[0]["timestamp"]), end=pd.Timestamp(lines[-1]["timestamp"]), server=node,
                        # Service, category and shared addresses.
                        service=lines[0]["service"], category=cat, entities={m for l in lines for m in ENTITY.findall(l["text"])},
                        # More flagged lines means stronger; 50 or more is High.
                        strength=float(min(len(lines), 50)), severity="High" if len(lines) >= 50 else "Medium", lines=lines[:5],
                        # Readable description, labelled with its source.
                        what=f"{issue} ({len(lines)} line(s) flagged)", meaning=cause, source="D line model"))
    # Return model D's signals.
    return out


# Alarms from team model C (HDFS block sessions).
def team_signals_hdfs():
    """C's session models: flagged blocks that also appear in the HDFS log the Log Analysis Agent reads."""
    # Parsed HDFS lines written by the Log Analysis Agent.
    path = ROOT / "outputs" / "log_agent" / "HDFS_structured.parquet"
    # Only models that pass the gate.
    stems = [s for s in ("C_hdfs_lstm", "C_hdfs_pca") if trusted(s)]
    # Nothing trusted, or the Log Analysis Agent has not run.
    if not stems or not path.exists():
        # Contribute nothing.
        return []
    # Load the parsed lines.
    df = pd.read_parquet(path)
    # block id -> its log rows.
    blocks = {}
    # Walk the rows.
    for r in df.itertuples():
        # Each block mentioned by this row.
        for b in set(re.findall(r"blk_-?\d+", r.content)):
            # Index the row under that block.
            blocks.setdefault(b, []).append(r)
    # Blocks that a trusted model flagged and that appear in our log.
    hit = {f["unit_id"] for s in stems for f in flagged(s) if f["unit_id"] in blocks}
    # Signals to return.
    out = []
    # Stable order.
    for b in sorted(hit):
        # All rows for the flagged block.
        rows = blocks[b]
        # Likely cause from those rows.
        cat, issue, cause = meaning_of([r.content for r in rows], "Unusual event order for this data block")
        # Common signal shape with the block as the "server".
        out.append(dict(dataset="HDFS", start=min(r.timestamp for r in rows), end=max(r.timestamp for r in rows), server=b,
                        # The block id is what links it to other alarms.
                        service=rows[0].service, category=cat, entities={b}, strength=10.0, severity="Medium",
                        # Cite up to three of its lines.
                        lines=[dict(file=r.file, lineStart=int(r.lineStart), lineEnd=int(r.lineEnd), timestamp=str(r.timestamp),
                                    # With service, severity and text.
                                    service=r.service, severity=r.severity, text=r.content[:200]) for r in rows[:3]],
                        # Label the source model.
                        what=f"{issue} (block flagged by C)", meaning=cause, source="C HDFS models"))
    # Return model C's signals.
    return out


# Everything beyond the Log Analysis Agent for BGL.
def bgl_signals(before=None):
    # HANDOVER IN: serious alerts from the per-rack detector (imported late to avoid a circular import).
    from anomaly_detector.to_signals import signals as rack_signals
    # Model D plus the rack detector.
    return team_signals_bgl(before) + rack_signals(before)


# HANDOVER IN: slow VM boots from the OpenStack Timing Agent.
def openstack_signals():
    """the timing detector's boot-step alerts (outputs/openstack_timing.json). Its labels are not used here."""
    # Its result file.
    p = ROOT / "outputs" / "openstack_timing.json"
    # Timing agent has not run.
    if not p.exists():
        # Contribute nothing.
        return []
    # Load its alerts.
    r = json.load(open(p, encoding="utf-8"))
    # Convert each alert into the common signal shape.
    return [dict(dataset="OpenStack", start=pd.Timestamp(a["at"]), end=pd.Timestamp(a["at"]), server="nova-compute",
                 # The VM id lets it link to log lines about the same VM.
                 service="nova-compute", category="slow boot", entities={a["instance_id"]}, strength=float(min(a["observed_s"], 50)),
                 # High if another slow boot followed.
                 severity="High" if a["followed_by"] else "Medium", lines=a["lines"],
                 # Readable description with the measured seconds.
                 what=f"VM boot step took {a['observed_s']} s against a usual {r['healthy_median_s']} s",
                 # Meaning states what is not known.
                 meaning="The compute host is slow to start a VM. The logs do not say why.", source="OpenStack timing")
            # One signal per alert.
            for a in r["alerts"]]


# Registry: which extra alarm sources each dataset has. Adding a detector means adding it here.
TEAM = {"BGL": bgl_signals, "HDFS": team_signals_hdfs, "OpenStack": openstack_signals}


# The whole correlation lifecycle for one dataset: group, rank, describe.
def correlate(signals, gap, dataset):
    # Step 1: chain alarms into incidents.
    groups = [g for g in group(signals, gap)]
    # Step 2: rank. Incidents confirmed by more agents come first.
    ranked = sorted(groups, key=lambda g: (-len({s.get("source") for s in g["signals"]}),
                                           # Then High severity or wide spread, then number of servers.
                                           -(max(s["severity"] == "High" for s in g["signals"]) or len({s["server"] for s in g["signals"]}) >= 20), -len({s["server"] for s in g["signals"]}),
                                           # Then number of alarms, then earliest.
                                           -len(g["signals"]), g["start"]))
    # Step 3: describe each one, numbering them by rank.
    return [describe(g, dataset, i) for i, g in enumerate(ranked, 1)]


# Entry point when the orchestrator runs this agent.
if __name__ == "__main__":
    # Each dataset is correlated on its own.
    for name in ("BGL", "OpenStack", "HDFS"):
        # Start with the Log Analysis Agent's alarms and the time gap.
        sig, gap = log_signals(name)
        # Add the other detectors' alarms.
        sig += TEAM[name]() if name in TEAM else []
        # Group, rank and describe.
        incs = correlate(sig, gap, name)
        # HANDOVER OUT: outputs/incidents_corr/<dataset>.json.
        json.dump(incs, open(OUT / f"{name}.json", "w", encoding="utf-8"), default=str)
        # Count alarms per source for the console log.
        by = pd.Series([s["source"] for s in sig]).value_counts().to_dict()
        # Report how many incidents were seen by two or more agents.
        print(f"{name}: {len(sig)} alarms {by} -> {len(incs)} incidents; {sum(len(i['agents']) > 1 for i in incs)} seen by 2+ agents; "
              # And the widest one.
              f"largest on {max((len(i['servers']) for i in incs), default=0)} server(s)")
    # Record which service dependencies were found in the logs.
    links_seen = [dict(link=" <-> ".join(sorted(p)), requests=n) for p, n in learn_depends().items()]
    # Save them for the dashboard.
    json.dump(dict(dependencies=links_seen), open(OUT / "metrics.json", "w"))
    # Print them.
    print("service links found in the logs:", links_seen)
