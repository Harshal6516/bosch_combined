"""Run the whole multi-agent workflow end to end and record what each agent did.
    python agents/run_demo.py              # logs -> anomalies -> evaluator -> incidents -> forecasts -> one traced story
    python agents/run_demo.py --publish    # also send results through Kafka into Elasticsearch (Docker must be running)
    python agents/run_demo.py --story      # only rebuild the traced story
-> outputs/workflow.json (steps, counts, seconds) and outputs/story_BGL.json
"""
# Reads and writes the workflow record.
import json
# Runs another script inside this same process.
import runpy
# Checks whether Kafka is listening.
import socket
# Used elsewhere for separate processes.
import subprocess
# Arguments passed to agents.
import sys
# Times each step.
import time
# Prints full errors without stopping the workflow.
import traceback
# File paths.
from pathlib import Path
# Types the shared graph state.
from typing import TypedDict

# Time arithmetic for the traced story.
import pandas as pd
# THE ORCHESTRATOR: LangGraph's graph builder and its start and end markers.
from langgraph.graph import END, START, StateGraph

# Import sibling agents.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Used to build the end-to-end story.
import correlation as C  # noqa: E402
# Parser reused by the story.
import log_agent as L  # noqa: E402
# Knows what each step needs before it runs.
import preflight  # noqa: E402

# Repository root.
ROOT = Path(__file__).resolve().parents[1]
# All results go here.
OUT = ROOT / "outputs"
# The full BGL log.
RAW = ROOT / "data" / "raw" / "bgl" / "BGL.log"
# The story looks one week back.
HISTORY = pd.Timedelta("7D")


# THE SHARED STATE passed from node to node.
class State(TypedDict, total=False):
    # What every agent did.
    done: list                      # one record per agent that has had its turn
    # Which models passed the trust gate.
    trusted: list                   # detectors that passed the Evaluator's trust gate


# Read a result file.
def load(path):
    # From outputs/.
    return json.load(open(OUT / path, encoding="utf-8"))


# Read only the BGL lines inside a time window.
def read_slice(start, end):
    """BGL lines with start <= time < end, parsed, keeping their line number in the original file."""
    # Window edges in seconds.
    lo, hi = start.timestamp(), end.timestamp()          # naive pandas timestamps are read as UTC, like the parser
    # Parsed rows.
    rows = []
    # Open the log.
    with open(RAW, encoding="utf-8", errors="replace") as fh:
        # Keep original line numbers.
        for n, raw in enumerate(fh, 1):
            # Only the first fields are needed to check time.
            p = raw.split(None, 2)
            # Outside the window.
            if len(p) < 3 or not p[1].isdigit() or not lo <= int(p[1]) < hi:
                # Skip.
                continue
            # Parse the line.
            r = L.parse_line("BGL", raw.rstrip("\n"))
            # If readable.
            if r:
                # Mask secrets.
                r["content"] = L.mask(r["content"])
                # Keep its position for citation.
                r.update(dataset="BGL", file=RAW.name, lineNumber=n, lineStart=n, lineEnd=n, raw=L.mask(raw.rstrip("\n"))[:400])
                # Collect.
                rows.append(r)
    # As a table.
    df = pd.DataFrame(rows)
    # Template miner.
    tm = L.miner("BGL")
    # Message type per line.
    ids = [tm.add_log_message(c)["cluster_id"] for c in df.content]
    # Type id -> pattern.
    templates = {c.cluster_id: c.get_template() for c in tm.drain.clusters}
    # Attach both.
    return df.assign(EventId=[f"E{i}" for i in ids], EventTemplate=[templates[i] for i in ids])


# Follow ONE real forecast through every agent, as proof of integration.
def build_story():
    """follow one forecast that came true through every agent. A missing link is reported, never filled in."""
    # The Prediction Agent's output.
    risk = load("risk/BGL.json")
    # Forecasts that came true.
    came_true = [f for f in risk["forecasts"] if f["happened"]]
    # None did.
    if not came_true:
        # Nothing to trace.
        raise RuntimeError("no BGL forecast came true: nothing to trace")
    # Take the most confident one.
    fc = max(came_true, key=lambda f: f["probability"])
    # Its midplane and time.
    mid, at = fc["server"], pd.Timestamp(fc["at"])
    # Its horizon in hours.
    horizon = pd.Timedelta(hours=int(fc["horizon"].split()[1]))
    # Load the week before and the horizon after.
    df = read_slice(at - HISTORY, at + horizon)
    # Agents may only see the past.
    past = df[df.timestamp < at]                                          # agents see nothing after the forecast time
    # Lines of this midplane.
    mine = past.host.str.startswith(mid)

    # HANDOVER: run detection on the past only.
    findings, _ = L.detect(past, "1h")
    # Is a finding on this midplane?
    on_mid = lambda f: str(f["server"]).startswith(mid)
    # Findings in the last day, excluding harmless spikes.
    recent = [f for f in findings if f["type"] != "normal_spike" and at - pd.Timestamp(f["window_end"]) <= pd.Timedelta("24h")]
    # Those on the midplane.
    near = [f for f in recent if on_mid(f)]
    # Say where they were found.
    scope = f"on {mid}"
    # None there.
    if not near:
        # Fall back and say so.
        near, scope = recent, f"elsewhere in the system (none on {mid} itself)"
    # Keep the three most recent.
    near = sorted(near, key=lambda f: (f["window_start"], f["score"]), reverse=True)[:3]

    # HANDOVER: same signal sources as the real correlation, limited to before the forecast.
    signals = C.signals_from(findings, "BGL") + [s for s in C.TEAM["BGL"](before=at) if s["start"] >= at - HISTORY]
    # HANDOVER: correlate them.
    incidents = C.correlate(signals, pd.Timedelta("2h"), "BGL")
    # Incidents touching the midplane recently.
    touching = [i for i in incidents if any(s.startswith(mid) for s in i["servers"]) and at - pd.Timestamp(i["end"]) <= pd.Timedelta("24h")]
    # The latest one, if any.
    incident = max(touching, key=lambda i: i["end"], default=None)

    # Only now look at the future, to check the outcome.
    after = df[(df.timestamp >= at) & df.host.str.startswith(mid) & (df.label == 1)]
    # Citation helper.
    line = lambda r: dict(file=r.file, lineStart=int(r.lineNumber), lineEnd=int(r.lineNumber), severity=r.severity,
                          # File, line, severity, text and time.
                          text=r.content[:200], timestamp=str(r.timestamp))
    # Recent bad lines on the midplane.
    bad = past[mine & past.severity.isin(L.BAD + ("WARN",))]
    # The story record.
    story = dict(
        # Where and when.
        server=mid, as_of=str(at),
        # State how the case was picked: it came true.
        selection=dict(rule="picked because it came true", came_true=len(came_true), shown=len(risk["forecasts"]),
                       # And how often forecasts come true overall.
                       came_true_by_tier=risk["metrics"]["came_true_by_tier"]),
        # Replay note.
        note="Replay of real BGL logs. Nothing after the forecast time is used until the last step.",
        # Step 1: logs.
        logs=dict(agent="Log Analysis Agent (parsing)", read=len(past), from_line=int(past.lineNumber.min()),
                  # Range read.
                  to_line=int(past.lineNumber.max()), on_server=int(mine.sum()), event_types=int(past.EventId.nunique()),
                  # Sample lines.
                  lines=[line(r) for r in bad.tail(4).itertuples()]),
        # Step 2: anomalies.
        anomalies=dict(agent="Log Analysis Agent (detection)", total=len(findings), scope=scope, items=near,
                       # Report a missing link instead of inventing one.
                       missing=None if near else "no anomaly flagged in the 24 hours before the forecast"),
        # Step 3: incident.
        incident=dict(agent="Correlation Agent", total=len(incidents), item=incident,
                      # Incidents seen by two or more agents.
                      agreed=[i["summary"] for i in incidents if len(i["agents"]) > 1],
                      # Missing link, if any.
                      missing=None if incident else f"no incident involving {mid} in the 24 hours before the forecast"),
        # Step 4: the forecast.
        prediction=dict(agent="Prediction Agent", item=fc, metrics=dict(precision=risk["metrics"]["model"]["precision"],
                        # With its measured quality.
                        came_true_by_tier=risk["metrics"]["came_true_by_tier"])),
        # Step 5: what really happened.
        outcome=dict(agent="Check against BGL's own labels", failed=bool(len(after)), alerts=len(after),
                     # Minutes until the first alert.
                     first_after_minutes=int((after.timestamp.min() - at).total_seconds() // 60) if len(after) else None,
                     # The lines that show it.
                     lines=[line(r) for r in after.head(3).itertuples()]))
    # HANDOVER OUT: outputs/story_BGL.json.
    json.dump(story, open(OUT / "story_BGL.json", "w", encoding="utf-8"), default=str)
    # Return it.
    return story


# Each count_ function reads an agent's own output to prove it produced something.
def count_logs():
    # Log Analysis results.
    s = [load(f"log_agent/{d}.json") for d in L.DATASETS]
    # Anomalies and lines.
    return f"{sum(sum(x['findings_by_type'].values()) for x in s):,} anomalies in {sum(x['lines'] for x in s):,} lines"


# Which models the Evaluator trusted.
def trusted_detectors():
    # Its file.
    p = OUT / "agent_trust.json"
    # Names of used models.
    return [a["agent"] for a in load("agent_trust.json") if a["used"]] if p.exists() else []


# Rack detector summary.
def count_rack():
    # From the shared scorecard.
    r = load("scorecard_bgl.json")["rows"]["rack detector, all alerts"]
    # Readable line.
    return f"{r['alerts_per_day']} alerts/day, {r['detected_recall']:.0%} of failures detected, precision {r['precision']:.0%}"


# OpenStack timing summary.
def count_timing():
    # Its output.
    r = load("openstack_timing.json")
    # Readable line.
    return f"caught {r['caught']} of {r['failures']} injected VM failures, {r['holdout_alarms']} alarms on the healthy run"


# Evaluator output.
def count_eval():
    # Count diagnoses.
    return f"{sum(1 for _ in open(OUT / 'diagnoses.jsonl', encoding='utf-8'))} diagnoses"


# Correlation output.
def count_corr():
    # Count incidents.
    return f"{sum(len(load(f'incidents_corr/{d}.json')) for d in ('BGL', 'OpenStack', 'HDFS'))} incidents"


# Prediction output.
def count_pred():
    # Count forecasts.
    return f"{sum(len(load(f'risk/{d}.json')['forecasts']) for d in ('BGL', 'OpenStack', 'HDFS'))} risk forecasts"


# Lab prediction output.
def count_lab():
    # Its metrics.
    m = load("risk/Lab.json")["metrics"]["model"]
    # Readable line.
    return f"warned before {m['warned_before']} of {m['failures']} lab failures"


# Recommendations live inside incidents and forecasts.
def count_actions():
    # Collect forecasts that exist.
    items = [x for d in ("BGL", "OpenStack", "Lab") if (OUT / f"risk/{d}.json").exists() for x in load(f"risk/{d}.json")["forecasts"]]
    # And incidents that exist.
    items += [x for d in ("BGL", "OpenStack", "HDFS") if (OUT / f"incidents_corr/{d}.json").exists() for x in load(f"incidents_corr/{d}.json")]
    # Count actions.
    return f"{sum(len(x['actions']) for x in items)} actions with reasons"


# Grader output.
def count_grader():
    # Scorecard.
    c = load("scorecard.json")
    # Scores that dropped.
    bad = sum(s["dropped"] for s in c["scores"])
    # Mention drift if flagged.
    return f"{len(c['scores'])} scores, {bad} below baseline" + ("; drift flagged" if c["drift"] and c["drift"]["drifted"] else "")


# Coverage output.
def count_coverage():
    # Scenario rows.
    rows = load("coverage.json")["scenarios"]
    # Covered and partial.
    return f"{sum(r['status'] == 'covered' for r in rows)} of {len(rows)} scenarios covered, {sum(r['status'] == 'partial' for r in rows)} partial"


# Story output.
def count_story():
    # The story.
    s = load("story_BGL.json")
    # Did the failure happen?
    return f"{s['server']}: " + ("failure came true" if s["outcome"]["failed"] else "no failure followed")


# Run record output.
def count_record():
    # Manifest.
    m = load("manifest.json")
    # Cards and commit.
    return f"{len(m['cards'])} model cards at commit {m['commit']}"


# (agent, what it does, section of the dashboard, script and arguments, how to count its output)
# THE WORKFLOW DEFINITION: add an agent by adding one row here. Order matters: detectors, then judging, correlating, predicting, checking.
STEPS = [
    # Step 1.
    ("Log Analysis Agent", "reads raw logs, flags anomalies", "anomalies", ["agents/log_agent.py"], count_logs),
    # Step 2.
    ("BGL Rack Detector", "each rack against its own last 24 h", "anomalies", ["agents/bgl_stage.py"], count_rack),
    # Step 3.
    ("OpenStack Timing Agent", "finds VM boot steps that are too slow", "anomalies", ["agents/openstack_timing/run.py"], count_timing),
    # Step 4.
    ("Evaluator Agent", "weighs the team's models", "evaluator", ["agents/evaluator.py", "--llm"], count_eval),
    # Step 5.
    ("Correlation Agent", "groups alarms into incidents", "incidents", ["agents/correlation.py"], count_corr),
    # Step 6.
    ("Prediction Agent", "forecasts failures", "risk", ["agents/prediction.py"], count_pred),
    # Step 7.
    ("Prediction (CPU/memory)", "same, with real container readings", "end-to-end", ["agents/prediction_lab.py"], count_lab),
    # Step 8 has no script: it runs inside Correlation and Prediction.
    ("Recommendation Agent", "suggests actions (runs inside the two above)", "risk", None, count_actions),
    # Step 9.
    ("Grader", "checks scores, human verdicts and drift", "evaluator", ["agents/grader.py"], count_grader),
    # Step 10.
    ("Brief coverage", "matches results to the assignment", "evaluator", ["agents/coverage.py"], count_coverage),
    # Step 11.
    ("End-to-end trace", "follows one real case through all agents", "end-to-end", ["agents/run_demo.py", "--story"], count_story),
    # Step 12.
    ("Run record", "writes down which code and data made these numbers", "evaluator", ["agents/manifest.py"], count_record),
]


# Is the message broker reachable?
def kafka_up():
    # Try.
    try:
        # Open a connection to the Kafka port.
        with socket.create_connection(("127.0.0.1", 9092), timeout=1):
            # It is up.
            return True
    # Refused or timed out.
    except OSError:
        # It is not.
        return False


# FAILURE HANDLING 1: decide before running whether a step should be skipped.
def skip_reason(agent, argv):
    """decisions the workflow takes before a step; None = run it."""
    # Missing inputs?
    if lacking := preflight.missing(agent):
        # Skip and say exactly what is missing and how to get it.
        return "; ".join(lacking[:2]) + (f" (and {len(lacking) - 2} more)" if len(lacking) > 2 else "")
    # The story needs a forecast that came true.
    if agent == "End-to-end trace" and not any(f["happened"] for f in load("risk/BGL.json")["forecasts"]):
        # Otherwise skip.
        return "no forecast came true, nothing to trace"
    # Publishing is optional.
    if agent == "Pipeline publish":
        # Only when asked.
        if "--publish" not in argv:
            # Skip otherwise.
            return "not asked (add --publish)"
        # And only if Kafka runs.
        if not kafka_up():
            # Skip.
            return "Kafka is not running"
    # Run it.
    return None


# FAILURE HANDLING 2: run an agent so that its crash cannot crash the workflow.
def run_agent(cmd):
    """run one agent in this process. -> True when it finished cleanly."""
    # Give the agent its own command line.
    argv, sys.argv = sys.argv, [str(ROOT / cmd[0]), *cmd[1:]]
    # Try to run it.
    try:
        # Execute the agent's file as if started directly.
        runpy.run_path(sys.argv[0], run_name="__main__")
        # Success.
        return True
    # The agent called exit.
    except SystemExit as e:
        # Zero or none means success.
        return e.code in (None, 0)
    # Any error.
    except Exception:
        # Print the full trace for debugging.
        traceback.print_exc()
        # Report failure.
        return False
    # Always.
    finally:
        # Restore the original command line.
        sys.argv = argv


# THE GRAPH BUILDER: one node per agent.
def build_graph(steps, argv, run=run_agent, save=True):
    """one LangGraph node per agent. A node runs or skips its agent, records what happened, and the graph carries on:
    a failed step leaves its last good output for the agents after it."""
    # A graph that carries the shared State.
    graph = StateGraph(State)
    # Node names in order.
    names = []

    # Make a node for one agent.
    def node(agent, does, section, cmd, count):
        # The function LangGraph calls.
        def step(state):
            # Announce the step.
            print(f"-> {agent}: {does}", flush=True)
            # Should it be skipped?
            why = skip_reason(agent, argv)
            # Defaults.
            ok, seconds = True, None
            # Skipped.
            if why:
                # Record why.
                out = f"skipped: {why}"
            # Otherwise run.
            else:
                # Start the clock.
                t0 = time.time()
                # Run the agent (or nothing for the in-line step).
                ok = cmd is None or run(cmd)
                # Duration.
                seconds = round(time.time() - t0, 1) if cmd else None
                # Ask for its output summary.
                try:
                    # Read the agent's own result.
                    out = count()
                # No readable output.
                except Exception as e:                               # no output at all
                    # Mark failed.
                    out, ok = f"no output ({type(e).__name__})", False
                # FAILURE HANDLING 3: a failed agent leaves its last good file.
                if not ok:
                    # Say so, so nobody mistakes old for new.
                    out = f"FAILED; showing the last good output: {out}"
            # The record for this step.
            row = dict(agent=agent, does=does, section=section, output=out, seconds=seconds, ok=ok, skipped=bool(why),
                       # With the time it ran.
                       ran_at=time.strftime("%Y-%m-%d %H:%M"))
            # Append to the shared state.
            done = state["done"] + [row]
            # Persist after every step, so a crash still leaves a record.
            if save:
                # HANDOVER OUT: outputs/workflow.json (the dashboard's agent strip).
                json.dump(done, open(OUT / "workflow.json", "w", encoding="utf-8"))
            # Console line.
            print(f"   {out}" + (f" ({seconds} s)" if seconds else ""), flush=True)
            # State update returned to LangGraph.
            update = {"done": done}
            # After the Evaluator.
            if agent == "Evaluator Agent":
                # Put the trusted models into the state.
                update["trusted"] = trusted_detectors()
            # Hand the state to the next node.
            return update
        # The node function.
        return step

    # Create every node.
    for spec in steps:
        # Register it.
        graph.add_node(spec[0], node(*spec))
        # Remember the order.
        names.append(spec[0])
    # Start at the first agent.
    graph.add_edge(START, names[0])
    # Chain each agent to the next.
    for a, b in zip(names, names[1:]):
        # A straight pipeline.
        graph.add_edge(a, b)
    # End after the last.
    graph.add_edge(names[-1], END)
    # Compile into a runnable graph.
    return graph.compile()


# Entry point of a full run.
def main(argv):
    # Check inputs up front.
    if problems := preflight.report():
        # Tell the user.
        print("Some inputs are missing; the steps that need them will be skipped:")
        # List each missing item.
        print("\n".join(f"  - {p}" for p in problems))
    # Add the publish step at the end.
    steps = STEPS + [("Pipeline publish", "Kafka -> Elasticsearch", "pipeline", ["pipeline/indexer.py"], lambda: "results indexed")]
    # RUN THE WORKFLOW with an empty history.
    done = build_graph(steps, argv).invoke({"done": []})["done"]
    # skipping the publish step is a choice; skipping an agent for lack of data is not a clean run
    # Agents skipped for lack of data.
    lacking = [s["agent"] for s in done if s["skipped"] and preflight.missing(s["agent"])]
    # Exit code 0 only for a clean, complete run.
    return 0 if all(s["ok"] for s in done) and not lacking else 1


# When run from the command line.
if __name__ == "__main__":
    # Story only.
    if "--story" in sys.argv:
        # Build it.
        s = build_story()
        # Print a summary.
        print(s["server"], s["as_of"], "| anomalies:", len(s["anomalies"]["items"]), s["anomalies"]["scope"],
              # Of incident and outcome.
              "| incident:", bool(s["incident"]["item"]), "| outcome:", s["outcome"]["alerts"], "alerts")
    # Otherwise the full workflow.
    else:
        # Exit with its status.
        raise SystemExit(main(sys.argv[1:]))
