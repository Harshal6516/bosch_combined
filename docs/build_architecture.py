"""Build docs/agent_architecture.html: the agent workflow as a clickable graph, with the real code behind every box.
    python docs/build_architecture.py        (after agents/run_demo.py; open the .html file in any browser, no internet)
Code is read from the source files and numbers from outputs/, so nothing here is a copy that can go stale. The build
fails if an arrow names a file its receiving code does not mention, or a walkthrough step names a missing function.
"""
import ast
import io
import json
import tokenize
from html import escape, unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load(path):
    return json.load(open(OUT / path, encoding="utf-8"))


# ------------------------------------------------------------------ the agents
# (id, name, kind, x, y, files, purpose, input, logic, output, hands, failure)
A = {}


def agent(key, name, kind, x, y, files, purpose, inp, logic, out, hands, failure):
    A[key] = dict(name=name, kind=kind, x=x, y=y, files=files, purpose=purpose, inp=inp, logic=logic, out=out, hands=hands, failure=failure)


agent("orch", "Orchestrator (LangGraph)", "control", 600, 20, ["agents/run_demo.py", "agents/preflight.py"],
      "Runs every agent in order, one LangGraph node each, and records what each one did.",
      "The step table STEPS and the command line.", "Check inputs, run the agent in-process, read its output file, record success, move on.",
      "outputs/workflow.json", "Starts each agent below in turn; passes the trusted-model list in the shared State.",
      ["Missing input: the step is skipped and the message names the file and the command that provides it.",
       "An agent that raises is caught; the trace is printed; the next agent still runs.",
       "A failed step keeps its last good output file and is marked FAILED.",
       "The record is written after every step, so a crash still leaves a trail."])
agent("log", "Log Analysis Agent", "detect", 40, 150, ["agents/log_agent.py", "agents/explain.py"],
      "Turns raw logs into structured records and flags unusual windows, with cited lines.",
      "BGL, OpenStack and HDFS log files.", "Parse, mask secrets, learn message templates (Drain3), compare each window with earlier windows only.",
      "outputs/log_agent/<dataset>.json and _structured.parquet", "Findings go to Correlation, Advisor, health board; trends go to Prediction (HDFS).",
      ["Unreadable lines are attached to the previous record (tracebacks) instead of dropped.",
       "A volume jump without errors is recorded as normal load, not alarmed.",
       "The LLM guess for unknown causes is optional and marked unverified."])
agent("rack", "BGL Rack Detector", "detect", 330, 150, ["agents/anomaly_detector/detect.py", "agents/anomaly_detector/run.py", "agents/anomaly_detector/to_signals.py", "agents/bgl_stage.py"],
      "Judges each of 64 racks against its own last 24 hours.",
      "data/processed/*.parquet (all of BGL).", "Robust z-score, load-spike gate, merge into events, cooldown, alert-budget loop.",
      "outputs/bgl_detector/anomalies.json", "Serious alerts go to Correlation; scores can feed Prediction.",
      ["Results are cached and rebuilt only when inputs or settings change.",
       "Racks with too little history are not flagged.",
       "If the alert budget cannot be met in four tries, it says so in its decision log."])
agent("boot", "OpenStack Timing Agent", "detect", 620, 150, ["agents/openstack_timing/run.py", "agents/openstack_timing/detectors.py"],
      "Times every VM boot step and alerts while a step is overdue.",
      "Three OpenStack recordings.", "Learn normal step time on healthy run A, check run B, watch the failure run.",
      "outputs/openstack_timing.json", "Alerts go to Correlation and Prediction; readings go to the Advisor.",
      ["The limit needs both a statistical and a practical excess, so tiny wobbles do not alarm.",
       "The result carries a 95% interval because there are very few failures."])
agent("models", "Team models A to D", "detect", 910, 150, ["training/common.py"],
      "Four earlier trained detectors (sequences, time windows, HDFS sessions, BGL lines). Only their results are used here.",
      "Datasets, at training time (see training/).", "Trained once; thresholds set on validation.",
      "outputs/*_findings.jsonl and *_metrics.json", "Go to the Evaluator, which decides which of them Correlation may use.",
      ["A model with no metrics file gets zero trust.", "Findings must cite file and line numbers."])
agent("eval", "Evaluator Agent", "judge", 910, 310, ["agents/evaluator.py", "agents/llm_client.py"],
      "Decides which models can be trusted and writes cited diagnoses.",
      "Model findings and their test metrics.", "Skill = how far PR-AUC beats chance; below 0.10 is ignored; merge within one dataset only; check every citation.",
      "outputs/agent_trust.json, diagnoses.jsonl", "The trust gate is used by Correlation; diagnoses go to the dashboard.",
      ["Weak models are shown but never fused.", "Disagreement between models is flagged, not averaged away.",
       "A diagnosis citing a line that does not exist is marked invalid.",
       "LLM calls: rate limit, retries with backoff, circuit breaker, then the rule-written text."])
agent("corr", "Correlation Agent", "think", 330, 330, ["agents/correlation.py"],
      "Groups related alarms into incidents, orders them and names a root-cause candidate with an evidence graph.",
      "Findings from Log Analysis, rack alerts, boot alerts, trusted model D and C.", "Link by time plus server, dependency, rack, shared id or cause; chain into groups; rank; describe.",
      "outputs/incidents_corr/<dataset>.json", "Incidents go to the Advisor, dashboard, health board, Kafka; each asks Recommendation for actions.",
      ["A model that fails the trust gate contributes no signals.", "A missing detector file means that source is simply left out.",
       "If several servers alarm in the same first window, it refuses to name which was first.",
       "Datasets are never linked to each other."])
agent("pred", "Prediction Agent", "think", 620, 330, ["agents/prediction.py", "agents/prediction_lab.py"],
      "Says what is likely to fail soon, how likely, why, and when.",
      "BGL.log, boot alerts, server trends, lab recordings.", "Logistic regression (BGL, lab), boot watchdog (OpenStack), trend rule (HDFS).",
      "outputs/risk/<dataset>.json", "Forecasts go to the Advisor, dashboard, Grader and the end-to-end story.",
      ["No timing results: OpenStack falls back to the trend rule.", "Data with too few failures is marked NOT VALIDATED.",
       "The model is chosen on validation data only, and baselines are reported beside it.",
       "The rack-detector inputs are refused if the detector would see later data than the model."])
agent("rec", "Recommendation Agent", "act", 475, 500, ["agents/recommend.py", "agents/causes.json"],
      "Gives each incident and forecast up to three actions with reason, urgency, effect and what is unknown.",
      "Cited log lines, risk driver, severity.", "Match the lines against cause rules; add the action for what drove the risk.",
      "Actions inside incident and forecast files", "Shown by the dashboard and quoted by the Advisor.",
      ["No matching rule: only the generic driver action, saying so.", "Nothing is ever executed; a person decides."])
agent("advisor", "Advisor Agent", "act", 330, 660, ["agents/rag.py", "agents/llm_client.py", "app/api.py"],
      "Answers plain-English questions from the other agents' results, with cited lines.",
      "A question, plus every result file and Elasticsearch.", "Classify, route to the right agent's output, let the local model reword, check the wording.",
      "An answer with citations (HTTP /api/ask)", "Back to the person who asked.",
      ["Off-topic and injection attempts are refused.", "No Elasticsearch: counts come from local files and the answer says so.",
       "A reply with a number or id not in the facts is thrown away.", "Model down: the rule-written answer is returned."])
agent("grader", "Grader", "check", 910, 660, ["agents/grader.py"],
      "Watches for scores dropping, counts human reviews and checks the data for drift.",
      "All metric files, human reviews, BGL.log.", "Compare with the saved baseline; compare recent messages with training.",
      "outputs/scorecard.json", "Flags to the dashboard and to a person.",
      ["It only flags. It never retrains or changes a model."])
agent("record", "Coverage, story, run record", "check", 910, 500, ["agents/coverage.py", "agents/manifest.py"],
      "Maps results to the brief, traces one real case through all agents, and records which code and data made the numbers.",
      "All result files.", "Read, summarise, hash.", "coverage.json, story_BGL.json, manifest.json, model_cards.md",
      "Dashboard and slides.", ["A scenario with missing inputs shows 'not available' instead of crashing."])
agent("pub", "Publish: Kafka, Elasticsearch, Kibana", "io", 40, 500, ["pipeline/indexer.py"],
      "Sends logs, findings, incidents and risk into Kafka and Elasticsearch.",
      "Result files and the log stream from Vector.", "Index with stable ids, so replays do not duplicate.",
      "Elasticsearch indices, Kafka topics", "Searched by the Advisor; browsed in Kibana.",
      ["A Kafka offset is committed only after Elasticsearch has stored the batch.", "Bulk writes retry on back-pressure.",
       "Kafka down: the step is skipped."])
agent("ui", "Dashboard (FastAPI + React)", "io", 620, 660, ["app/api.py", "agents/health.py"],
      "Shows events, risks, actions and evidence; collects human reviews.",
      "Result files.", "Serve each file as an API; health tiles are derived from findings, forecasts and incidents.",
      "The web page; outputs/feedback.jsonl, audit.jsonl", "Reviews go to the Grader.",
      ["A missing result gives a clear 404 and the panel hides.", "Optional password; every review and question is logged."])
agent("live", "Live agents (separate processes)", "io", 910, 20, ["agents/live.py"],
      "The same roles running as separate processes that talk only through Kafka (lab service).",
      "A running lab container.", "Collector, detector, predictor, correlator, recommender, archiver.",
      "Kafka topics lab.*", "Shown on the dashboard's Live tab.",
      ["Each role is its own process, so one stopping does not stop the others."])

# ------------------------------------------------------------------ handovers: (from, to, label, file that must mention, text it must contain)
EDGES = [
    ("log", "corr", "log_agent/*.json", "agents/correlation.py", '"log_agent"'),
    ("rack", "corr", "serious alerts", "agents/correlation.py", "anomaly_detector.to_signals"),
    ("boot", "corr", "openstack_timing.json", "agents/correlation.py", "openstack_timing.json"),
    ("models", "eval", "findings + metrics", "agents/evaluator.py", "read_findings"),
    ("eval", "corr", "trust gate", "agents/correlation.py", "E.skill"),
    ("boot", "pred", "boot alerts", "agents/prediction.py", "openstack_timing.json"),
    ("log", "pred", "server trends", "agents/prediction.py", '"log_agent"'),
    ("rack", "pred", "scores (tested)", "agents/prediction.py", "bgl_detector_forecast"),
    ("corr", "rec", "evidence", "agents/correlation.py", "R.recommend"),
    ("pred", "rec", "evidence + driver", "agents/prediction.py", "R.recommend"),
    ("corr", "advisor", "incidents_corr", "agents/rag.py", "incidents_corr"),
    ("pred", "advisor", "risk", "agents/rag.py", '"risk"'),
    ("boot", "advisor", "readings", "agents/rag.py", "openstack_timing.json"),
    ("pred", "grader", "risk metrics", "agents/grader.py", "risk/BGL.json"),
    ("corr", "pub", "incidents", "pipeline/indexer.py", "incidents_corr"),
    ("pub", "advisor", "search", "agents/rag.py", "/logs/_search"),
    ("corr", "record", "incidents", "agents/coverage.py", "incidents_corr"),
    ("advisor", "ui", "answers", "app/api.py", "rag.answer"),
    ("ui", "grader", "human reviews", "agents/grader.py", "feedback.jsonl"),
]
LOOP = [("grader", "models", "flags to a PERSON, who decides to retrain (manual)")]

# ------------------------------------------------------------------ lifecycles: (title, [(what happens, file, function)])
WALK = {
    "Correlation Agent": [
        ("The orchestrator reaches the Correlation node and checks its inputs.", "agents/run_demo.py", "skip_reason"),
        ("Load the Log Analysis findings and the allowed time gap.", "agents/correlation.py", "log_signals"),
        ("Convert each finding to the common signal shape.", "agents/correlation.py", "signals_from"),
        ("Add other detectors: rack alerts, boot alerts, trusted models.", "agents/correlation.py", "bgl_signals"),
        ("The trust gate decides which models may contribute.", "agents/correlation.py", "trusted"),
        ("Decide whether two signals belong together, and why.", "agents/correlation.py", "links"),
        ("Chain signals in time order into incidents.", "agents/correlation.py", "group"),
        ("Rank incidents, confirmed-by-more-agents first.", "agents/correlation.py", "correlate"),
        ("Describe each: root-cause candidate, timeline, tie check, summary.", "agents/correlation.py", "describe"),
        ("Build the evidence graph.", "agents/correlation.py", "evidence_graph"),
        ("Ask the Recommendation Agent for actions.", "agents/recommend.py", "recommend"),
        ("The Advisor and the dashboard read the incident file.", "agents/rag.py", "first_failed"),
    ],
    "Prediction Agent": [
        ("Read the raw BGL log into one row per line.", "agents/prediction.py", "read_bgl"),
        ("Build midplane-by-hour features and the strictly-future target.", "agents/prediction.py", "bgl_table"),
        ("Optionally attach rack-detector inputs, trained on the same past only.", "agents/prediction.py", "detector_inputs"),
        ("Split by time, try input sets, choose on validation.", "agents/prediction.py", "run_bgl"),
        ("Fit the logistic regression.", "agents/prediction.py", "fit"),
        ("Pick the alarm level on validation.", "agents/prediction.py", "best_f1_threshold"),
        ("Score the model and the simple baselines the same way.", "agents/prediction.py", "scores"),
        ("Explain one score as weight times value.", "agents/prediction.py", "contributions"),
        ("Turn the pushes into sentences.", "agents/prediction.py", "why_text"),
        ("OpenStack: forecasts from the boot watchdog.", "agents/prediction.py", "run_openstack"),
        ("HDFS: a trend rule, marked not validated.", "agents/prediction.py", "run_trend"),
        ("Ask for actions.", "agents/recommend.py", "recommend"),
    ],
    "A question to the Advisor": [
        ("The API receives the question and logs it.", "app/api.py", "ask"),
        ("Run the Advisor's two-node graph.", "agents/rag.py", "answer"),
        ("Classify the question by rules.", "agents/rag.py", "intent_of"),
        ("Route to the right agent's output.", "agents/rag.py", "facts_for"),
        ("Let the local model reword.", "agents/rag.py", "plain_words"),
        ("Reject wording with unsupported numbers.", "agents/rag.py", "grounded"),
    ],
    "A full run": [
        ("main() checks inputs and builds the graph.", "agents/run_demo.py", "main"),
        ("One node per agent, chained in order.", "agents/run_demo.py", "build_graph"),
        ("Run an agent so a crash cannot stop the rest.", "agents/run_demo.py", "run_agent"),
        ("Follow one real forecast through every agent.", "agents/run_demo.py", "build_story"),
    ],
}

NOTES = {   # functions without their own docstring, in files that are not commented line by line
    "agents/anomaly_detector/run.py": {"_read": "Read a JSON file.", "_write": "Write a JSON file.", "_avg": "Average repeated random-baseline runs.",
        "run": "The detector's entry point: cache check, prepare, score, budget loop, evidence, write outputs.", "main": "Command line."},
    "agents/anomaly_detector/to_signals.py": {"signals": "Convert serious unseen-period alerts into the Correlation Agent's signal shape."},
    "agents/prediction_lab.py": {"features": "Per-second features from a lab recording.", "matrix": "Model input matrix.",
        "evaluate": "Train and score on separate recordings.", "summarise": "Count failures warned and false alarms.",
        "load_runs": "Read the recorded runs.", "main": "Train logs-only and logs-plus-metrics models and write the replay."},
    "agents/llm_client.py": {"TokenBucket": "Rate limit per provider.", "Breaker": "Circuit breaker: after repeated failures, stop calling for a while.",
        "Provider": "One model endpoint.", "providers": "The configured endpoints (local Ollama by default).", "Transient": "An error worth retrying.",
        "Client": "Calls providers in order with deadline, retries and cache.", "acquire": "Wait for a rate-limit token.", "allow": "Is the circuit closed?",
        "ok": "Reset after success.", "bad": "Count a failure.", "_post": "One HTTP request.", "_call": "Retry with backoff and jitter."},
    "agents/grader.py": {"load": "Read a result file if it exists.", "compare": "Current score against baseline.", "verdicts": "Count human reviews.",
        "main": "Write the scorecard."},
    "agents/live.py": {"Recommender": "Live role: turn incidents into actions.", "producer": "Kafka producer.", "run_role": "Run one role as a process.",
        "main": "Start all roles and the lab container.", "feed": "Consume one message and maybe emit.", "flush": "Process the last second.",
        "_advance": "Score each completed second."},
    "agents/health.py": {"_load": "Read a result file.", "put": "Keep the worst status per service."},
    "pipeline/indexer.py": {"http": "Elasticsearch request.", "bulk": "Bulk write with retry.", "main": "Consume Kafka, index, then publish agent results.",
        "flush": "Store the batch, then commit the offset."},
}
CORE = ["agents/run_demo.py", "agents/correlation.py", "agents/prediction.py", "agents/recommend.py", "agents/evaluator.py", "agents/rag.py",
        "agents/log_agent.py", "agents/anomaly_detector/detect.py", "agents/openstack_timing/run.py", "agents/openstack_timing/detectors.py"]


def functions(path):
    """name -> first line number of every function and class in a Python file."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.setdefault(n.name, n.lineno)
    return out


def highlight(path):
    """the file as numbered HTML rows; comments stand out; undocumented functions get a page-only note."""
    text = (ROOT / path).read_text(encoding="utf-8")
    lines = text.split("\n")
    marks = [[] for _ in lines]
    if path.endswith(".py"):
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            cls = {tokenize.COMMENT: "c", tokenize.STRING: "s", tokenize.NUMBER: "n"}.get(tok.type)
            if tok.type == tokenize.NAME and tok.string in ("def", "class", "return", "if", "else", "elif", "for", "in", "import", "from", "with",
                                                            "try", "except", "finally", "while", "lambda", "and", "or", "not", "None", "True", "False", "yield", "assert", "raise", "continue", "break"):
                cls = "k"
            if not cls:
                continue
            (r1, c1), (r2, c2) = tok.start, tok.end
            for r in range(r1, r2 + 1):
                marks[r - 1].append((c1 if r == r1 else 0, c2 if r == r2 else len(lines[r - 1]), cls))
    notes = {}
    if path in NOTES:
        for name, line in functions(path).items():
            if name in NOTES[path]:
                notes[line] = NOTES[path][name]
    rows = []
    for i, line in enumerate(lines, 1):
        out, last = [], 0
        for a, b, cls in sorted(marks[i - 1]):
            if a >= last:
                out.append(escape(line[last:a]) + f'<span class="{cls}">{escape(line[a:b])}</span>')
                last = b
        out.append(escape(line[last:]))
        whole = " cm" if line.strip().startswith("#") else ""
        if i in notes:
            indent = len(line) - len(line.lstrip())
            rows.append(f'<div class="l note"><i></i><code>{" " * indent}# {escape(notes[i])}</code></div>')
        rows.append(f'<div class="l{whole}" data-n="{i}"><i>{i}</i><code>{"".join(out)}</code></div>')
    return "".join(rows)


def check():
    for src, dst, _, path, needle in EDGES:
        assert src in A and dst in A, (src, dst)
        assert needle in (ROOT / path).read_text(encoding="utf-8"), f"handover {src}->{dst}: {path} does not mention {needle}"
    for title, steps in WALK.items():
        for _, path, fn in steps:
            assert fn in functions(path), f"{title}: {path} has no function {fn}"
    for key, a in A.items():
        for f in a["files"]:
            assert (ROOT / f).exists(), (key, f)


def real_cases():
    inc = load("incidents_corr/BGL.json")[0]
    story = load("story_BGL.json")
    f = story["prediction"]["item"]
    li = lambda xs: "".join(f"<li>{escape(str(x))}</li>" for x in xs)
    corr = (f"<h4>One real incident: {escape(inc['id'])}</h4><p>{escape(inc['summary'])}</p><ul>"
            + li([f"Seen by: {', '.join(inc['agents'])}", f"Signals in the group: {inc['graph']['signals_total']:,}, servers: {len(inc['servers'])}",
                  f"Root-cause candidate: {inc['root_cause']} ({inc['root_cause_note']})", f"First action: {inc['actions'][0]['action']}"])
            + "</ul><pre>" + escape("\n".join(f"{e['file']}:{e['lineStart']}  {e['text'][:100]}" for e in inc["evidence"][:4])) + "</pre>")
    pred = (f"<h4>One real forecast: {escape(f['server'])} as of {escape(f['at'][:16])}</h4><p>{f['tier']} risk, chance {f['probability']:.0%}, {escape(f['horizon'])}. "
            f"Outcome: {'a failure followed' if story['outcome']['failed'] else 'no failure followed'}. It was picked because it came true.</p><ul>"
            + li([f"{w['text']} (push {w['push']})" for w in f["why"]]) + li([f"Action: {a['action']}" for a in f["actions"]]) + "</ul>")
    return {"Correlation Agent": corr, "Prediction Agent": pred}


CSS = """
:root{--bg:#f3f0e8;--card:#fffdf8;--line:#d8d2c2;--ink:#16211e;--mut:#4d5852;--acc:#0b6f68;--warn:#8a5a00}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,sans-serif}
header{padding:18px 28px}h1{margin:0;font-size:28px}h2{margin:26px 0 10px;font-size:21px}h3{margin:0 0 6px}main{padding:0 28px 60px;max-width:1500px;margin:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
svg{width:100%;height:auto;display:block}
.node{cursor:pointer}.node rect{stroke:var(--line);stroke-width:1.5}.node:hover rect,.node:focus rect,.node.on rect{stroke:var(--ink);stroke-width:3}
.node text{font-size:14px;font-weight:700;fill:#fff;pointer-events:none}
.e{fill:none;stroke:#8c9690;stroke-width:1.2;opacity:.45}.e.hot{stroke:var(--acc);stroke-width:2.5;opacity:1}.el{display:none;font-size:13px;font-weight:700;fill:var(--ink);paint-order:stroke;stroke:var(--card);stroke-width:5px}.el.hot,.el.loopl{display:block}
.loop{fill:none;stroke:var(--warn);stroke-width:2;stroke-dasharray:7 6}
.run{fill:none;stroke:var(--acc);stroke-width:1.5;stroke-dasharray:2 5;opacity:.55}
button{font:inherit;border:1px solid var(--line);background:var(--card);border-radius:8px;padding:5px 11px;cursor:pointer}button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}@media(max-width:900px){.grid{grid-template-columns:1fr}}
.grid>div{border:1px solid var(--line);border-radius:10px;padding:10px;background:var(--bg)}.grid b{display:block;color:var(--acc);font-size:12px;text-transform:uppercase}
.code{background:#101816;color:#dfe8e4;border-radius:10px;overflow:auto;max-height:70vh;font:13px/1.55 Consolas,'JetBrains Mono',monospace;padding:8px 0}
.l{display:flex;white-space:pre;min-width:max-content}.l i{width:56px;flex:none;text-align:right;padding-right:14px;color:#6d807a;font-style:normal;user-select:none}
.l code{font:inherit;padding-right:20px}.cm code,.note code{color:#8fd6a8}.c{color:#8fd6a8}.s{color:#e8c07d}.n{color:#9fc5ff}.k{color:#ff9e9e}
.l.target{background:#2c4a42}.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}.chips button{font-size:13px;padding:2px 9px}
ol.walk{padding-left:0;list-style:none;counter-reset:s}ol.walk li{counter-increment:s;margin:5px 0}
ol.walk button{width:100%;text-align:left}ol.walk button::before{content:counter(s) ". ";font-weight:700;color:var(--acc)}
ol.walk button.on::before{color:#fff}ol.walk small{color:var(--mut)}ol.walk button.on small{color:#e5f3ef}
table{border-collapse:collapse;width:100%}td,th{border-top:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
pre{background:var(--bg);border-radius:8px;padding:10px;overflow:auto;font-size:12px}
.legend span{margin-right:16px;font-size:13px}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
"""
COLORS = dict(control="#16211e", detect="#0b6f68", judge="#6d4c9f", think="#1f5f99", act="#a3481f", check="#7a6a2f", io="#5c6661")
KINDS = dict(control="Orchestrator", detect="Eyes: detect", judge="Judge", think="Brain: correlate, predict", act="Advisor: act, explain", check="Supervise", io="Delivery")
W, H = 250, 70


def svg():
    def anchor(a, b):
        ax, ay, bx, by = a["x"] + W / 2, a["y"] + H / 2, b["x"] + W / 2, b["y"] + H / 2
        if abs(by - ay) > 40:                                   # different rows: leave bottom or top
            y1, y2 = (a["y"] + H, b["y"]) if by > ay else (a["y"], b["y"] + H)
            return ax, y1, bx, y2, f"M{ax},{y1} C{ax},{(y1 + y2) / 2} {bx},{(y1 + y2) / 2} {bx},{y2}"
        x1, x2 = (a["x"] + W, b["x"]) if bx > ax else (a["x"], b["x"] + W)
        bend = 78 if abs(bx - ax) > 400 else -36                 # a long hop dips under the boxes in between
        return x1, ay, x2, by, f"M{x1},{ay} C{(x1 + x2) / 2},{ay + bend} {(x1 + x2) / 2},{by + bend} {x2},{by}"

    out = ['<svg viewBox="0 0 1200 760" role="img" aria-label="agent workflow graph">'
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="#8c9690"/></marker></defs>']
    for key in ("log", "rack", "boot", "eval", "corr", "pred", "rec", "grader", "record"):
        out.append(f'<path class="run" d="M{A["orch"]["x"] + W / 2},{A["orch"]["y"] + H} L{A[key]["x"] + W / 2},{A[key]["y"]}"/>')
    labels = []
    for k, (s, d, label, *_) in enumerate(EDGES):
        x1, y1, x2, y2, path = anchor(A[s], A[d])
        t = 0.32 + 0.12 * (k % 3)
        dip = 56 if abs(A[s]['y'] - A[d]['y']) <= 40 and abs(A[s]['x'] - A[d]['x']) > 400 else -3
        out.append(f'<path class="e" data-a="{s}" data-b="{d}" d="{path}" marker-end="url(#a)"/>')
        labels.append(f'<text class="el" data-a="{s}" data-b="{d}" x="{x1 + (x2 - x1) * t}" y="{y1 + (y2 - y1) * t + dip}" text-anchor="middle">{escape(label)}</text>')
    for s, d, label in LOOP:
        out.append(f'<path class="loop" d="M{A[s]["x"] + W / 2},{A[s]["y"] + H} L{A[s]["x"] + W / 2},752 L1190,752 L1190,{A[d]["y"] + H / 2} L{A[d]["x"] + W},{A[d]["y"] + H / 2}" marker-end="url(#a)"/>'
                   f'<text class="el loopl" x="640" y="747" text-anchor="middle">closed loop: {escape(label)}</text>')
    for key, a in A.items():
        name = a["name"]
        first, second = (name.split(" (")[0], "(" + name.split(" (")[1]) if " (" in name else (name, "")
        if len(first) > 28:
            words = first.split()
            first, second = " ".join(words[:2]), " ".join(words[2:])
        out.append(f'<g class="node" tabindex="0" role="button" aria-label="{escape(name)}" data-k="{key}" transform="translate({a["x"]},{a["y"]})">'
                   f'<rect width="{W}" height="{H}" rx="12" fill="{COLORS[a["kind"]]}"/>'
                   f'<text x="{W / 2}" y="{H / 2 + (-3 if second else 5)}" text-anchor="middle">{escape(first)}</text>'
                   + (f'<text x="{W / 2}" y="{H / 2 + 17}" text-anchor="middle" style="font-weight:400;font-size:12px">{escape(second)}</text>' if second else "")
                   + "</g>")
    return "".join(out + labels) + "</svg>"


HONEST = [
    "The LangGraph graph runs in a straight order. The branching that matters happens in the data (trust gate, skip rules) and in the Advisor's graph.",
    "Agents hand over through files, not by chatting. Only the live lab path runs them as separate processes over Kafka.",
    "The loop is closed by a person. Nothing retrains itself.",
    "Replay of historical logs on one laptop, not a production system.",
]


def source(path):
    """a file as plain text, with the same per-function notes the page adds to files that are not commented."""
    lines = (ROOT / path).read_text(encoding="utf-8").rstrip("\n").split("\n")
    if path in NOTES:
        found = sorted(((line, name) for name, line in functions(path).items() if name in NOTES[path]), reverse=True)
        for line, name in found:
            indent = len(lines[line - 1]) - len(lines[line - 1].lstrip())
            lines.insert(line - 1, " " * indent + "# " + NOTES[path][name])
    return "\n".join(lines)


def to_md(html):
    """the few tags real_cases() uses, as Markdown."""
    for a, b in (("<h4>", "\n#### "), ("</h4>", "\n\n"), ("<p>", ""), ("</p>", "\n\n"), ("<ul>", ""), ("</ul>", "\n"),
                 ("<li>", "- "), ("</li>", "\n"), ("<pre>", "```text\n"), ("</pre>", "\n```\n")):
        html = html.replace(a, b)
    return unescape(html)


def markdown(files, funcs):
    """docs/AGENTS.md: everything the page shows, from the same tables."""
    cell = lambda x: str(x).replace("|", "/")
    m = ["# LogPulse: how the agents are made, run and connected", "",
         "Generated by `python docs/build_architecture.py`; do not edit by hand. The clickable version is `agent_architecture.html`.", "",
         "Contents: 1 workflow graph, 2 how an agent is made, 3 the agents, 4 lifecycles, 5 failure handling, 6 last run, "
         "7 limits to state, 8 source code.", "", "## 1. Workflow graph", "", "```mermaid", "flowchart TD"]
    m += [f'    {k}["{a["name"]}"]' for k, a in A.items()]
    m += [f"    orch -.-> {k}" for k in ("log", "rack", "boot", "eval", "corr", "pred", "rec", "grader", "record")]
    m += [f'    {a} -->|"{label}"| {b}' for a, b, label, *_ in EDGES]
    m += [f'    {a} -.->|"{label}"| {b}' for a, b, label in LOOP]
    m += ["```", "", "Solid arrow: data handed over (a file or call). Dotted: the orchestrator starting an agent, or the loop back through a person.", "",
          "| From | To | What is handed over | Received in |", "|---|---|---|---|"]
    m += [f"| {A[a]['name']} | {A[b]['name']} | {cell(label)} | `{path}` |" for a, b, label, path, _ in EDGES]
    m += ["", "## 2. How an agent is made", "",
          "An agent here is a Python module with a fixed input and a fixed output. It is not a chat bot. Most decide with rules, statistics "
          "or a small model; only the Advisor and the Evaluator call the local language model, and only to word text.", "",
          "1. **Input contract:** files another agent wrote, or the logs.",
          "2. **Logic:** its own functions. Run alone with `python agents/<name>.py`.",
          "3. **Output contract:** a file with a fixed shape, which the next agent reads.", "",
          "The orchestrator turns each module into a LangGraph node (`build_graph` and `run_agent` in `agents/run_demo.py`, see section 8).", "",
          "## 3. The agents", ""]
    for a in A.values():
        m += [f"### {a['name']}", "", a["purpose"], "", f"- **Level 1, input:** {a['inp']}", f"- **Level 2, logic:** {a['logic']}",
              f"- **Level 3, output:** {a['out']}", f"- **Hands over to:** {a['hands']}",
              "- **Code:** " + ", ".join(f"`{f}`" for f in a["files"]), "", "When things go wrong:", ""]
        m += [f"- {x}" for x in a["failure"]] + [""]
    m += ["## 4. Lifecycles, step by step", ""]
    cases = real_cases()
    for title, steps in WALK.items():
        m += [f"### {title}", ""]
        m += [f"{i}. {text} (`{path}`, `{fn}()`, line {funcs[path][fn]})" for i, (text, path, fn) in enumerate(steps, 1)]
        m += [to_md(cases.get(title, "")), ""]
    m += ["## 5. How failures are handled", "", "| Agent | What happens when something goes wrong |", "|---|---|"]
    m += [f"| {a['name']} | {cell('<br>'.join(a['failure']))} |" for a in A.values()]
    m += ["", "## 6. The last real run", "", "| # | Step | Output | Seconds |", "|---|---|---|---|"]
    m += [f"| {i} | {cell(x['agent'])} | {cell(x['output'])} | {x['seconds'] or ''} |" for i, x in enumerate(load("workflow.json"), 1)]
    m += ["", "## 7. Limits to state honestly", ""] + [f"- {x}" for x in HONEST]
    m += ["", "## 8. Source code", "", "The core agent files are commented line by line. Other files carry one note per function, added here only.", ""]
    for f in files:
        m += [f"### {f}", "", "````" + ("json" if f.endswith(".json") else "python"), source(f), "````", ""]
    (ROOT / "docs" / "AGENTS.md").write_text("\n".join(m), encoding="utf-8", newline="\n")


def build():
    check()
    files = sorted({f for a in A.values() for f in a["files"]} | {p for s in WALK.values() for _, p, _ in s})
    code = {f: highlight(f) for f in files}
    funcs = {f: functions(f) if f.endswith(".py") else {} for f in files}
    steps = load("workflow.json")
    graph_src = (ROOT / "agents/run_demo.py").read_text(encoding="utf-8").split("\n")
    start = funcs["agents/run_demo.py"]["build_graph"] - 1
    cases = real_cases()
    agents_js = {k: {x: a[x] for x in ("name", "kind", "files", "purpose", "inp", "logic", "out", "hands", "failure")} for k, a in A.items()}
    walk_js = {t: [dict(text=x, file=p, fn=fn, line=funcs[p][fn]) for x, p, fn in s] for t, s in WALK.items()}
    commented = sum(sum(1 for l in (ROOT / f).read_text(encoding="utf-8").split("\n") if l.strip().startswith("#")) for f in CORE)
    failures = "".join(f"<tr><td><b>{escape(a['name'])}</b></td><td>{'<br>'.join(escape(x) for x in a['failure'])}</td></tr>" for a in A.values())
    run_rows = "".join(f"<tr><td>{i}</td><td>{escape(s['agent'])}</td><td>{escape(str(s['output']))}</td><td>{s['seconds'] or ''}</td></tr>" for i, s in enumerate(steps, 1))
    legend = "".join(f'<span><i style="background:{COLORS[k]}"></i>{v}</span>' for k, v in KINDS.items())
    templates = "".join(f'<template data-file="{escape(f)}">{html}</template>' for f, html in code.items())
    data = json.dumps(dict(agents=agents_js, funcs=funcs, walk=walk_js, cases=cases, core=CORE)).replace("</", "<\\/")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LogPulse: agent architecture</title><style>{CSS}</style></head><body>
<header><h1>LogPulse: how the agents are made, run and connected</h1>
<div>Click any box to see its work (its arrows light up and name what is handed over), handovers, failure handling and code. Core agent code is commented line by line ({commented:,} comment lines).</div></header><main>

<h2>1. The workflow graph</h2><div class="card"><div class="legend">{legend}</div>{svg()}
<div class="legend"><span>Solid arrow: data handed over (a file or call)</span><span>Dotted: the orchestrator starting an agent</span><span style="color:var(--warn)">Dashed: the loop back through a person</span></div></div>

<div id="panel" class="card" aria-live="polite">Click a box above.</div>

<h2>2. How an agent is made</h2><div class="card">
<p>An agent here is a <b>Python module with a fixed input and a fixed output</b>. It is not a chat bot. Most decide with rules, statistics or a small model;
only the Advisor and the Evaluator call the local language model, and only to word text.</p>
<div class="grid"><div><b>1. Input contract</b>Files another agent wrote, or the logs.</div><div><b>2. Logic</b>Its own functions. Run alone with <code>python agents/&lt;name&gt;.py</code>.</div>
<div><b>3. Output contract</b>A file with a fixed shape, which the next agent reads.</div></div>
<p>The orchestrator turns each module into a LangGraph node. This is that code:</p>
<div class="code">{"".join(f'<div class="l{" cm" if l.strip().startswith("#") else ""}"><i>{start + i + 1}</i><code>{escape(l)}</code></div>' for i, l in enumerate(graph_src[start:start + 100]) if l is not None)}</div></div>

<h2>3. Lifecycles, step by step</h2><div class="card"><div id="walkTabs" class="chips"></div><ol id="walk" class="walk"></ol><div id="case"></div></div>

<h2>4. How failures are handled</h2><div class="card"><table><tr><th>Agent</th><th>What happens when something goes wrong</th></tr>{failures}</table></div>

<h2>5. The last real run</h2><div class="card"><table><tr><th>#</th><th>Step</th><th>Output</th><th>Seconds</th></tr>{run_rows}</table></div>

<h2>6. Say this honestly</h2><div class="card"><ul>{"".join(f"<li>{escape(x)}</li>" for x in HONEST)}</ul></div>
</main>{templates}
<script>
const D={data};
const $=s=>document.querySelector(s), esc=s=>String(s).replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
function showAgent(k,file,line){{
  const a=D.agents[k]; document.querySelectorAll('.node').forEach(n=>n.classList.toggle('on',n.dataset.k===k));
  document.querySelectorAll('.e,.el').forEach(e=>e.classList.toggle('hot',e.dataset.a===k||e.dataset.b===k));
  $('#panel').innerHTML=`<h3>${{esc(a.name)}}</h3><p>${{esc(a.purpose)}}</p>
  <div class="grid"><div><b>Level 1: input</b>${{esc(a.inp)}}</div><div><b>Level 2: logic</b>${{esc(a.logic)}}</div><div><b>Level 3: output</b>${{esc(a.out)}}</div></div>
  <p><b>Hands over to:</b> ${{esc(a.hands)}}</p><p><b>When things go wrong:</b></p><ul>${{a.failure.map(x=>`<li>${{esc(x)}}</li>`).join('')}}</ul>
  <div class="chips" id="files">${{a.files.map(f=>`<button data-f="${{f}}">${{f}}${{D.core.includes(f)?' (every line commented)':''}}</button>`).join('')}}</div>
  <div class="chips" id="fns"></div><div class="code" id="code" tabindex="0"></div>`;
  $('#files').querySelectorAll('button').forEach(b=>b.onclick=()=>showFile(b.dataset.f));
  showFile(file&&a.files.includes(file)?file:a.files[0],line);
}}
function showFile(f,line){{
  const t=document.querySelector(`template[data-file="${{f}}"]`), box=$('#code'); box.innerHTML=t.innerHTML; box.scrollTop=0;
  $('#files').querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.f===f));
  $('#fns').innerHTML=Object.entries(D.funcs[f]||{{}}).sort((x,y)=>x[1]-y[1]).map(([n,l])=>`<button data-l="${{l}}">${{n}}</button>`).join('');
  $('#fns').querySelectorAll('button').forEach(b=>b.onclick=()=>jump(+b.dataset.l));
  if(line) jump(line);
}}
function jump(line){{
  const box=$('#code'), row=box.querySelector(`[data-n="${{line}}"]`); if(!row) return;
  box.querySelectorAll('.target').forEach(r=>r.classList.remove('target')); row.classList.add('target');
  box.scrollTop=row.offsetTop-box.offsetTop-60;
}}
document.querySelectorAll('.node').forEach(n=>{{const go=()=>{{showAgent(n.dataset.k);$('#panel').scrollIntoView({{behavior:'smooth'}})}};n.onclick=go;n.onkeydown=e=>{{if(e.key==='Enter'||e.key===' '){{e.preventDefault();go()}}}};}});
const owner=f=>Object.keys(D.agents).find(k=>D.agents[k].files[0]===f)||Object.keys(D.agents).find(k=>D.agents[k].files.includes(f));
function showWalk(title){{
  $('#walkTabs').querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.textContent===title));
  $('#walk').innerHTML=D.walk[title].map((s,i)=>`<li><button data-i="${{i}}">${{esc(s.text)}} <small>${{s.file}} · ${{s.fn}}()</small></button></li>`).join('');
  $('#walk').querySelectorAll('button').forEach(b=>b.onclick=()=>{{
    const s=D.walk[title][+b.dataset.i]; $('#walk').querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));
    showAgent(owner(s.file),s.file,s.line); $('#panel').scrollIntoView({{behavior:'smooth'}});
  }});
  $('#case').innerHTML=D.cases[title]||'';
}}
Object.keys(D.walk).forEach(t=>{{const b=document.createElement('button');b.textContent=t;b.onclick=()=>showWalk(t);$('#walkTabs').appendChild(b)}});
showWalk('Correlation Agent'); showAgent('corr');
</script></body></html>"""
    (ROOT / "docs" / "agent_architecture.html").write_text(page, encoding="utf-8")
    markdown(files, funcs)
    print(f"docs/agent_architecture.html: {len(A)} boxes, {len(EDGES)} handovers checked, {len(files)} files, {commented:,} comment lines")


if __name__ == "__main__":
    build()
