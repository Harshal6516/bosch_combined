"""Brief coverage: what the assignment asks for, and the measured number that backs each item.
No new analysis: every number is read from outputs/.   python agents/coverage.py  -> outputs/coverage.json
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"

# what was left out on purpose (the brief lists these as out of scope)
SCOPE = [
    ("Full monitoring platform", "Kafka, Elasticsearch and Kibana are a single-node local store for the demo, not a monitoring product"),
    ("Dynatrace or Grafana integration", "none"),
    ("Live production integration", "none: historical datasets and a lab container on this laptop"),
    ("Kubernetes or multi-cluster", "none: Docker Compose on one machine"),
    ("Anything touching shared infrastructure", "none: every port binds to 127.0.0.1"),
]


def load(path):
    return json.load(open(OUT / path, encoding="utf-8"))


def status(share):
    """'covered' needs at least 80% of the measured cases; None means there are no labels to score."""
    return "not scored" if share is None else "covered" if share >= 0.8 else "partial"


def rising_errors():
    rack, risk = load("scorecard_bgl.json")["rows"]["rack detector, all alerts"], load("risk/BGL.json")["metrics"]["model"]
    return rack["early_recall"], (f"real BGL: the rack detector warns before {rack['early_recall']:.0%} of failures and detects "
                                  f"{rack['detected_recall']:.0%}; the BGL forecast model has precision {risk['precision']:.1%}")


def lab_faults():
    m = load("risk/Lab.json")["metrics"]
    return m, m["logs_only"], m["logs_plus_metrics"], m["logs_plus_metrics"]["by_fault"]


def resources():
    _, logs, both, by = lab_faults()
    fault = lambda m, k: f"{m['by_fault'][k]['warned']} of {m['by_fault'][k]['failures']}"
    share = min(by[k]["warned"] / max(by[k]["failures"], 1) for k in ("memory_leak", "cpu_overload"))
    return share, (f"memory leak warned {fault(both, 'memory_leak')} (logs only {fault(logs, 'memory_leak')}), "
                   f"CPU overload {fault(both, 'cpu_overload')}")


def one_cause():
    incidents = [i for d in ("BGL", "OpenStack", "HDFS") for i in load(f"incidents_corr/{d}.json")]
    return None, (f"{sum(len(i['servers']) > 1 for i in incidents)} incidents on real logs span several servers, "
                  f"{sum(len(i.get('agents', [])) > 1 for i in incidents)} are seen by 2+ agents; these datasets have no root-cause labels")


def slow_response():
    _, _, _, by = lab_faults()
    boot, slow = load("openstack_timing.json"), by["slow_dependency"]
    return slow["warned"] / max(slow["failures"], 1), (
        f"lab: warned before {slow['warned']} of {slow['failures']} outages, median {slow['median_lead_s']:.0f} s ahead; "
        f"real OpenStack: {boot['caught']} of {boot['failures']} injected VM failures caught by their slow boot step")


def spikes():
    _, _, both, _ = lab_faults()
    bgl = load("log_agent/BGL.json")["evaluation"]
    wrong, total = (int(n) for n in str(both["spike_runs_with_false_alarm"]).split(" of "))
    return 1 - wrong / max(total, 1), (
        f"real BGL: {bgl['normal_spike_windows']} volume spikes left quiet, {bgl['normal_spike_windows_with_real_alerts']} of "
        f"them held real alerts; lab: false alarm in {both['spike_runs_with_false_alarm']} harmless bursts")


# (scenario, how to measure it, what data that is, dashboard section)
ROWS = [
    ("Errors rising before a failure", rising_errors, "real BGL", "risk"),
    ("CPU or memory rising before degradation", resources, "lab: our toy service, faults triggered on purpose", "end-to-end"),
    ("Many services failing from one root cause", one_cause, "real logs", "incidents"),
    ("Response-time spike before an outage", slow_response, "lab (our toy service) and real OpenStack", "end-to-end"),
    ("Normal spikes versus real anomalies", spikes, "real BGL and lab", "anomalies"),
]


def scenarios():
    out = []
    for name, measure, data, section in ROWS:
        try:
            share, number = measure()
            state = status(share)
        except FileNotFoundError as e:
            state, number = "not available", f"needs {Path(e.filename).relative_to(OUT).as_posix()}: run python agents/preflight.py"
        out.append(dict(name=name, status=state, number=number, data=data, section=section))
    return out


def datasets():
    out = []
    kind = dict(BGL="infrastructure (supercomputer)", HDFS="infrastructure (distributed file system)",
                OpenStack="cloud services, application and infrastructure")

    def optional(path):
        return load(path) if (OUT / path).exists() else None

    boot, hdfs = optional("openstack_timing.json"), optional("C_hdfs_lstm_metrics.json")
    for name in ("BGL", "HDFS", "OpenStack"):
        s = optional(f"log_agent/{name}.json")
        if not s:
            continue
        sev, readings, known = s["severity"], "none in this dataset", "not available"
        if name == "BGL":
            known = f"alert labels: {s['evaluation']['labelled_alert_bursts']} alert bursts"
        elif name == "HDFS" and hdfs:
            known = f"block labels: {hdfs['n_pos']:,} failed blocks in the full set (model C)"
        elif name == "OpenStack" and boot:
            host = boot["host"]
            known = f"{boot['failures']} VMs with injected failures"
            readings = (f"read from log messages (API p95 up to {host['api_p95_failure_s']} s, RAM up to "
                        f"{host['ram_failure_max']}%, vCPU up to {host['vcpu_failure_max']}%)")
        out.append(dict(name=name, kind=kind[name], lines=s["lines"], period=[t[:16] for t in s["time_range"]],
                        components=len(s["services"]), warnings=sev.get("WARN", 0),
                        errors=sum(n for k, n in sev.items() if k not in ("INFO", "WARN", "DEBUG")),
                        metrics=readings, known_failures=known))
    if lab := optional("risk/Lab.json"):
        m = lab["metrics"]
        out.append(dict(name="Lab", kind="our toy service in containers", metrics="measured CPU, memory and response time",
                        known_failures=f"{m['logs_plus_metrics']['failures']} faults triggered on purpose in {m['test_runs']} test runs"))
    return out


def build():
    return dict(scenarios=scenarios(), datasets=datasets(), scope=[dict(item=i, what=w) for i, w in SCOPE])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    report = build()
    json.dump(report, open(OUT / "coverage.json", "w", encoding="utf-8"), indent=1)
    for s in report["scenarios"]:
        print(f"{s['status']:8} {s['name']}: {s['number']}")
    for d in report["datasets"]:
        print(d)
