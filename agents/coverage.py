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


def scenarios():
    lab = load("risk/Lab.json")["metrics"]
    logs, both = lab["logs_only"], lab["logs_plus_metrics"]
    by = both["by_fault"]
    share = lambda k: by[k]["warned"] / max(by[k]["failures"], 1)
    fault = lambda m, k: f"{m['by_fault'][k]['warned']} of {m['by_fault'][k]['failures']}"
    bgl_risk, bgl = load("risk/BGL.json")["metrics"]["model"], load("log_agent/BGL.json")["evaluation"]
    rack, boot = load("scorecard_bgl.json")["rows"]["rack detector, all alerts"], load("openstack_timing.json")
    incidents = [i for d in ("BGL", "OpenStack", "HDFS") for i in load(f"incidents_corr/{d}.json")]
    many = sum(len(i["servers"]) > 1 for i in incidents)
    both_agents = sum(len(i.get("agents", [])) > 1 for i in incidents)
    spikes_fa, spikes = (int(n) for n in str(both["spike_runs_with_false_alarm"]).split(" of "))
    row = lambda name, s, number, data, section: dict(name=name, status=status(s), number=number, data=data, section=section)
    return [
        row("Errors rising before a failure", rack["early_recall"],
            f"real BGL: the rack detector warns before {rack['early_recall']:.0%} of failures and detects "
            f"{rack['detected_recall']:.0%}; the BGL forecast model has precision {bgl_risk['precision']:.1%}",
            "real BGL", "risk"),
        row("CPU or memory rising before degradation", min(share("memory_leak"), share("cpu_overload")),
            f"memory leak warned {fault(both, 'memory_leak')} (logs only {fault(logs, 'memory_leak')}), CPU overload "
            f"{fault(both, 'cpu_overload')}",
            "lab: our toy service, faults triggered on purpose", "end-to-end"),
        row("Many services failing from one root cause", None,
            f"{many} incidents on real logs span several servers, {both_agents} are seen by 2+ agents; these datasets "
            f"have no root-cause labels",
            "real logs", "incidents"),
        row("Response-time spike before an outage", share("slow_dependency"),
            f"lab: warned before {fault(both, 'slow_dependency')} outages, median {by['slow_dependency']['median_lead_s']:.0f} s "
            f"ahead; real OpenStack: {boot['caught']} of {boot['failures']} injected VM failures caught by their slow boot step",
            "lab (our toy service) and real OpenStack", "end-to-end"),
        row("Normal spikes versus real anomalies", 1 - spikes_fa / max(spikes, 1),
            f"real BGL: {bgl['normal_spike_windows']} volume spikes left quiet, {bgl['normal_spike_windows_with_real_alerts']} of "
            f"them held real alerts; lab: false alarm in {both['spike_runs_with_false_alarm']} harmless bursts",
            "real BGL and lab", "anomalies"),
    ]


def datasets():
    out = []
    kind = dict(BGL="infrastructure (supercomputer)", HDFS="infrastructure (distributed file system)",
                OpenStack="cloud services, application and infrastructure")
    boot, host = load("openstack_timing.json"), load("openstack_timing.json")["host"]
    known = dict(BGL=f"alert labels: {load('log_agent/BGL.json')['evaluation']['labelled_alert_bursts']} alert bursts",
                 HDFS=f"block labels: {load('C_hdfs_lstm_metrics.json')['n_pos']:,} failed blocks in the full set (model C)",
                 OpenStack=f"{boot['failures']} VMs with injected failures")
    readings = dict(OpenStack=f"read from log messages (API p95 up to {host['api_p95_failure_s']} s, RAM up to "
                              f"{host['ram_failure_max']}%, vCPU up to {host['vcpu_failure_max']}%)")
    for name in ("BGL", "HDFS", "OpenStack"):
        s = load(f"log_agent/{name}.json")
        sev = s["severity"]
        out.append(dict(
            name=name, kind=kind[name], lines=s["lines"], period=[t[:16] for t in s["time_range"]],
            components=len(s["services"]), warnings=sev.get("WARN", 0),
            errors=sum(n for k, n in sev.items() if k not in ("INFO", "WARN", "DEBUG")),
            metrics=readings.get(name, "none in this dataset"), known_failures=known[name]))
    lab = load("risk/Lab.json")["metrics"]
    out.append(dict(name="Lab", kind="our toy service in containers", metrics="measured CPU, memory and response time",
                    known_failures=f"{lab['logs_plus_metrics']['failures']} faults triggered on purpose in {lab['test_runs']} test runs"))
    return out


def build():
    return dict(scenarios=scenarios(), datasets=datasets(), scope=[dict(item=i, what=w) for i, w in SCOPE])


if __name__ == "__main__":
    report = build()
    json.dump(report, open(OUT / "coverage.json", "w", encoding="utf-8"), indent=1)
    for s in report["scenarios"]:
        print(f"{s['status']:8} {s['name']}: {s['number']}")
    for d in report["datasets"]:
        print(d)
