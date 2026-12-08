"""What each workflow step needs, checked before it runs, with the command that provides it.
    python agents/preflight.py        # lists everything missing; exit code 1 if anything is
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FETCH = "run `python scripts/fetch_data.py`"
LAB = "record the lab runs with `python lab/run_lab.py` (about 2 hours, see README)"
MODELS = "train them with the scripts in training/, or copy a teammate's outputs/ folder"
EARLIER = "an earlier workflow step makes it: fix that step first"

BGL = ("data/raw/bgl/BGL.log", FETCH)
OPENSTACK = [(f"data/raw/openstack/{n}", FETCH) for n in
             ("openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log", "anomaly_labels.txt")]
HDFS = ("loghub/HDFS/HDFS_2k.log", FETCH)
SUMMARIES = [(f"outputs/log_agent/{d}.json", EARLIER) for d in ("BGL", "OpenStack", "HDFS")]

# step name in agents/run_demo.py -> [(path or glob, how to get it)]
NEEDS = {
    "Log Analysis Agent": [BGL, HDFS, *OPENSTACK[:3]],
    "BGL Rack Detector": [BGL],
    "OpenStack Timing Agent": OPENSTACK,
    "Evaluator Agent": [("outputs/*_findings.jsonl", MODELS)],
    "Correlation Agent": [*SUMMARIES, BGL],
    "Prediction Agent": [BGL, *SUMMARIES],
    "Prediction (CPU/memory)": [(f"data/{d}/*.log", LAB) for d in ("lab", "lab_quiet", "lab_test")],
    "End-to-end trace": [BGL, ("outputs/risk/BGL.json", EARLIER)],
    "Pipeline publish": SUMMARIES,
}
# produced by earlier steps, so not worth listing before the run starts
LATER = EARLIER


def missing(step, root=ROOT):
    """-> list of plain sentences, one per thing this step lacks."""
    return [f"{path} is missing: {fix}" for path, fix in NEEDS.get(step, []) if not any(root.glob(path))]


def report(root=ROOT):
    """everything a user has to provide that is not there yet (not what the workflow itself produces)."""
    out = {}
    for needs in NEEDS.values():
        for path, fix in needs:
            if fix != LATER and not any(root.glob(path)):
                out[path] = f"{path} is missing: {fix}"
    return list(out.values())


if __name__ == "__main__":
    problems = report()
    print("\n".join(problems) or "everything the workflow needs is here")
    sys.exit(1 if problems else 0)
