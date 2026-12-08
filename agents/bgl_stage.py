"""BGL anomaly stage: parse once (streaming, about 5 min), run the rack detector, then grade both BGL detectors.
    python agents/bgl_stage.py [--reparse]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA, OUT = ROOT / "data" / "processed", ROOT / "outputs" / "bgl_detector"

if __name__ == "__main__":
    raw = ROOT / "data" / "raw" / "bgl" / "BGL.log"
    if "--reparse" in sys.argv or not (DATA / "windows_5m_rack.parquet").exists():
        # its own process: the parser has top-level modules ("config", "common") that would shadow other agents'
        subprocess.run([sys.executable, str(ROOT / "agents" / "log_analyst" / "run.py"), "parse", "--input", str(raw),
                        "--out", str(DATA)], check=True)
    from agents.anomaly_detector.run import run
    r = run({"data_dir": str(DATA), "out_dir": str(OUT)})            # cached unless the parsed data changed
    print(f"{len(r['anomalies'])} rack alerts, {len(r['suppressed'])} load spikes left quiet")
    score = ROOT / "outputs" / "scorecard_bgl.json"
    if not score.exists() or score.stat().st_mtime < (OUT / "meta.json").stat().st_mtime:
        subprocess.run([sys.executable, str(ROOT / "evaluation" / "score_bgl.py")], check=True)
    early = ROOT / "outputs" / "precursors.json"
    if not early.exists() or early.stat().st_mtime < (OUT / "meta.json").stat().st_mtime:
        subprocess.run([sys.executable, str(ROOT / "analysis" / "precursors.py")], check=True, stdout=subprocess.DEVNULL)
