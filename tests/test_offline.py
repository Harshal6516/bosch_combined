"""Checks that need no dataset, model or running service (they run in CI):  python tests/test_offline.py"""
import base64
import io
import os
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "agents"), str(ROOT / "scripts")]
from fastapi.testclient import TestClient  # noqa: E402

import coverage  # noqa: E402
import preflight  # noqa: E402
import fetch_data  # noqa: E402
from app import api  # noqa: E402

tmp = Path(tempfile.mkdtemp())

# the API imports, and its routes are there
paths = {r.path for r in api.app.routes}
assert {"/healthz", "/api/ask", "/api/incidents/{name}", "/api/risk/{name}", "/api/manifest"} <= paths, paths

# optional password: off by default, on when set, /healthz always open
c = TestClient(api.app)
os.environ.pop("LOGPULSE_DASHBOARD_PASSWORD", None)
assert c.get("/api/coverage").status_code == 200
os.environ["LOGPULSE_DASHBOARD_PASSWORD"] = "s3cret"
auth = lambda p: {"Authorization": "Basic " + base64.b64encode(f"u:{p}".encode()).decode()}
assert c.get("/api/coverage").status_code == 401 and c.get("/api/coverage", headers=auth("wrong")).status_code == 401
assert c.get("/api/coverage", headers={"Authorization": "Basic !!!"}).status_code == 401
assert c.get("/api/coverage", headers=auth("s3cret")).status_code == 200
assert c.get("/healthz").status_code == 200
del os.environ["LOGPULSE_DASHBOARD_PASSWORD"]

# preflight on an empty folder says exactly what is missing and how to get it
lacking = preflight.missing("BGL Rack Detector", tmp)
assert lacking == [f"data/raw/bgl/BGL.log is missing: {preflight.FETCH}"], lacking
assert any("lab/run_lab.py" in p for p in preflight.report(tmp)) and any("training/" in p for p in preflight.report(tmp))
assert not any("earlier workflow step" in p for p in preflight.report(tmp))

# with no results at all, coverage reports "not available" instead of crashing
coverage.OUT = tmp / "outputs"
report = coverage.build()
assert [s["status"] for s in report["scenarios"]] == ["not available"] * 5 and report["datasets"] == []

# archives are unpacked flat: a path inside the archive cannot write anywhere else
archive = tmp / "x.tar.gz"
with tarfile.open(archive, "w:gz") as t:
    info = tarfile.TarInfo("../../escape/BGL.log")
    info.size = 2
    t.addfile(info, io.BytesIO(b"ok"))
fetch_data.extract(archive, tmp / "out", ["BGL.log"])
assert (tmp / "out" / "BGL.log").read_bytes() == b"ok" and not (tmp.parent / "escape").exists()
print("all offline tests passed")
