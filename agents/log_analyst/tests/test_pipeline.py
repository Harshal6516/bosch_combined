"""End-to-end tests on a slice of the real BGL log and the LogHub samples."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent1 import run_agent1
from handoff.data_prep import build_bgl_table
from handoff.episodes import build_episodes
from tests.real_slice import write_slice

SAMPLES = Path(__file__).resolve().parents[1] / "data/raw/samples"


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    path = tmp_path_factory.mktemp("real") / "bgl_slice.log"
    write_slice(path)
    table, templates, profile = build_bgl_table(path, backend="mini")
    return path, table, templates, profile


def test_agent1_stats_are_consistent_on_real_sample(tmp_path):
    r = run_agent1(SAMPLES / "BGL_2k.log", out_dir=tmp_path / "o", backend="mini", plots=True)
    s = r.summary
    assert s["total_records"] == 2000 == s["parsed_success"] + s["parsed_partial"] + s["parse_failed"]
    assert sum(s["severity_distribution"].values()) == s["parsed_success"] + s["parsed_partial"]
    assert r.templates["count"].sum() == s["parsed_success"] + s["parsed_partial"]
    assert r.window_features()["total_events"].sum() == s["parsed_success"]
    assert s["dataset_labels"] == {"normal": 1857, "abnormal": 143}  # as counted in the LogHub sample
    for f in ["events.csv", "events.jsonl", "templates.csv", "window_features.csv", "summary.json",
              "summary.txt", "parse_failures.csv", "templates_registry.json", "plots/events_over_time.png"]:
        assert (tmp_path / "o" / f).exists(), f
    first = json.loads((tmp_path / "o/events.jsonl").read_text().splitlines()[0])
    assert {"dataset", "timestamp", "source", "component", "severity", "event_id", "event_template",
            "parameters", "raw_message", "label", "parse_status"} <= set(first)
    ev = r.evidence(severity="FATAL", limit=2)
    assert len(ev) == 2 and ev[0]["raw_message"].count(" FATAL ") == 1


def test_agent1_openstack_sample(tmp_path):
    r = run_agent1(SAMPLES / "OpenStack_2k.log", out_dir=tmp_path / "o", backend="mini", plots=False)
    assert r.dataset == "openstack" and r.summary["parse_failed"] == 0
    assert r.summary["dataset_labels"] == {}  # no labels in this file -> none invented


def test_every_line_is_kept(real):
    _, table, _, profile = real
    assert len(table) == profile["lines_read"] and (~table["parse_ok"]).sum() == profile["parse_failures"]


def test_episodes(real):
    _, table, _, _ = real
    eps = build_episodes(table, gap_min=30)
    assert len(eps) > 0
    assert (eps["end_epoch"] >= eps["start_epoch"]).all() and eps["episode_id"].is_unique
