"""Scenario 5 on real BGL, "normal load spike vs real anomaly": when a rack's traffic jumps, who raises an alarm?
    python analysis/load_spike.py      (after agents/bgl_stage.py)  -> outputs/load_spike.json

Reads the rack detector's per-window scores (outputs/bgl_detector/scores.parquet). The failure labels
(failure_episodes.parquet) are used only to say which spikes were harmless. Unseen test period only.
- A spike = one rack's line volume far above its own last 24 h (z of log1p(lines) > spike_volume_z); spike windows on
  one rack <= 10 min apart are one spike.
- Pure traffic spike = the error SHARE stayed at or below the rack's usual level in every window: only volume rose.
- Harmless = no failure on that rack during the spike or in the 60 minutes after.
Rules compared on the same spikes (a rule "fires" when any window of the spike fires):
- plain error-count rule: errors in a window above the 99.5% training quantile (the rule in the detector's scorecard)
- rack detector as configured (default gate), and its "serious" alerts only
- rack detector with Config(gate_on_error_share=True): on a volume spike only an error-share jump may alarm
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.anomaly_detector.config import Config  # noqa: E402
from agents.anomaly_detector.detect import prepare  # noqa: E402

DATA, DET, OUT = ROOT / "data" / "processed", ROOT / "outputs" / "bgl_detector", ROOT / "outputs"
LEAD = timedelta(minutes=60)
RULES = {"plain error-count rule": "naive", "rack detector": "flag", "rack detector, serious only": "serious",
         "rack detector, error-share gate": "flag_share"}


def spikes(w: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    step, gap = timedelta(minutes=cfg.window_min), timedelta(minutes=cfg.merge_gap_min)
    s = (w.filter(pl.col("z_log_total") > cfg.spike_volume_z).sort("rack", "ts")
         .with_columns(((pl.col("rack") != pl.col("rack").shift()) | (pl.col("ts").diff() > gap))
                       .fill_null(True).cum_sum().alias("spike")))
    return s.group_by("spike", "rack").agg(
        pl.col("ts").min().alias("start"), (pl.col("ts").max() + step).alias("end"),
        *(pl.col(c).any() for c in RULES.values()),
        (pl.col("error_ratio") <= pl.col("error_ratio_baseline").fill_null(0.0)).all().alias("pure_traffic"))


def near_failure(s: pl.DataFrame, episodes: pl.DataFrame) -> pl.DataFrame:
    hit = (s.join(episodes.select(pl.col("main_rack").alias("rack"), pl.col("start").alias("f_start"),
                                  pl.col("end").alias("f_end")), on="rack")
           .filter((pl.col("f_start") < pl.col("end") + LEAD) & (pl.col("f_end") > pl.col("start")))
           .select("spike").unique())
    return s.with_columns(pl.col("spike").is_in(hit["spike"].implode()).alias("near_failure"))


def table(s: pl.DataFrame) -> dict:
    ok, bad = s.filter(~pl.col("near_failure")), s.filter(pl.col("near_failure"))
    out = dict(spikes=s.height, harmless=ok.height, near_failure=bad.height, rules={})
    for name, col in RULES.items():
        fa, caught = int(ok[col].sum()), int(bad[col].sum())
        out["rules"][name] = dict(harmless_alarmed=fa, harmless_alarmed_share=round(fa / max(ok.height, 1), 3),
                                  near_failure_alarmed=caught, near_failure_alarmed_share=round(caught / max(bad.height, 1), 3))
    return out


def main():
    cfg = Config()
    _, split = prepare(pl.read_parquet(DATA / "windows_5m_rack.parquet"), cfg)
    z_hard = json.load(open(DET / "scorecard.json"))["z_hard_used"]
    w = pl.read_parquet(DET / "scores.parquet")
    naive_thr = max(w.filter(pl.col("ts") < split)["errors"].quantile(0.995), 2)
    w = w.filter(pl.col("ts") >= split).with_columns(
        (pl.col("errors") > naive_thr).alias("naive"),
        ((pl.col("z_max") >= z_hard) & ~((pl.col("z_log_total").fill_null(0.0) > cfg.spike_volume_z)
                                         & (pl.col("z_error_ratio").fill_null(0.0) < cfg.z_soft))).alias("flag_share"))
    s = near_failure(spikes(w, cfg), pl.read_parquet(DATA / "failure_episodes.parquet"))
    # windows the gate of this run actually kept quiet (scored and high enough to alarm, but marked as load spike)
    gate_changed = w.filter(pl.col("is_load_spike") & (pl.col("z_max") >= z_hard)).height
    res = dict(test_period_from=str(split), z_hard=z_hard, naive_error_threshold=float(naive_thr),
               gate_on_error_share_in_this_run=cfg.gate_on_error_share,
               default_gate_windows_that_would_have_alarmed=gate_changed,
               pure_traffic=table(s.filter(pl.col("pure_traffic"))), all_volume_spikes=table(s))
    json.dump(res, open(OUT / "load_spike.json", "w", encoding="utf-8"), indent=1)
    for part in ("pure_traffic", "all_volume_spikes"):
        t = res[part]
        print(f"\n{part}: {t['spikes']} spikes, {t['harmless']} harmless, {t['near_failure']} near a failure")
        for name, r in t["rules"].items():
            print(f"  {name:34} harmless alarmed {r['harmless_alarmed_share']:6.1%}   near a failure alarmed "
                  f"{r['near_failure_alarmed_share']:6.1%}")
    print(f"\nwindows the default load-spike gate kept from alarming: {gate_changed}")


if __name__ == "__main__":
    main()
