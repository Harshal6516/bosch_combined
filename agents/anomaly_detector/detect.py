"""Steps 1-6: prepare, rare templates, robust z, gate, events, alert budget."""
# Time differences.
from datetime import timedelta

# Numeric arrays.
import numpy as np
# Fast table engine for millions of lines.
import polars as pl
# Sliding views to compute past-only statistics quickly.
from numpy.lib.stride_tricks import sliding_window_view

# Settings and the list of alarm signals.
from .config import SIGNALS, Config


# Step 1: make a complete grid of 5-minute windows per rack.
def prepare(windows: pl.DataFrame, cfg: Config):
    """Keep only detector inputs, fill empty windows with zeros, return (grid, split time)."""
    # Counts used by the detector.
    counts = ["total", "errors", "unique_templates", "new_templates"]
    # Keep only inputs; drop unknown racks.
    w = windows.select("ts", "rack", *counts).filter(pl.col("rack") != "UNKNOWN")
    # Window length.
    step = timedelta(minutes=cfg.window_min)
    # First and last time.
    t0, t1 = w["ts"].min(), w["ts"].max()
    # Every window between them, in the same time type as the data.
    times = pl.DataFrame({"ts": pl.datetime_range(t0, t1, step, eager=True)}) \
        .with_columns(pl.col("ts").cast(w.schema["ts"]))
    # Build the grid.
    grid = (
        # Every rack times every window.
        w.select("rack").unique().join(times, how="cross")
        # Attach the real counts.
        .join(w, on=["rack", "ts"], how="left")
        # Silent windows are zeros, not gaps.
        .with_columns(pl.col(c).fill_null(0).cast(pl.Int64) for c in counts)
        # Derived signals.
        .with_columns(
            # Share of lines that are errors.
            pl.when(pl.col("total") > 0).then(pl.col("errors") / pl.col("total")).otherwise(0.0).alias("error_ratio"),
            # Log of volume, for the load-spike gate.
            pl.col("total").log1p().alias("log_total"))
        # Order by rack and time.
        .sort("rack", "ts")
    )
    # Split time: first 70% is for learning.
    split = t0 + int((t1 - t0) / step * cfg.train_fraction) * step
    # Return grid and split.
    return grid, split


# Step 2: count messages that were rare during the learning period.
def add_rare_templates(w: pl.DataFrame, logs: pl.LazyFrame, common: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Lines whose message family was rare or unseen in the TRAINING period, per window.

    common = template IDs that are not rare (wording.common_template_ids, learned before the split).
    """
    # Readable lines only.
    logs = logs.filter(pl.col("parse_ok")).select("ts", "rack", "template_id")
    # Build the counts.
    rare = (
        # Keep lines whose type is not common in the learning period.
        logs.join(common.lazy(), on="template_id", how="anti")
        # Per rack and window.
        .group_by("rack", pl.col("ts").dt.truncate(f"{cfg.window_min}m"))
        # Count them.
        .agg(pl.len().cast(pl.Int64).alias("rare_templates"))
        # Run the query.
        .collect()
        # Match time types.
        .with_columns(pl.col("ts").cast(w.schema["ts"]))
    )
    # Join onto the grid.
    return (w.join(rare, on=["rack", "ts"], how="left")
            # Zero where none.
            .with_columns(pl.col("rare_templates").fill_null(0)).sort("rack", "ts"))


# Step 3: how unusual is each value against its own past?
def _z_one_rack(x: np.ndarray, b: int, floor: float):
    """Median and z of each value against the b values BEFORE it. NaN while warming up."""
    # Past median.
    med = np.full(len(x), np.nan)
    # Score.
    z = np.full(len(x), np.nan)
    # Not enough history.
    if len(x) <= b:
        # Return empty.
        return med, z
    # Median of the previous b windows.
    med[b:] = pl.Series(x).rolling_median(window_size=b).to_numpy()[b - 1:-1]
    # Start at zero.
    z[b:] = 0.0
    # Only values above the median can score.
    above = np.nonzero(x > med)[0]          # only these can have a positive z (NaN compares False)
    # Views of the past, excluding the current value.
    past = sliding_window_view(x, b)        # past[i - b] = x[i-b : i], current value excluded
    # In chunks to limit memory.
    for chunk in np.array_split(above, max(1, len(above) // 5000)):
        # If any.
        if len(chunk):
            # Typical deviation of the past.
            mad = np.median(np.abs(past[chunk - b] - med[chunk, None]), axis=1)
            # Robust z-score, with a floor so quiet racks do not explode.
            z[chunk] = (x[chunk] - med[chunk]) / np.maximum(1.4826 * mad, floor)
    # Return median and score.
    return med, z


# Apply it to every rack and signal.
def robust_z(w: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Adds {signal}_baseline and z_{signal}, per rack. w must be sorted by rack, ts."""
    # Results per rack.
    parts = []
    # Each rack separately: it is compared only with itself.
    for part in w.partition_by("rack", maintain_order=True):
        # New columns.
        cols = []
        # Each signal.
        for c, floor in cfg.mad_floor.items():
            # Compute.
            med, z = _z_one_rack(part[c].to_numpy().astype(float), cfg.baseline_windows, floor)
            # Store baseline and score.
            cols += [pl.Series(f"{c}_baseline", med, nan_to_null=True), pl.Series(f"z_{c}", z, nan_to_null=True)]
        # Keep the rack.
        parts.append(part.with_columns(cols))
    # Combine.
    out = pl.concat(parts)
    # Apply minimum counts.
    return out.with_columns(
        # A score only counts if there are enough events behind it.
        pl.when(pl.col(cnt) >= k).then(pl.col(f"z_{c}")).otherwise(0.0).alias(f"z_{c}")
        # Per signal.
        for c, (cnt, k) in cfg.min_count.items())


# Step 4: decide which windows are flagged.
def fuse(w: pl.DataFrame, z_hard: float, cfg: Config, signals=SIGNALS, gate: bool = True) -> pl.DataFrame:
    # Highest score across signals.
    w = w.with_columns(pl.max_horizontal(pl.col(f"z_{c}").fill_null(0.0) for c in signals).alias("z_max"))
    # Load spike: volume up, but error signals normal.
    spike = (pl.col("z_log_total").fill_null(0.0) > cfg.spike_volume_z) & (pl.col("z_max") < cfg.z_soft)
    # Mark it.
    w = w.with_columns((spike if gate else pl.lit(False)).alias("is_load_spike"))
    # Flag unusual windows that are not load spikes.
    w = w.with_columns(((pl.col("z_max") >= z_hard) & ~pl.col("is_load_spike")).alias("flag"))
    # "serious" = the error share itself jumped; any other flag is only worth watching.
    # Serious when the error share itself jumped.
    return w.with_columns((pl.col("flag") & (pl.col("z_error_ratio").fill_null(0.0) >= z_hard)).alias("serious"))


# Step 5: merge neighbouring flagged windows into one event.
def to_events(w: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Merge flagged windows of one rack that start <= merge_gap_min apart.

    alert_time = end of the first flagged window: the earliest moment the alert could really be raised.
    level is decided by that first window, so it never uses later data. When a "watch" run turns serious,
    a new "serious" event starts there.
    """
    # Maximum gap inside an event.
    gap = pl.duration(minutes=cfg.merge_gap_min)
    # Window length.
    step = pl.duration(minutes=cfg.window_min)
    # Flagged windows in order.
    f = w.filter(pl.col("flag")).sort("rack", "ts").with_columns(
        # New run when the rack changes or the gap is long.
        ((pl.col("rack") != pl.col("rack").shift()) | (pl.col("ts").diff() > gap))
        # The very first row starts a run.
        .fill_null(True).alias("new_run")
    # Number the runs.
    ).with_columns(pl.col("new_run").cum_sum().alias("run")).with_columns(
        # A run that turns serious starts a new event at that point.
        (pl.col("new_run") | (pl.col("serious") & (pl.col("serious").cum_sum().over("run") == 1)))
        # Number the events.
        .cum_sum().alias("event"))
    # Summarise each event.
    events = (
        # Per event and rack.
        f.group_by("event", "rack")
        # Start and end.
        .agg(pl.col("ts").min().alias("start"), (pl.col("ts").max() + step).alias("end"),
             # Earliest moment it could be raised, and its strength.
             (pl.col("ts").min() + step).alias("alert_time"), pl.col("z_max").max().alias("score"),
             # Level from the first window only.
             pl.when(pl.col("serious").sort_by("ts").first()).then(pl.lit("serious"))
             # Otherwise watch.
             .otherwise(pl.lit("watch")).alias("level"))
        # In time order.
        .sort("start", "rack")
    )
    # Then apply the cooldown.
    return cooldown(events, cfg)


# Hold back repeats on the same rack.
def cooldown(events: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Hold back repeat alerts on one rack for cooldown_min. Past-only.

    A "watch" waits for any earlier kept alert; a "serious" one waits only for an earlier serious one.
    """
    # Quiet period.
    quiet = timedelta(minutes=cfg.cooldown_min)
    # Last raised time per rack, and decisions.
    last_any, last_serious, keep = {}, {}, []
    # Each event in order.
    for rack, t, level in zip(events["rack"], events["alert_time"], events["level"]):
        # Serious ones only wait for serious ones.
        last = last_serious if level == "serious" else last_any
        # Keep if the rack has been quiet long enough.
        keep.append(rack not in last or t - last[rack] >= quiet)
        # If kept.
        if keep[-1]:
            # Remember the time.
            last_any[rack] = t
            # And if serious.
            if level == "serious":
                # Remember that too.
                last_serious[rack] = t
    # Return the kept events.
    return events.filter(pl.Series(keep, dtype=pl.Boolean))


# Count moments: many racks at once count once.
def alert_moments(events: pl.DataFrame, cfg: Config) -> int:
    """Events on any rack starting within merge_gap_min of each other count once."""
    # Counter and current anchor.
    n, anchor = 0, None
    # Events by start time.
    for t in events["start"].sort():
        # A new moment if far enough from the anchor.
        if anchor is None or t - anchor > timedelta(minutes=cfg.merge_gap_min):
            # Count it.
            n, anchor = n + 1, t
    # Return.
    return n


# THE AGENT'S OWN DECISION LOOP: raise the threshold until alarm volume is acceptable.
def budget_loop(w: pl.DataFrame, split, cfg: Config):
    """Tighten z_hard until training alert moments/day fit the budget. Returns (z_hard, decisions)."""
    # Learning period only.
    train = w.filter(pl.col("ts") < split)
    # Its length in days.
    days = max((split - w["ts"].min()).total_seconds() / 86400, 1.0)
    # Starting threshold and a decision log.
    z, log = cfg.z_hard, []
    # A limited number of tries.
    for attempt in range(cfg.budget_max_tries + 1):
        # How many alarm moments per day at this threshold?
        rate = alert_moments(to_events(fuse(train, z, cfg), cfg), cfg) / days
        # Within budget.
        if rate <= cfg.budget_per_day:
            # Record the decision.
            log.append(f"{rate:.2f} alert moments/day <= {cfg.budget_per_day:g} -> keep z_hard {z:g}")
            # Done.
            break
        # Out of tries.
        if attempt == cfg.budget_max_tries:
            # Record that too.
            log.append(f"{rate:.2f}/day > {cfg.budget_per_day:g}: budget exceeded, emitting with z_hard {z:g}")
            # Stop.
            break
        # Too noisy: say so.
        log.append(f"{rate:.2f}/day > {cfg.budget_per_day:g} -> z_hard {z:g} -> {z + cfg.budget_step:g}")
        # And tighten.
        z += cfg.budget_step
    # Return threshold and the log shown on the dashboard.
    return z, log
