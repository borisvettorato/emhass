"""Detect which electrical phase (L1/L2/L3) a device is wired to, by
comparing its own power sensor against three per-phase grid-power sensors
(e.g. a Dutch P1 smart meter's "vermogen fase 1/2/3") in InfluxDB.

Two modes:

1. Correlation mode (default, just an entity_id): sibling-sensor shortcut
   first (a same-device "<entity>_fase_N" sensor numerically identical to
   the base sensor - no correlation needed when one exists), else resample
   the device's power sensor and each phase's net power to a common bucket
   over the lookback window and correlate (Pearson r, full-series and
   peak-filtered - see each's docstring below for when each wins).

2. Event mode (--active-sensor, for a device with a real on/off indicator,
   e.g. a washing machine or dishwasher - see helper-selection's washdata
   pattern): for each real on/off session, compare each phase's power just
   before the session to its max during it - the phase with the largest
   jump wins that session. More robust than a blended correlation for an
   intermittent device (sharper signal, no dilution from idle time), and
   catches two things a correlation cannot:
   - A device that was physically moved to a different outlet partway
     through the lookback window (a real, confirmed case this session) -
     the winner tally is split chronologically in half to check for this;
     a lopsided disagreement between the two halves means a change
     happened partway through, and the second (more recent) half is what
     matters for tagging the device's CURRENT wiring.
   - Confounding by another load active on the same phases at the same
     time (--expected-power lets a session be flagged "quiet" when the
     combined jump across all three phases is close to the device's own
     rated power, i.e. nothing else of note happened then - the cleanest,
     most trustworthy sessions).

This is a one-time setup diagnostic for the config keys the per-phase
power-balance feature reads (load_phase, battery_phase,
heatpump_room_phase, ev_charger_phase) - physical wiring doesn't change,
so it is not part of the solver and does not run live; see AGENTS.md
Section 4 on keeping HA/integration-specific concerns out of core. Read
the printed recommendation and set the matching config key by hand.

Usage:
    python scripts/detect_phase_wiring.py sensor.kwh_meter_vermogen \\
        --host 100.86.95.53 --days 30

    python scripts/detect_phase_wiring.py sensor.wasmachine_vermogen \\
        --host 100.86.95.53 --days 90 \\
        --active-sensor binary_sensor.wasmachine_actief --expected-power 2200

Requires the `influxdb` package (already an EMHASS dependency) and
InfluxDB connection details: --host/--port/--database on the command
line, --secrets-path for the username/password (same secrets_emhass.yaml
EMHASS itself reads; defaults to the repo root).
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from influxdb import InfluxDBClient

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHASE_SENSORS = {
    "L1": "sensor.p1_meter_vermogen_fase_1",
    "L2": "sensor.p1_meter_vermogen_fase_2",
    "L3": "sensor.p1_meter_vermogen_fase_3",
}


def _read_secrets(secrets_path: Path) -> dict:
    text = secrets_path.read_text()

    def grab(key):
        m = re.search(rf"^{key}:\s*(.+)$", text, re.MULTILINE)
        return m.group(1).strip().strip('"').strip("'") if m else None

    return {"username": grab("influxdb_username"), "password": grab("influxdb_password")}


def _fetch_series(client, entity_id: str, measurements: list[str], start: str, end: str) -> pd.Series:
    """Pull one entity's numeric "value" field. Home Assistant's InfluxDB
    integration defaults to one measurement per unit_of_measurement, with
    the entity_id tag stored WITHOUT its domain prefix (e.g. "sensor.") -
    the unit isn't known up front either, so try every measurement until
    one has rows for this entity."""
    bare_id = entity_id.split(".", 1)[1] if "." in entity_id else entity_id
    for meas in measurements:
        query = (
            f'SELECT "value" FROM "{meas}" WHERE entity_id = \'{bare_id}\' '
            f"AND time >= '{start}' AND time <= '{end}'"
        )
        try:
            points = list(client.query(query).get_points())
        except Exception:
            continue
        if points:
            # InfluxDB's RFC3339 timestamps drop the fractional-seconds part
            # when it's exactly zero, so a short time window easily mixes
            # "...43Z" and "...43.123456Z" styles in one query - format
            # inference on a fixed pattern then raises; ISO8601 handles both.
            index = pd.to_datetime([p["time"] for p in points], format="ISO8601", utc=True)
            return pd.Series([p["value"] for p in points], index=index, name=entity_id)
    return pd.Series(dtype=float, name=entity_id)


def _fetch_sessions(client, active_sensor: str, start: str, end: str) -> list[tuple[str, str]]:
    """On/off sessions for a binary sensor, as (start, end) ISO timestamp
    pairs - entity_id stored without its domain prefix, same as
    _fetch_series."""
    bare_id = active_sensor.split(".", 1)[1] if "." in active_sensor else active_sensor
    query = (
        f'SELECT "state" FROM "state" WHERE entity_id = \'{bare_id}\' '
        f"AND time >= '{start}' AND time <= '{end}' ORDER BY time ASC"
    )
    points = list(client.query(query).get_points())
    sessions: list[tuple[str, str]] = []
    cur_start: str | None = None
    for p in points:
        on = p["state"] in ("on", "True", "true")
        if on and cur_start is None:
            cur_start = p["time"]
        elif not on and cur_start is not None:
            sessions.append((cur_start, p["time"]))
            cur_start = None
    return sessions


def detect_from_events(
    entity_id: str,
    active_sensor: str,
    expected_power_w: float | None,
    host: str,
    port: int,
    database: str,
    days: int,
    secrets_path: Path,
    phase_sensors: dict[str, str],
) -> None:
    creds = _read_secrets(secrets_path)
    client = InfluxDBClient(host=host, port=port, database=database, timeout=30, **creds)
    measurements = [p["name"] for p in client.query("SHOW MEASUREMENTS").get_points()]

    end = pd.Timestamp.utcnow()
    start = end - pd.Timedelta(days=days)
    start_s, end_s = start.isoformat(), end.isoformat()

    sessions = _fetch_sessions(client, active_sensor, start_s, end_s)
    print(f"Found {len(sessions)} real '{active_sensor}' on/off sessions in the last {days} days.")
    if not sessions:
        print("Nothing to analyze - try a longer --days window.")
        return

    baseline_lookback = pd.Timedelta(minutes=10)
    rows: list[tuple[pd.Timestamp, str, float]] = []
    for session_start, session_end in sessions:
        t0 = pd.Timestamp(session_start)
        before_start = (t0 - baseline_lookback).isoformat()
        before_end = t0.isoformat()
        deltas: dict[str, float] = {}
        for label, phase_entity in phase_sensors.items():
            before = _fetch_series(client, phase_entity, measurements, before_start, before_end)
            during = _fetch_series(client, phase_entity, measurements, session_start, session_end)
            if before.empty or during.empty:
                continue
            deltas[label] = float(during.max() - before.mean())
        if not deltas:
            continue
        winner = max(deltas, key=deltas.get)
        total_delta = sum(max(0.0, v) for v in deltas.values())
        rows.append((t0, winner, total_delta))

    if not rows:
        print("No phase data overlapped any session - nothing to report.")
        return

    def _tally(label: str, subset: list[tuple[pd.Timestamp, str, float]]) -> None:
        if not subset:
            print(f"  {label}: no sessions.")
            return
        counts = pd.Series([w for _, w, _ in subset]).value_counts()
        total = len(subset)
        breakdown = ", ".join(f"{lbl}={n} ({n / total * 100:.0f}%)" for lbl, n in counts.items())
        print(f"  {label} (n={total}): {breakdown}")

    print()
    print("Overall winner tally (phase with the largest jump each session):")
    _tally("All sessions", rows)

    # Chronological half-split: a device moved to a different outlet partway
    # through the window shows up as the two halves disagreeing about the
    # winner - a real case found this way this session (a washing machine
    # moved outlets; the blended correlation over the full window landed on
    # a near coin-flip between the two real answers instead of either).
    mid = len(rows) // 2
    first_half, second_half = rows[:mid], rows[mid:]
    print()
    print("Chronological split (checks for the device having moved to a different outlet):")
    _tally(f"First half ({first_half[0][0].date()} to {first_half[-1][0].date()})", first_half)
    _tally(f"Second half ({second_half[0][0].date()} to {second_half[-1][0].date()})", second_half)
    first_winner = pd.Series([w for _, w, _ in first_half]).mode().iloc[0] if first_half else None
    second_winner = pd.Series([w for _, w, _ in second_half]).mode().iloc[0] if second_half else None
    changed = first_winner is not None and second_winner is not None and first_winner != second_winner

    # Quiet-only: sessions where the combined jump across all three phases
    # stayed close to the device's own rated power - nothing else of note
    # happened on any phase at the same time, so that session's winner is
    # trustworthy rather than possibly confounded by another load.
    if expected_power_w is not None:
        quiet = [r for r in rows if r[2] <= expected_power_w * 1.5]
        print()
        print(f"Quiet-only sessions (combined jump <= {expected_power_w * 1.5:.0f} W):")
        _tally("Quiet", quiet)
        quiet_recent = [r for r in quiet if r in second_half] if changed else quiet
    else:
        quiet_recent = None

    print()
    if changed:
        print(
            f"A phase change was detected: the first half favors {first_winner}, "
            f"the second favors {second_winner}. The device's CURRENT wiring is "
            f"what matters for tagging - use the second (most recent) half, "
            "preferably its quiet-only sessions if any."
        )
        recommended = (
            pd.Series([w for _, w, _ in quiet_recent]).mode().iloc[0]
            if quiet_recent
            else second_winner
        )
        print(f"Recommended tag based on recent data: {recommended!r}")
    elif expected_power_w is not None and quiet:
        recommended = pd.Series([w for _, w, _ in quiet]).mode().iloc[0]
        print(f"No phase change detected. Recommended tag (from quiet sessions): {recommended!r}")
    else:
        recommended = pd.Series([w for _, w, _ in rows]).mode().iloc[0]
        print(f"No phase change detected. Recommended tag (all sessions): {recommended!r}")


def detect(
    entity_id: str,
    host: str,
    port: int,
    database: str,
    days: int,
    resample: str,
    secrets_path: Path,
    phase_sensors: dict[str, str],
) -> None:
    creds = _read_secrets(secrets_path)
    client = InfluxDBClient(host=host, port=port, database=database, timeout=30, **creds)
    measurements = [p["name"] for p in client.query("SHOW MEASUREMENTS").get_points()]

    end = pd.Timestamp.utcnow()
    start = end - pd.Timedelta(days=days)
    start_s, end_s = start.isoformat(), end.isoformat()

    device = _fetch_series(client, entity_id, measurements, start_s, end_s)
    if device.empty:
        print(f"No data found for {entity_id} in the last {days} days.")
        return

    # Shortcut: a same-device "<entity>_fase_N" sibling sensor, if one
    # publishes an identical value to the base sensor.
    base = entity_id.removeprefix("sensor.")
    for label_num in ("1", "2", "3"):
        sibling_id = f"sensor.{base}_fase_{label_num}"
        sibling = _fetch_series(client, sibling_id, measurements, start_s, end_s)
        if sibling.empty:
            continue
        aligned = pd.concat([device, sibling], axis=1, join="inner").dropna()
        if not aligned.empty and np.allclose(
            aligned.iloc[:, 0], aligned.iloc[:, 1], atol=1.0, rtol=0.0
        ):
            print(
                f"Shortcut match: {sibling_id} is numerically identical to "
                f"{entity_id} across {len(aligned)} points - this device is "
                f"on phase L{label_num} (the same label that sub-meter itself uses)."
            )
            return

    # Correlation fallback. Fetch each phase's series once, reused for both
    # the full-series and the peak-filtered correlation below.
    device_r = device.resample(resample).mean()
    phase_series_r: dict[str, pd.Series] = {}
    for label, phase_entity in phase_sensors.items():
        phase_series = _fetch_series(client, phase_entity, measurements, start_s, end_s)
        if phase_series.empty:
            print(f"No data for {phase_entity} ({label}) - skipping.")
            continue
        phase_series_r[label] = phase_series.resample(resample).mean()

    def _correlate(device_series: pd.Series) -> dict[str, float]:
        out: dict[str, float] = {}
        for label, phase_r in phase_series_r.items():
            aligned = pd.concat([device_series, phase_r], axis=1, join="inner").dropna()
            if len(aligned) < 10:
                continue
            r = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
            if not np.isnan(r):
                out[label] = r
        return out

    def _report(title: str, correlations: dict[str, float]) -> tuple[str, float, float | None] | None:
        if not correlations:
            print(f"{title}: not enough data to correlate against any phase.")
            return None
        print(title)
        ranked = sorted(correlations.items(), key=lambda kv: -kv[1])
        for label, r in ranked:
            print(f"  {label}: r={r:.3f}")
        best_label, best_r = ranked[0]
        second_r = ranked[1][1] if len(ranked) > 1 else None
        return best_label, best_r, second_r

    full_result = _report(
        f"Correlation of {entity_id} against each phase's net power "
        f"({len(device)} device points, {resample} buckets):",
        _correlate(device_r),
    )

    # Peak-filtered correlation: an intermittent, low-duty-cycle device
    # (e.g. a washing machine) spends most of a long window near 0 W, which
    # dilutes the correlation above without adding real signal. Restricting
    # to the device's own active/peak moments (above its own 75th
    # percentile among nonzero readings) sharpens it - the same reasoning
    # as the event-based before/after checks used earlier by hand for the
    # heatpump and the Zappi, generalized into a reusable filter here.
    nonzero = device_r[device_r > 0]
    peak_result = None
    if len(nonzero) >= 10:
        threshold = nonzero.quantile(0.75)
        active = device_r[device_r > threshold]
        if len(active) >= 10:
            print()
            peak_result = _report(
                f"Peak-filtered correlation (device above its own 75th "
                f"percentile, {len(active)} of {len(device_r)} buckets):",
                _correlate(active),
            )

    print()
    # Prefer whichever method gave the more decisive result (higher best r),
    # not peak-filtering unconditionally: it sharpens the signal for an
    # intermittent device (washing machine, dishwasher - mostly idle, so
    # filtering out the dead time removes dilution, not information), but
    # weakens it for a near-continuously-modulating device like a heat pump
    # (restricting to only its top moments discards long stretches of real,
    # informative tracking instead).
    candidates = [r for r in (full_result, peak_result) if r is not None]
    if not candidates:
        print("Not enough data to correlate against any phase.")
        return
    chosen = max(candidates, key=lambda r: r[1])
    best_label, best_r, second_r = chosen
    source = "peak-filtered" if chosen is peak_result else "full-series"
    if second_r is not None and best_r - second_r < 0.1:
        print(
            f"Inconclusive ({source}): the best match ({best_label}, r={best_r:.3f}) "
            f"isn't clearly ahead of the next phase (r={second_r:.3f}). A longer "
            "--days window, a device with more on/off cycling, or the "
            "sibling-sensor shortcut above would give a cleaner answer."
        )
    else:
        print(
            f"Best match ({source}): {best_label} (r={best_r:.3f}) - a reasonable "
            f"basis for tagging this device {best_label!r} in config."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("entity_id", help="The device's own power sensor, e.g. sensor.kwh_meter_vermogen")
    parser.add_argument(
        "--host",
        default="localhost",
        help="InfluxDB host (default: localhost - override for a remote/Tailscale instance)",
    )
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--database", default="homeassistant")
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days (default: 30)")
    parser.add_argument(
        "--resample", default="5min", help="Resample bucket for the correlation (default: 5min)"
    )
    parser.add_argument("--secrets-path", default=str(ROOT / "secrets_emhass.yaml"))
    parser.add_argument(
        "--phase-sensor",
        action="append",
        default=[],
        metavar="L1=sensor.x",
        help=(
            "Override a phase's power sensor, e.g. --phase-sensor L1=sensor.my_meter_phase_1 "
            "(repeatable; default: this household's P1 meter sensors)"
        ),
    )
    parser.add_argument(
        "--active-sensor",
        default=None,
        help=(
            "A binary_sensor marking the device's real on/off sessions (e.g. "
            "binary_sensor.wasmachine_actief). When given, switches to event "
            "mode: a per-session winner tally, a chronological half-split "
            "(catches the device having moved to a different outlet), and "
            "--expected-power filtering - more robust than correlation mode "
            "for an intermittent device."
        ),
    )
    parser.add_argument(
        "--expected-power",
        type=float,
        default=None,
        help=(
            "The device's typical/rated power in W (event mode only). Flags a "
            "session 'quiet' - and so trustworthy - when the combined jump "
            "across all three phases stays within 1.5x this, meaning nothing "
            "else of note happened on any phase at the same time."
        ),
    )
    args = parser.parse_args()

    phase_sensors = dict(DEFAULT_PHASE_SENSORS)
    for override in args.phase_sensor:
        label, _, sensor = override.partition("=")
        if not label or not sensor:
            parser.error(f"--phase-sensor must be LABEL=entity_id, got {override!r}")
        phase_sensors[label] = sensor

    secrets_path = Path(args.secrets_path)
    if not secrets_path.is_file():
        sys.exit(f"Secrets file not found: {secrets_path}")

    if args.active_sensor is not None:
        detect_from_events(
            args.entity_id,
            args.active_sensor,
            args.expected_power,
            args.host,
            args.port,
            args.database,
            args.days,
            secrets_path,
            phase_sensors,
        )
        return

    detect(
        args.entity_id,
        args.host,
        args.port,
        args.database,
        args.days,
        args.resample,
        secrets_path,
        phase_sensors,
    )


if __name__ == "__main__":
    main()
