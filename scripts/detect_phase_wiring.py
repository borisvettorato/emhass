"""Detect which electrical phase (L1/L2/L3) a device is wired to, by
comparing its own power sensor against three per-phase grid-power sensors
(e.g. a Dutch P1 smart meter's "vermogen fase 1/2/3") in InfluxDB.

Two checks, in order:
1. Sibling-sensor shortcut: some sub-meters publish their own phase
   breakdown directly as a same-device "<entity>_fase_N" sensor. When one
   exists and is numerically identical to the base sensor, that IS the
   phase - no correlation needed.
2. Correlation fallback: resample the device's power sensor and each
   phase's net power to a common bucket over the lookback window, and
   report which phase correlates most strongly (Pearson r). A load
   physically on a given phase should track that phase's net power far
   more closely than the other two whenever it switches on and off.

This is a one-time setup diagnostic for the config keys the per-phase
power-balance feature reads (load_phase, battery_phase,
heatpump_room_phase, ev_charger_phase) - physical wiring doesn't change,
so it is not part of the solver and does not run live; see AGENTS.md
Section 4 on keeping HA/integration-specific concerns out of core. Read
the printed recommendation and set the matching config key by hand.

Usage:
    python scripts/detect_phase_wiring.py sensor.kwh_meter_vermogen \\
        --host 100.86.95.53 --days 30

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
            index = pd.to_datetime([p["time"] for p in points], utc=True)
            return pd.Series([p["value"] for p in points], index=index, name=entity_id)
    return pd.Series(dtype=float, name=entity_id)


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
