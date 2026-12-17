import argparse
import os
from datetime import datetime

import pandas as pd
from influxdb import InfluxDBClient

# Credentials come from the environment, never hardcoded here - set
# INFLUXDB_PASSWORD before running this script.
INFLUX_CONFIG = {
    "host": "homeassistant-moeders.tailaa77ef.ts.net",
    "port": 8086,
    "username": "boris",
    "password": os.environ.get("INFLUXDB_PASSWORD", ""),
    "database": "homeassistant",
    "ssl": False,  # Changed from True to False - InfluxDB often runs without SSL
    "verify_ssl": False,
}

# Map HA entity IDs (of the form sensor.xyz) or InfluxDB entity IDs to the
# kolomnamen in je test_data.csv.
# The importer will automatically strip a leading "sensor." prefix.
SENSOR_MAP = {
    # Use the actual InfluxDB entity for the current market price price sensor.
    "sensor.current_electricity_market_price": "sensor.current_electricity_market_price",  # €/kWh
    "sensor.thuis_power_production_now": "pv_power",  # W
    "sensor.outdoor_temperature": "outdoor_temp",  # °C
    "sensor.power_load_no_var_loads": "p_load_no_var",  # W
    "sensor.kwh_meter_vermogen": "electric_power",  # W
    "sensor.indoor_temperature": "room_temp",  # °C
    "sensor.leaving_water_temperature": "supply_temp",  # °C
    "sensor.solar_dhi": "dhi",  # W/m²
    "sensor.solar_dni": "dni",  # W/m²
    "sensor.solar_ghi": "ghi",  # W/m²
    "sensor.openweathermap_feels_like_temperature": "weathermap_feels_like_temp",  # °C
    "sensor.openweathermap_temperature": "weathermap_temp",  # °C
    "sensor.openweathermap_humidity": "humidity",  # %
    "sensor.openweathermap_wind_speed": "wind_speed",  # km/h
    "sensor.openweathermap_wind_bearing": "wind_bearing",  # degrees
    "sensor.climate_control_duty": "heatpump_duty",  # % (0-100)
    "sensor.gas_meter_gas": "gas_consumption",  # m3 per interval
    # Voeg hier extra HA sensoren toe als je ze wilt exporteren.
}

RETENTION_POLICY = "autogen"
DEFAULT_MEASUREMENT = "W"
SPECIAL_AGGREGATION = {
    "sensor.climate_control_duty": "time_weighted_mean",
}
STATEFUL_SENSORS = {"sensor.climate_control_duty"}
CUMULATIVE_DELTA_SENSORS = {"sensor.gas_meter_gas"}
INFLUX_FILL_POLICIES = {
    "sensor.thuis_power_production_now": "0",
    "sensor.indoor_temperature": "linear",
    "sensor.outdoor_temperature": "linear",
    "sensor.openweathermap_humidity": "linear",
    "sensor.openweathermap_wind_speed": "linear",
    "sensor.openweathermap_wind_bearing": "linear",
    "sensor.openweathermap_feels_like_temperature": "linear",
    "sensor.openweathermap_temperature": "linear",
    "sensor.leaving_water_temperature": "25",
    "sensor.solar_dhi": "0",
    "sensor.solar_dni": "0",
    "sensor.solar_ghi": "0",
}
PYTHON_CONSTANT_FILLS = {
    "pv_power": 0.0,
    "supply_temp": 25.0,
    "gas_consumption": 0.0,
    "dhi": 0.0,
    "dni": 0.0,
    "ghi": 0.0,
}
PYTHON_LINEAR_FILLS = [
    "room_temp",
    "outdoor_temp",
    "weathermap_feels_like_temp",
    "weathermap_temp",
    "humidity",
    "wind_speed",
    "wind_bearing",
]
STATE_VALUE_MAP = {
    "off": 0.0,
    "false": 0.0,
    "0": 0.0,
    "on": 1.0,
    "true": 1.0,
    "1": 1.0,
}


def get_client():
    return InfluxDBClient(
        host=INFLUX_CONFIG["host"],
        port=INFLUX_CONFIG["port"],
        username=INFLUX_CONFIG["username"] or None,
        password=INFLUX_CONFIG["password"] or None,
        database=INFLUX_CONFIG["database"],
        ssl=INFLUX_CONFIG["ssl"],
        verify_ssl=INFLUX_CONFIG["verify_ssl"],
    )


def parse_time(value: str) -> str:
    if value.endswith("Z"):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        dt = datetime.fromisoformat(value)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_entity_id(entity_id: str) -> str:
    if entity_id.startswith("sensor."):
        return entity_id[len("sensor.") :]
    return entity_id


def get_influx_fill_policy(entity_id: str) -> str:
    return INFLUX_FILL_POLICIES.get(entity_id, "null")


def discover_measurement(client, entity_id: str) -> str:
    """Auto-discover which measurement contains the given entity."""
    # Check cache first
    if hasattr(discover_measurement, "_measurement_cache"):
        if entity_id in discover_measurement._measurement_cache:
            return discover_measurement._measurement_cache[entity_id]
    else:
        discover_measurement._measurement_cache = {}

    try:
        # Get all available measurements
        measurements_query = "SHOW MEASUREMENTS"
        measurements_result = client.query(measurements_query)
        measurements = [m["name"] for m in measurements_result.get_points()]

        # Search for entity in each measurement
        for measurement in measurements:
            try:
                tag_query = f'SHOW TAG VALUES FROM "{measurement}" WITH KEY = "entity_id"'
                result = client.query(tag_query)
                points = list(result.get_points())

                # Check if our target entity_id is in the tag values
                for point in points:
                    if point.get("value") == entity_id:
                        # Cache the result
                        discover_measurement._measurement_cache[entity_id] = measurement
                        return measurement

            except Exception:
                continue

    except Exception as e:
        print(f"Error discovering measurement for {entity_id}: {e}")

    # Fallback to default measurement if not found
    print(f"Entity '{entity_id}' not found in any measurement, using default: {DEFAULT_MEASUREMENT}")
    return DEFAULT_MEASUREMENT


def build_query(
    entity_id: str,
    measurement: str,
    start_time: str,
    end_time: str,
    interval: str,
    fill_policy: str = "null",
) -> str:
    aggregation = SPECIAL_AGGREGATION.get(entity_id, "mean")
    return (
        f"SELECT {aggregation}(\"value\") AS \"value\" "
        f"FROM \"{INFLUX_CONFIG['database']}\".\"{RETENTION_POLICY}\".\"{measurement}\" "
        f"WHERE time >= '{start_time}' AND time < '{end_time}' "
        f"AND \"entity_id\" = '{entity_id}' "
        f"GROUP BY time({interval}) FILL({fill_policy})"
    )


def build_raw_query(entity_id: str, measurement: str, start_time: str, end_time: str) -> str:
    return (
        f"SELECT \"value\" "
        f"FROM \"{INFLUX_CONFIG['database']}\".\"{RETENTION_POLICY}\".\"{measurement}\" "
        f"WHERE time >= '{start_time}' AND time < '{end_time}' "
        f"AND \"entity_id\" = '{entity_id}' "
        f"ORDER BY time ASC"
    )


def build_pre_start_query(entity_id: str, measurement: str, start_time: str) -> str:
    return (
        f"SELECT last(\"value\") AS \"value\" "
        f"FROM \"{INFLUX_CONFIG['database']}\".\"{RETENTION_POLICY}\".\"{measurement}\" "
        f"WHERE time < '{start_time}' "
        f"AND \"entity_id\" = '{entity_id}'"
    )


def state_value_to_float(value) -> float:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in STATE_VALUE_MAP:
            return STATE_VALUE_MAP[normalized]
    return float(value)


def compute_time_weighted_mean(series: pd.Series, start_time: str, end_time: str, interval: str) -> pd.DataFrame:
    """Compute the average value of a stepwise state signal per interval."""
    start = pd.to_datetime(start_time)
    end = pd.to_datetime(end_time)
    freq = pd.to_timedelta(interval)

    series = series.sort_index()
    series = series[~series.index.duplicated(keep="last")]
    series = series.apply(state_value_to_float).dropna()

    result = []
    current = start
    while current < end:
        window_end = min(current + freq, end)
        numerator = 0.0
        denominator = 0.0

        for i in range(len(series) - 1):
            segment_start = series.index[i]
            segment_end = series.index[i + 1]
            overlap_start = max(segment_start, current)
            overlap_end = min(segment_end, window_end)
            overlap_seconds = (overlap_end - overlap_start).total_seconds()

            if overlap_seconds > 0:
                numerator += series.iloc[i] * overlap_seconds
                denominator += overlap_seconds

        value = float(numerator / denominator) if denominator > 0 else float("nan")
        result.append({"time": current, "value": value})
        current = window_end

    frame = pd.DataFrame(result).set_index("time")
    return frame


def compute_cumulative_delta(series: pd.Series, start_time: str, end_time: str, interval: str) -> pd.DataFrame:
    """Convert a cumulative meter reading to per-interval consumption."""
    start = pd.to_datetime(start_time)
    end = pd.to_datetime(end_time)
    freq = pd.to_timedelta(interval)

    series = pd.to_numeric(series.sort_index(), errors="coerce").dropna()
    series = series[~series.index.duplicated(keep="last")]
    if series.empty:
        return pd.DataFrame()

    interval_index = pd.date_range(start=start, end=end - freq, freq=freq)
    if interval_index.empty:
        return pd.DataFrame()

    start_value = float(series.iloc[0])
    last_values = series.resample(freq).last().reindex(interval_index).ffill()
    deltas = last_values.diff()
    deltas.iloc[0] = last_values.iloc[0] - start_value
    deltas = deltas.clip(lower=0.0).fillna(0.0)
    return deltas.to_frame(name="value")


def query_stateful_sensor(client, entity_id: str, measurement: str, start_time: str, end_time: str, interval: str) -> pd.DataFrame:
    raw_query = build_raw_query(entity_id, measurement, start_time, end_time)
    print(f"Querying raw state changes for {entity_id} from measurement {measurement}")
    result = client.query(raw_query)
    points = list(result.get_points())

    pre_start_query = build_pre_start_query(entity_id, measurement, start_time)
    pre_start_result = client.query(pre_start_query)
    pre_start_points = list(pre_start_result.get_points())

    start_dt = pd.to_datetime(start_time)
    end_dt = pd.to_datetime(end_time)

    if points:
        df = pd.DataFrame(points)
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time")
    else:
        df = pd.DataFrame(columns=["time", "value"])

    if pre_start_points:
        anchor_value = pre_start_points[0]["value"]
    elif not df.empty:
        anchor_value = df["value"].iloc[0]
        print(
            f"Warning: no prior state available for {entity_id} before {start_time}; "
            f"assuming first observed value {anchor_value} from interval start."
        )
    else:
        print(f"No raw or prior state returned for {entity_id}.")
        return pd.DataFrame()

    anchor = pd.DataFrame([{"time": start_dt, "value": anchor_value}])
    if df.empty:
        df = anchor
    else:
        df = pd.concat([anchor, df], ignore_index=True).sort_values("time")

    tail = pd.DataFrame([{"time": end_dt, "value": df["value"].iloc[-1]}])
    df = pd.concat([df, tail], ignore_index=True)

    df = df.set_index("time")["value"]
    df = df[~df.index.duplicated(keep="last")]
    return compute_time_weighted_mean(df, start_time, end_time, interval)


def query_cumulative_delta_sensor(client, entity_id: str, measurement: str, start_time: str, end_time: str, interval: str) -> pd.DataFrame:
    raw_query = build_raw_query(entity_id, measurement, start_time, end_time)
    print(f"Querying cumulative meter deltas for {entity_id} from measurement {measurement}")
    result = client.query(raw_query)
    points = list(result.get_points())

    pre_start_query = build_pre_start_query(entity_id, measurement, start_time)
    pre_start_result = client.query(pre_start_query)
    pre_start_points = list(pre_start_result.get_points())

    start_dt = pd.to_datetime(start_time)

    if points:
        df = pd.DataFrame(points)
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time")
    else:
        df = pd.DataFrame(columns=["time", "value"])

    if pre_start_points:
        anchor_value = pre_start_points[0]["value"]
    elif not df.empty:
        anchor_value = df["value"].iloc[0]
        print(
            f"Warning: no prior meter value available for {entity_id} before {start_time}; "
            "first exported interval may be underestimated."
        )
    else:
        print(f"No raw or prior meter data returned for {entity_id}.")
        return pd.DataFrame()

    anchor = pd.DataFrame([{"time": start_dt, "value": anchor_value}])
    if df.empty:
        df = anchor
    else:
        df = pd.concat([anchor, df], ignore_index=True).sort_values("time")

    series = df.set_index("time")["value"]
    series = series[~series.index.duplicated(keep="last")]
    return compute_cumulative_delta(series, start_time, end_time, interval)


def query_sensor(client, entity_id: str, start_time: str, end_time: str, interval: str) -> pd.DataFrame:
    normalized_id = normalize_entity_id(entity_id)
    measurement = discover_measurement(client, normalized_id)
    if entity_id in STATEFUL_SENSORS:
        return query_stateful_sensor(client, normalized_id, measurement, start_time, end_time, interval)
    if entity_id in CUMULATIVE_DELTA_SENSORS:
        return query_cumulative_delta_sensor(client, normalized_id, measurement, start_time, end_time, interval)

    fill_policy = get_influx_fill_policy(entity_id)
    query = build_query(normalized_id, measurement, start_time, end_time, interval, fill_policy)
    print(f"Querying {entity_id} -> {normalized_id} from measurement {measurement} with FILL({fill_policy})")
    result = client.query(query)
    points = list(result.get_points())
    if not points:
        print(f"No data returned for {entity_id} (normalized {normalized_id}).")
        return pd.DataFrame()

    df = pd.DataFrame(points)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")["value"].to_frame()
    return df


def apply_fill_fallbacks(df: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining edge gaps that InfluxQL FILL(linear) cannot interpolate."""
    for column, value in PYTHON_CONSTANT_FILLS.items():
        if column not in df.columns:
            df[column] = value
        else:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(value)

    for column in PYTHON_LINEAR_FILLS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            df[column] = df[column].interpolate(method="time", limit_direction="both")

    return df


def main():
    parser = argparse.ArgumentParser(description="Export InfluxDB data for EMHASS model testing.")
    parser.add_argument("--start", required=True, help="Start time in ISO format, e.g. 2026-03-04T00:00:00Z")
    parser.add_argument("--end", required=True, help="End time in ISO format, e.g. 2026-05-01T00:00:00Z")
    parser.add_argument("--interval", default="15m", help="Resample interval, e.g. 15m")
    parser.add_argument("--output", default="influx_export.csv", help="Output CSV filename")
    args = parser.parse_args()

    start_time = parse_time(args.start)
    end_time = parse_time(args.end)
    interval = args.interval

    client = get_client()

    frames = []
    for entity_id, column_name in SENSOR_MAP.items():
        df_sensor = query_sensor(client, entity_id, start_time, end_time, interval)
        if df_sensor.empty:
            continue
        df_sensor = df_sensor.rename(columns={"value": column_name})
        frames.append(df_sensor)

    if not frames:
        print("No data was retrieved for any sensor. Controleer de entity_id values en de InfluxDB-verbinding.")
        return

    df_out = pd.concat(frames, axis=1)
    df_out = df_out.sort_index()
    df_out = apply_fill_fallbacks(df_out)
    df_out.index.name = "timestamp"
    df_out.to_csv(args.output, index=True)
    print(f"Exported {len(df_out)} rows to {args.output}")


if __name__ == "__main__":
    main()
