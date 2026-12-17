import os

from influxdb import InfluxDBClient

# Credentials come from the environment, never hardcoded here - set
# INFLUXDB_PASSWORD before running this script.
client = InfluxDBClient(
    host="homeassistant-moeders.tailaa77ef.ts.net",
    port=8086,
    username="boris",
    password=os.environ.get("INFLUXDB_PASSWORD", ""),
    database="homeassistant",
    ssl=False,
    verify_ssl=False
)

terms = ["room", "supply", "humidity", "wind", "dhi", "dni", "ghi", "gas", "temperature", "power", "pv", "load"]
measurements = ["W", "°C", "EUR/kWh", "var", "kW", "kWh"]

for measurement in measurements:
    try:
        query = f'SHOW TAG VALUES FROM "{measurement}" WITH KEY = "entity_id"'
        entities = client.query(query)
        entity_list = [e["value"] for e in entities.get_points()]
        found = [e for e in entity_list if any(term in e.lower() for term in terms)]
        if found:
            print(f"Measurement {measurement}:")
            for e in sorted(found):
                print(f"  {e}")
    except Exception as e:
        print(f"Error checking {measurement}: {e}")
