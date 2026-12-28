#!/usr/bin/env python3

import importlib.util
import json
import pathlib
import tempfile
import unittest

from emhass import utils
from emhass.command_line import _COMFORT_PROFILE_LABEL_CUSTOM
from emhass.mqtt_discovery import (
    _apply_selection,
    _comfort_profile_options,
    _current_state_label,
    _deadline_str_to_mqtt_state,
    _deadline_topics,
    _manual_loads,
    _mqtt_state_to_deadline_str,
    _program_topics,
    _room_slug,
    _topics,
    _washdata_program_options,
    _washdata_select_entity_id,
    build_deadline_discovery_payload,
    build_discovery_payload,
    build_program_discovery_payload,
    comfort_profile_entity_id,
    deadline_entity_id,
    mqtt_discovery_loop,
    parse_command_topic,
    parse_deadline_command_topic,
    parse_program_command_topic,
    program_select_entity_id,
    publish_discovery_configs,
    publish_program_discovery_configs,
)
from emhass.persistence import update_manual_load_deadline_hour

root = pathlib.Path(utils.get_root(__file__, num_parent=2))


class _FakeRh:
    """Minimal stand-in for RetrieveHass.get_entity_state_and_attributes -
    returns a canned payload per entity_id, with no real network/HA access
    anywhere (matches this file's own no-real-connection rule)."""

    def __init__(self, payloads: dict):
        self._payloads = payloads

    async def get_entity_state_and_attributes(self, entity_id: str):
        return self._payloads.get(entity_id)


class _FakeClient:
    """Records every publish() call instead of touching any real broker."""

    def __init__(self):
        self.published: list[tuple[str, str]] = []

    async def publish(self, topic, payload, retain=True):
        self.published.append((topic, payload))


class TestMqttDiscovery(unittest.IsolatedAsyncioTestCase):
    """mqtt_discovery.py - all mocked/local, no real network connection
    anywhere in this file (MQTT itself is never actually opened; only the
    pure topic/payload-building, state-label-derivation, and
    schedule-write-through logic is exercised)."""

    def setUp(self):
        self.tmp_dir = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.emhass_conf = {"data_path": self.tmp_dir}
        self.logger, _ = utils.get_logger(
            __name__,
            {
                "data_path": self.tmp_dir,
                "root_path": root / "src/emhass/",
                "defaults_path": root / "src/emhass/data/config_defaults.json",
            },
            save_to_file=False,
        )

    # ---- topic/payload shape ----

    def test_room_slug_sanitizes_name(self):
        self.assertEqual(_room_slug("Woonkamer"), "woonkamer")
        self.assertEqual(_room_slug("Living Room!!"), "living_room")

    def test_topics_shape(self):
        topics = _topics("homeassistant", "Woonkamer", "Monday")
        self.assertEqual(
            topics["config"], "homeassistant/select/emhass/woonkamer_monday_comfortprofiel/config"
        )
        self.assertEqual(
            topics["command"], "homeassistant/select/emhass/woonkamer_monday_comfortprofiel/set"
        )
        self.assertEqual(
            topics["state"], "homeassistant/select/emhass/woonkamer_monday_comfortprofiel/state"
        )

    def test_discovery_payload_has_required_ha_fields(self):
        topics = _topics("homeassistant", "Woonkamer", "Monday")
        payload = build_discovery_payload("Woonkamer", "Monday", topics, ["Comfort", "Economy"])
        self.assertEqual(payload["command_topic"], topics["command"])
        self.assertEqual(payload["state_topic"], topics["state"])
        self.assertEqual(payload["options"], ["Comfort", "Economy"])
        self.assertIn("unique_id", payload)
        self.assertEqual(payload["device"]["identifiers"], ["emhass"])

    def test_discovery_payload_sets_explicit_object_id(self):
        topics = _topics("homeassistant", "Woonkamer", "Monday")
        payload = build_discovery_payload("Woonkamer", "Monday", topics, [])
        self.assertEqual(payload["object_id"], "woonkamer_monday_comfortprofiel")

    def test_comfort_profile_entity_id_matches_discovery_object_id(self):
        topics = _topics("homeassistant", "Woonkamer", "Saturday")
        payload = build_discovery_payload("Woonkamer", "Saturday", topics, [])
        self.assertEqual(
            comfort_profile_entity_id("Woonkamer", "Saturday"), f"select.emhass_{payload['object_id']}"
        )

    async def test_publish_discovery_configs_clears_before_republishing(self):
        """Home Assistant was observed keeping an entity's old `options` list
        across a plain config-payload update - only an empty-retained clear
        immediately before the fresh payload made it pick up new options."""
        (self.tmp_dir / "room_thermal_schedule.json").write_text(
            json.dumps(
                {
                    "weekSchedule": {
                        "Monday": {"Woonkamer": [{"slot": i, "temp_min": 18.0, "temp_max": 22.0} for i in range(48)]}
                    },
                    "presets": {"Comfort": [{"temp_min": 18.0, "temp_max": 22.0}] * 48},
                }
            ),
            encoding="utf-8",
        )
        client = _FakeClient()
        topics_list = await publish_discovery_configs(client, self.emhass_conf, self.logger, "homeassistant")
        self.assertEqual(len(topics_list), 7)  # one Woonkamer config topic per day of week
        monday_config_topic = _topics("homeassistant", "Woonkamer", "Monday")["config"]
        monday_publishes = [p for t, p in client.published if t == monday_config_topic]
        self.assertEqual(len(monday_publishes), 2)
        self.assertEqual(monday_publishes[0], "")  # the clear
        self.assertIn("Comfort", json.loads(monday_publishes[1])["options"])

    def test_parse_command_topic_round_trips(self):
        topics = _topics("homeassistant", "Woonkamer", "Saturday")
        self.assertEqual(
            parse_command_topic(topics["command"], "homeassistant"), ("woonkamer", "Saturday")
        )

    def test_parse_command_topic_rejects_unrelated_topics(self):
        self.assertIsNone(parse_command_topic("some/other/topic/set", "homeassistant"))
        topics = _topics("homeassistant", "Woonkamer", "Monday")
        # the config topic (not /set) must not parse as a command
        self.assertIsNone(parse_command_topic(topics["config"], "homeassistant"))

    def test_comfort_profile_options_always_includes_custom_label(self):
        self.assertEqual(
            _comfort_profile_options({"Comfort": [], "Economy": []}),
            ["Comfort", "Economy", _COMFORT_PROFILE_LABEL_CUSTOM],
        )
        self.assertEqual(_comfort_profile_options({}), [_COMFORT_PROFILE_LABEL_CUSTOM])

    # ---- derived state label (reuses command_line._label_day_profile) ----

    def test_current_state_label_matches_saved_preset(self):
        comfort = [{"temp_min": 18.0, "temp_max": 22.0}] * 48
        presets = {"Comfort": comfort}
        week_schedule = {
            "Monday": {
                "Woonkamer": [
                    {"slot": i, "temp_min": s["temp_min"], "temp_max": s["temp_max"]}
                    for i, s in enumerate(comfort)
                ]
            }
        }
        self.assertEqual(
            _current_state_label(week_schedule, "Woonkamer", "Monday", presets), "Comfort"
        )

    def test_current_state_label_custom_when_no_preset_matches(self):
        presets = {"Comfort": [{"temp_min": 18.0, "temp_max": 22.0}] * 48}
        week_schedule = {
            "Monday": {
                "Woonkamer": [{"slot": i, "temp_min": 21.0, "temp_max": 24.0} for i in range(48)]
            }
        }
        self.assertEqual(
            _current_state_label(week_schedule, "Woonkamer", "Monday", presets),
            _COMFORT_PROFILE_LABEL_CUSTOM,
        )

    def test_current_state_label_custom_when_no_presets_saved_at_all(self):
        week_schedule = {
            "Monday": {
                "Woonkamer": [{"slot": i, "temp_min": 21.0, "temp_max": 24.0} for i in range(48)]
            }
        }
        self.assertEqual(
            _current_state_label(week_schedule, "Woonkamer", "Monday", {}),
            _COMFORT_PROFILE_LABEL_CUSTOM,
        )

    def test_current_state_label_none_when_room_day_absent(self):
        self.assertIsNone(_current_state_label({}, "Woonkamer", "Monday", {}))

    # ---- command -> schedule write-through ----

    def _seed_presets(self, presets: dict) -> None:
        (self.tmp_dir / "room_thermal_schedule.json").write_text(
            json.dumps({"weekSchedule": {}, "presets": presets}), encoding="utf-8"
        )

    async def test_apply_selection_writes_through_and_returns_room_day(self):
        economy = [{"temp_min": 15.0, "temp_max": 19.0}] * 48
        self._seed_presets({"Economy": economy})
        result = await _apply_selection(
            self.emhass_conf,
            self.logger,
            {"woonkamer": "Woonkamer"},
            "woonkamer",
            "Tuesday",
            "Economy",
        )
        self.assertEqual(result, ("Woonkamer", "Tuesday"))
        blob = json.loads((self.tmp_dir / "room_thermal_schedule.json").read_bytes())
        saved = blob["weekSchedule"]["Tuesday"]["Woonkamer"]
        self.assertEqual([s["temp_min"] for s in saved], [15.0] * 48)
        self.assertEqual([s["temp_max"] for s in saved], [19.0] * 48)

    async def test_apply_selection_rejects_unknown_profile(self):
        self._seed_presets({"Economy": [{"temp_min": 15.0, "temp_max": 19.0}] * 48})
        result = await _apply_selection(
            self.emhass_conf, self.logger, {"woonkamer": "Woonkamer"}, "woonkamer", "Tuesday", "not_a_real_profile"
        )
        self.assertIsNone(result)
        blob = json.loads((self.tmp_dir / "room_thermal_schedule.json").read_bytes())
        self.assertEqual(blob["weekSchedule"], {})

    async def test_apply_selection_rejects_custom_label(self):
        """_COMFORT_PROFILE_LABEL_CUSTOM is never a real preset key - selecting
        it (an informational-only option) must be a no-op, never a write."""
        self._seed_presets({"Economy": [{"temp_min": 15.0, "temp_max": 19.0}] * 48})
        result = await _apply_selection(
            self.emhass_conf,
            self.logger,
            {"woonkamer": "Woonkamer"},
            "woonkamer",
            "Tuesday",
            _COMFORT_PROFILE_LABEL_CUSTOM,
        )
        self.assertIsNone(result)

    async def test_apply_selection_rejects_unresolvable_room(self):
        self._seed_presets({"Economy": [{"temp_min": 15.0, "temp_max": 19.0}] * 48})
        result = await _apply_selection(
            self.emhass_conf, self.logger, {}, "unknown_room", "Tuesday", "Economy"
        )
        self.assertIsNone(result)

    # ---- zero-config / optional-dependency guards ----

    async def test_mqtt_discovery_loop_exits_cleanly_without_broker_host(self):
        """No mqtt_broker_host configured -> logs and returns, no exception,
        no aiomqtt import attempted at all (checked before the import)."""
        input_data_dict = {"retrieve_hass_conf": {}}
        await mqtt_discovery_loop(input_data_dict, self.emhass_conf, self.logger)

    async def test_mqtt_discovery_loop_raises_clear_error_without_aiomqtt(self):
        if importlib.util.find_spec("aiomqtt") is not None:
            self.skipTest("aiomqtt is installed in this environment; this test covers its absence")
        input_data_dict = {"retrieve_hass_conf": {"mqtt_broker_host": "localhost"}}
        with self.assertRaises(ImportError):
            await mqtt_discovery_loop(input_data_dict, self.emhass_conf, self.logger)

    # ---- manual-load deadline-hour (`time` entity) ----

    def test_manual_loads_is_generic_over_config(self):
        optim_conf = {
            "is_manual_load": [True, False, True],
            "load_names": ["Vaatwasser", "washing_machine", "boiler_1"],
        }
        self.assertEqual(_manual_loads(optim_conf), [(0, "Vaatwasser"), (2, "boiler_1")])

    def test_deadline_topics_shape(self):
        topics = _deadline_topics("homeassistant", "Vaatwasser")
        self.assertEqual(
            topics["config"], "homeassistant/time/emhass/vaatwasser_deadline_uur/config"
        )
        self.assertEqual(
            topics["command"], "homeassistant/time/emhass/vaatwasser_deadline_uur/set"
        )

    def test_deadline_discovery_payload_has_required_ha_fields(self):
        topics = _deadline_topics("homeassistant", "Vaatwasser")
        payload = build_deadline_discovery_payload("Vaatwasser", topics)
        self.assertEqual(payload["command_topic"], topics["command"])
        self.assertEqual(payload["state_topic"], topics["state"])
        self.assertNotIn("min", payload)
        self.assertNotIn("max", payload)
        self.assertNotIn("step", payload)

    def test_deadline_discovery_payload_sets_explicit_object_id(self):
        topics = _deadline_topics("homeassistant", "Vaatwasser")
        payload = build_deadline_discovery_payload("Vaatwasser", topics)
        self.assertEqual(payload["object_id"], "vaatwasser_deadline_uur")

    def test_deadline_entity_id_matches_discovery_object_id(self):
        topics = _deadline_topics("homeassistant", "washing_machine")
        payload = build_deadline_discovery_payload("washing_machine", topics)
        self.assertEqual(deadline_entity_id("washing_machine"), f"time.emhass_{payload['object_id']}")

    def test_deadline_str_mqtt_state_round_trip(self):
        self.assertEqual(_deadline_str_to_mqtt_state("18:00"), "18:00:00")
        self.assertEqual(_deadline_str_to_mqtt_state("08:30"), "08:30:00")
        self.assertEqual(_deadline_str_to_mqtt_state(""), "")
        self.assertEqual(_mqtt_state_to_deadline_str("18:00:00"), "18:00")
        self.assertEqual(_mqtt_state_to_deadline_str("08:30:00"), "08:30")
        self.assertEqual(_mqtt_state_to_deadline_str("08:30"), "08:30")
        self.assertEqual(_mqtt_state_to_deadline_str(""), "")
        # unparsable input is rejected (None), never silently misread as a time
        self.assertIsNone(_mqtt_state_to_deadline_str("not a time"))
        self.assertIsNone(_mqtt_state_to_deadline_str("25:00"))

    def test_parse_deadline_command_topic_round_trips(self):
        topics = _deadline_topics("homeassistant", "Vaatwasser")
        self.assertEqual(parse_deadline_command_topic(topics["command"], "homeassistant"), "vaatwasser")
        self.assertIsNone(parse_deadline_command_topic("some/other/topic/set", "homeassistant"))

    async def test_update_manual_load_deadline_hour_writes_config(self):
        config_path = self.tmp_dir / "config.json"
        config_path.write_text(
            json.dumps({"manual_load_deadline_hour": ["", ""]}), encoding="utf-8"
        )
        emhass_conf = {"data_path": self.tmp_dir, "config_path": config_path}
        ok = await update_manual_load_deadline_hour(emhass_conf, self.logger, 0, "18:00")
        self.assertTrue(ok)
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["manual_load_deadline_hour"], ["18:00", ""])

    async def test_update_manual_load_deadline_hour_rejects_out_of_range_index(self):
        config_path = self.tmp_dir / "config.json"
        config_path.write_text(
            json.dumps({"manual_load_deadline_hour": [""]}), encoding="utf-8"
        )
        emhass_conf = {"data_path": self.tmp_dir, "config_path": config_path}
        ok = await update_manual_load_deadline_hour(emhass_conf, self.logger, 5, "18:00")
        self.assertFalse(ok)

    # ---- manual-load program choice (EMHASS-owned `select`, options sourced live from WashData) ----

    def test_washdata_select_entity_id_matches_real_naming(self):
        self.assertEqual(_washdata_select_entity_id("wasmachine"), "select.wasmachine_cyclusprogramma")

    async def test_washdata_program_options_drops_auto_detect(self):
        rh = _FakeRh(
            {
                "select.wasmachine_cyclusprogramma": {
                    "state": "auto_detect",
                    "attributes": {"options": ["auto_detect", "Katoen 40", "Katoen 60"]},
                }
            }
        )
        options = await _washdata_program_options(rh, "wasmachine")
        self.assertEqual(options, ["Katoen 40", "Katoen 60"])

    async def test_washdata_program_options_none_when_entity_missing(self):
        rh = _FakeRh({})
        self.assertIsNone(await _washdata_program_options(rh, "wasmachine"))

    async def test_washdata_program_options_none_when_only_auto_detect(self):
        rh = _FakeRh(
            {
                "select.vaatwasser_cyclusprogramma": {
                    "state": "auto_detect",
                    "attributes": {"options": ["auto_detect"]},
                }
            }
        )
        self.assertIsNone(await _washdata_program_options(rh, "vaatwasser"))

    def test_program_topics_shape(self):
        topics = _program_topics("homeassistant", "Vaatwasser")
        self.assertEqual(topics["config"], "homeassistant/select/emhass/vaatwasser_programma/config")
        self.assertEqual(topics["command"], "homeassistant/select/emhass/vaatwasser_programma/set")

    def test_program_discovery_payload_sets_explicit_object_id_and_options(self):
        topics = _program_topics("homeassistant", "Vaatwasser")
        payload = build_program_discovery_payload("Vaatwasser", ["Eco"], topics)
        self.assertEqual(payload["object_id"], "vaatwasser_programma")
        self.assertEqual(payload["options"], ["Eco"])
        self.assertEqual(payload["command_topic"], topics["command"])

    def test_program_select_entity_id_matches_discovery_object_id(self):
        topics = _program_topics("homeassistant", "washing_machine")
        payload = build_program_discovery_payload("washing_machine", ["Eco"], topics)
        self.assertEqual(
            program_select_entity_id("washing_machine"), f"select.emhass_{payload['object_id']}"
        )

    def test_parse_program_command_topic_round_trips(self):
        topics = _program_topics("homeassistant", "Vaatwasser")
        self.assertEqual(parse_program_command_topic(topics["command"], "homeassistant"), "vaatwasser")
        self.assertIsNone(parse_program_command_topic("some/other/topic/set", "homeassistant"))
        # a comfort-profile select's command topic must not parse as a program one
        other = _topics("homeassistant", "Woonkamer", "Monday")
        self.assertIsNone(parse_program_command_topic(other["command"], "homeassistant"))

    async def test_publish_program_discovery_configs_skips_load_without_washdata_device(self):
        optim_conf = {
            "is_manual_load": [True, True],
            "load_names": ["Vaatwasser", "washing_machine"],
            "load_washdata_device": ["", "wasmachine"],
            "load_washdata_enabled": [False, True],
        }
        rh = _FakeRh(
            {
                "select.wasmachine_cyclusprogramma": {
                    "state": "auto_detect",
                    "attributes": {"options": ["auto_detect", "Katoen 40", "Katoen 60"]},
                }
            }
        )
        client = _FakeClient()
        by_slug = await publish_program_discovery_configs(
            client, rh, optim_conf, self.logger, "homeassistant"
        )
        # Vaatwasser has no device configured -> skipped entirely
        self.assertNotIn("vaatwasser", by_slug)
        # washing_machine (device "wasmachine", enabled) -> published with real options
        self.assertIn("washing_machine", by_slug)
        index, load_name, options = by_slug["washing_machine"]
        self.assertEqual((index, load_name), (1, "washing_machine"))
        self.assertEqual(options, ["Katoen 40", "Katoen 60"])
        # initial state published is the first real option, never "auto_detect"
        state_topic = _program_topics("homeassistant", "washing_machine")["state"]
        self.assertIn((state_topic, "Katoen 40"), client.published)

    async def test_publish_program_discovery_configs_skips_when_device_enabled_but_unreadable(self):
        optim_conf = {
            "is_manual_load": [True],
            "load_names": ["Vaatwasser"],
            "load_washdata_device": ["vaatwasser"],
            "load_washdata_enabled": [True],
        }
        rh = _FakeRh({})  # select.vaatwasser_cyclusprogramma not readable
        client = _FakeClient()
        by_slug = await publish_program_discovery_configs(
            client, rh, optim_conf, self.logger, "homeassistant"
        )
        self.assertEqual(by_slug, {})
        self.assertEqual(client.published, [])


if __name__ == "__main__":
    unittest.main()
