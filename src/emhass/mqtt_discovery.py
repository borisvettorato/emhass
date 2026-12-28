"""MQTT Discovery for the per-room, per-day-of-week comfort schedule.

Home Assistant's own REST state-setting API (what command_line.py's
_publish_data already uses for every other EMHASS-published sensor) is
documented as display-only: "It does not talk to the device, and the next
update of the entity overwrites it. To control a device, call an action."
(https://contributors.home-assistant.io/core/internals/rest-api/). A
genuinely interactive dropdown therefore needs either a native Home
Assistant helper (input_select, wired up by hand per install) or MQTT
Discovery - the same mechanism standalone apps like Zigbee2MQTT, Tasmota
and ESPHome use to create real select/number/switch entities in Home
Assistant without writing a custom Python integration. This module builds
that for exactly one thing: a `select` entity per (room, day-of-week) pair,
letting a dashboard assign one of the user's own saved comfort presets
(room_thermal_schedule.json's "presets" blob, edited on thermal_comfort.html)
to that day, backed by the same room_thermal_schedule.json / web_server.save_room_schedule_day_logic
already used by thermal_comfort.html and the HTTP /room-schedule/day/<day>
endpoint - so there is exactly one implementation of "write this room+day's
schedule," never two.

aiomqtt is an optional dependency (the `mqtt` extra in pyproject.toml,
mirroring optimization_minlp.py's own pyscipopt pattern): importable
lazily, only at the point a caller actually tries to run the MQTT
background task, so the rest of EMHASS works unaffected with it absent.
mqtt_discovery_enabled defaults to false - zero-config behaviour is
unchanged, nothing here runs unless explicitly turned on.
"""

from __future__ import annotations

import logging

from emhass.command_line import (
    _COMFORT_PROFILE_LABEL_CUSTOM,
    _SCHEDULE_DAYS_NL,
    _label_day_profile,
)
from emhass.persistence import (
    load_json_blob,
    save_room_schedule_day_logic,
    update_manual_load_deadline_hour,
)

#: English day names, Monday-first - the keys room_thermal_schedule.json's
#: weekSchedule actually uses (see web_server._VALID_SCHEDULE_DAYS).
_SCHEDULE_DAYS_EN = list(_SCHEDULE_DAYS_NL.keys())

_NODE_ID = "emhass"
_DEVICE_BLOCK = {
    "identifiers": ["emhass"],
    "name": "EMHASS",
    "manufacturer": "EMHASS",
}


def _room_slug(room_name: str) -> str:
    """A safe MQTT-topic/object_id fragment for a room name (lowercase,
    spaces/non-alnum collapsed to underscores)."""
    slug = "".join(c.lower() if c.isalnum() else "_" for c in room_name)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "room"


def _object_id(room_name: str, day_en: str) -> str:
    return f"{_room_slug(room_name)}_{day_en.lower()}_comfortprofiel"


def _topics(discovery_prefix: str, room_name: str, day_en: str) -> dict[str, str]:
    object_id = _object_id(room_name, day_en)
    base = f"{discovery_prefix}/select/{_NODE_ID}/{object_id}"
    return {
        "config": f"{base}/config",
        "state": f"{base}/state",
        "command": f"{base}/set",
    }


async def _rooms_in_schedule(emhass_conf: dict, logger: logging.Logger) -> list[str]:
    """Every room name that appears under at least one day in the persisted
    weekly schedule - generic over whatever is actually configured, not
    hardcoded to "Woonkamer"."""
    blob = await load_json_blob(emhass_conf, "room_thermal_schedule.json", logger, default={})
    week_schedule = blob.get("weekSchedule") if isinstance(blob, dict) else None
    if not isinstance(week_schedule, dict):
        return []
    rooms: list[str] = []
    for day_sched in week_schedule.values():
        if not isinstance(day_sched, dict):
            continue
        for room_name in day_sched:
            if room_name not in rooms:
                rooms.append(room_name)
    return rooms


def build_discovery_payload(room_name: str, day_en: str, topics: dict[str, str], options: list[str]) -> dict:
    """The MQTT Discovery config payload for one (room, day) select entity.

    Field names/shape confirmed against
    https://www.home-assistant.io/integrations/select.mqtt/ : command_topic
    and options are required; unique_id is required for device grouping.

    ``options`` is the caller's own saved preset names (room_thermal_schedule.json's
    "presets" blob, edited on thermal_comfort.html) plus _COMFORT_PROFILE_LABEL_CUSTOM
    - always present so a day matching no real preset still has a reportable,
    declared state, but picking it is a no-op (see _apply_selection: it is never a
    key in the presets dict, so it always falls into the "unknown profile" branch).

    `object_id` is set explicitly, same reasoning as the deadline-hour
    payload below: a dashboard built ahead of deployment (e.g. a "mom's
    dashboard" day-of-week dropdown row) needs a deterministic entity_id
    rather than one left to HA's own name-slugging.
    """
    day_nl = _SCHEDULE_DAYS_NL[day_en]
    object_id = _object_id(room_name, day_en)
    return {
        "name": f"Comfortprofiel {room_name} - {day_nl}",
        "object_id": object_id,
        "unique_id": f"emhass_{object_id}",
        "command_topic": topics["command"],
        "state_topic": topics["state"],
        "options": options,
        "device": _DEVICE_BLOCK,
    }


def comfort_profile_entity_id(room_name: str, day_en: str) -> str:
    """The real select.* entity_id a comfort-profile select for this
    (room, day) will have in Home Assistant - mirrors deadline_entity_id,
    for one-time use by whatever builds a dashboard card referencing it."""
    return f"select.emhass_{_object_id(room_name, day_en)}"


def _current_state_label(week_schedule: dict, room_name: str, day_en: str, presets: dict) -> str | None:
    """_label_day_profile's result for this room+day, or None if that day
    has no entry for this room at all (nothing to report yet)."""
    day_sched = week_schedule.get(day_en)
    slots = day_sched.get(room_name) if isinstance(day_sched, dict) else None
    if not slots:
        return None
    day_min_temps = [s.get("temp_min") for s in slots if isinstance(s, dict)]
    day_max_temps = [s.get("temp_max") for s in slots if isinstance(s, dict)]
    return _label_day_profile(day_min_temps, day_max_temps, presets)


def _presets_from_blob(blob: object) -> dict:
    """The "presets" dict of a loaded room_thermal_schedule.json blob, or {}
    for a missing/malformed one - never raises."""
    presets = blob.get("presets") if isinstance(blob, dict) else None
    return presets if isinstance(presets, dict) else {}


def _comfort_profile_options(presets: dict) -> list[str]:
    """The select's full options list: every saved preset name, plus the
    always-present, never-a-real-preset _COMFORT_PROFILE_LABEL_CUSTOM."""
    return [*presets.keys(), _COMFORT_PROFILE_LABEL_CUSTOM]


async def publish_discovery_configs(client, emhass_conf: dict, logger: logging.Logger, discovery_prefix: str) -> list[dict[str, str]]:
    """Publish a retained discovery config for every (room, day) pair found
    in the persisted schedule. Returns the list of topic dicts published,
    so the caller can subscribe to exactly those command topics.

    Each config topic is cleared (an empty retained payload - standard MQTT
    Discovery removal) immediately before the fresh payload is published.
    Home Assistant was observed keeping an entity's *old* `options` list
    (from back when this module hardcoded werkdag/thuiswerkdag_weekend)
    across a plain config-payload update to new options, across multiple
    reconnect cycles - only a remove-then-recreate made it pick up a
    changed options list. Harmless on every other cycle: an immediately
    recreated entity with unchanged options is a no-op from Home
    Assistant's perspective.
    """
    rooms = await _rooms_in_schedule(emhass_conf, logger)
    blob = await load_json_blob(emhass_conf, "room_thermal_schedule.json", logger, default={})
    options = _comfort_profile_options(_presets_from_blob(blob))
    published: list[dict[str, str]] = []
    for room_name in rooms:
        for day_en in _SCHEDULE_DAYS_EN:
            topics = _topics(discovery_prefix, room_name, day_en)
            payload = build_discovery_payload(room_name, day_en, topics, options)
            await client.publish(topics["config"], payload="", retain=True)
            await client.publish(topics["config"], payload=_to_json(payload), retain=True)
            published.append({**topics, "room": room_name, "day": day_en})
    logger.info("mqtt_discovery: published %d discovery configs", len(published))
    return published


async def publish_current_states(client, emhass_conf: dict, logger: logging.Logger, topics_list: list[dict[str, str]]) -> None:
    """Publish each entity's current derived state (see _label_day_profile).
    A day/room with no stored data yet is skipped (nothing to report),
    leaving that entity's state retained-blank/unknown rather than lying."""
    blob = await load_json_blob(emhass_conf, "room_thermal_schedule.json", logger, default={})
    week_schedule = blob.get("weekSchedule") if isinstance(blob, dict) else {}
    if not isinstance(week_schedule, dict):
        week_schedule = {}
    presets = _presets_from_blob(blob)
    for topics in topics_list:
        label = _current_state_label(week_schedule, topics["room"], topics["day"], presets)
        if label is None:
            continue
        await client.publish(topics["state"], payload=label, retain=True)


async def publish_one_current_state(
    client, emhass_conf: dict, logger: logging.Logger, discovery_prefix: str, room_name: str, day_en: str
) -> None:
    """Re-publish a single entity's state right after a command is applied,
    so the dashboard reflects the change immediately rather than waiting
    for the next full republish cycle (or appearing to silently revert)."""
    topics = _topics(discovery_prefix, room_name, day_en)
    blob = await load_json_blob(emhass_conf, "room_thermal_schedule.json", logger, default={})
    week_schedule = blob.get("weekSchedule") if isinstance(blob, dict) else {}
    label = _current_state_label(
        week_schedule if isinstance(week_schedule, dict) else {},
        room_name,
        day_en,
        _presets_from_blob(blob),
    )
    if label is not None:
        await client.publish(topics["state"], payload=label, retain=True)


def _to_json(payload: dict) -> str:
    import orjson

    return orjson.dumps(payload).decode("utf-8")


def parse_command_topic(topic: str, discovery_prefix: str) -> tuple[str, str] | None:
    """Recover (object_id-derived room_day) from a command topic this
    module itself published discovery for - used by the listener to know
    which (room, day) an incoming message is for. Returns None for a topic
    this module did not construct (defensive - should not normally occur,
    since the listener only subscribes to topics it just published)."""
    prefix = f"{discovery_prefix}/select/{_NODE_ID}/"
    suffix = "/set"
    if not (topic.startswith(prefix) and topic.endswith(suffix)):
        return None
    object_id = topic[len(prefix) : -len(suffix)]
    if not object_id.endswith("_comfortprofiel"):
        return None
    object_id = object_id[: -len("_comfortprofiel")]
    for day_en in _SCHEDULE_DAYS_EN:
        suffix_day = f"_{day_en.lower()}"
        if object_id.endswith(suffix_day):
            return object_id[: -len(suffix_day)], day_en
    return None


async def _apply_selection(
    emhass_conf: dict,
    logger: logging.Logger,
    room_slug_to_name: dict[str, str],
    room_slug: str,
    day_en: str,
    profile_name: str,
) -> tuple[str, str] | None:
    """Translate an incoming (room_slug, day, profile_name) selection into a
    real schedule write via the shared save_room_schedule_day_logic.
    Returns (room_name, day_en) on success for the caller to re-publish
    that entity's state, or None if the selection was not one of the
    user's own saved presets (_COMFORT_PROFILE_LABEL_CUSTOM included - it
    is never a real preset key, so picking it is always a no-op) or the
    room could not be resolved."""
    blob = await load_json_blob(emhass_conf, "room_thermal_schedule.json", logger, default={})
    profile = _presets_from_blob(blob).get(profile_name)
    if not isinstance(profile, list):
        logger.warning("mqtt_discovery: unknown profile %r selected, ignoring", profile_name)
        return None
    room_name = room_slug_to_name.get(room_slug)
    if room_name is None:
        logger.warning("mqtt_discovery: could not resolve room slug %r, ignoring", room_slug)
        return None
    min_temps = [slot.get("temp_min") for slot in profile]
    max_temps = [slot.get("temp_max") for slot in profile]
    ok = await save_room_schedule_day_logic(emhass_conf, logger, day_en, room_name, min_temps, max_temps)
    if not ok:
        logger.error("mqtt_discovery: failed to save %s/%s = %s", room_name, day_en, profile_name)
        return None
    return room_name, day_en


def _deadline_object_id(load_name: str) -> str:
    return f"{_room_slug(load_name)}_deadline_uur"


def _deadline_topics(discovery_prefix: str, load_name: str) -> dict[str, str]:
    object_id = _deadline_object_id(load_name)
    base = f"{discovery_prefix}/time/{_NODE_ID}/{object_id}"
    return {"config": f"{base}/config", "state": f"{base}/state", "command": f"{base}/set"}


def build_deadline_discovery_payload(load_name: str, topics: dict[str, str]) -> dict:
    """Discovery payload for one manual load's deadline-hour `time` entity -
    a native HH:MM clock picker, not a number slider.

    Field names/shape confirmed against
    https://www.home-assistant.io/integrations/time.mqtt/: command_topic and
    state_topic carry a plain HH:MM[:SS] string; the platform's own picker
    replaces the min/max/step a `number` entity needed. `object_id` is set
    explicitly, same reasoning as the comfort-profile payload above, though
    HA has been observed here to slug the entity_id from `name` instead when
    the two disagree - confirm the real entity_id with a search rather than
    assuming this field wins.
    """
    object_id = _deadline_object_id(load_name)
    return {
        "name": f"Deadline {load_name}",
        "object_id": object_id,
        "unique_id": f"emhass_{object_id}",
        "command_topic": topics["command"],
        "state_topic": topics["state"],
        "device": _DEVICE_BLOCK,
    }


def deadline_entity_id(load_name: str) -> str:
    """The real time.* entity_id a deadline-hour entity for this load will
    have in Home Assistant - mirrors comfort_profile_entity_id, for one-time
    use by whatever builds a dashboard card referencing it."""
    return f"time.emhass_{_deadline_object_id(load_name)}"


def _deadline_str_to_mqtt_state(deadline: str) -> str:
    """The plain "HH:MM" manual_load_deadline_hour already stores (or "" for
    no deadline) to the "HH:MM:00" a `time` entity's state_topic expects. An
    empty manual_load_deadline_hour publishes "" too: unparseable as a time,
    it leaves the entity showing no value rather than a misleading sentinel."""
    deadline = (deadline or "").strip()
    if not deadline:
        return ""
    return f"{deadline}:00"


def _mqtt_state_to_deadline_str(payload: str) -> str | None:
    """The inverse of _deadline_str_to_mqtt_state, for an incoming command
    from the clock picker (HH:MM or HH:MM:SS). None means the payload is not
    a valid time - ignore it and log a warning, mirroring the previous
    non-numeric-payload guard."""
    payload = (payload or "").strip()
    if not payload:
        return ""
    parts = payload.split(":")
    if len(parts) < 2:
        return None
    try:
        h, m = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return f"{h:02d}:{m:02d}"


def _manual_loads(optim_conf: dict) -> list[tuple[int, str]]:
    """(index, load_name) for every deferrable load configured as manual -
    generic over whatever is_manual_load/load_names actually hold, not
    hardcoded to Vaatwasser/washing_machine by name."""
    is_manual = optim_conf.get("is_manual_load") or []
    load_names = optim_conf.get("load_names") or []
    return [
        (i, load_names[i] if i < len(load_names) and load_names[i] else f"load{i}")
        for i, manual in enumerate(is_manual)
        if manual
    ]


def parse_deadline_command_topic(topic: str, discovery_prefix: str) -> str | None:
    """The load-slug this deadline command topic is for, or None if this
    module did not construct it (defensive, mirrors parse_command_topic)."""
    prefix = f"{discovery_prefix}/time/{_NODE_ID}/"
    suffix = "_deadline_uur/set"
    if not (topic.startswith(prefix) and topic.endswith(suffix)):
        return None
    return topic[len(prefix) : -len(suffix)]


async def publish_deadline_discovery_configs(
    client, optim_conf: dict, logger: logging.Logger, discovery_prefix: str
) -> dict[str, tuple[int, str]]:
    """Publish a retained discovery config + current state for every manual
    load's deadline entity. Returns {load_slug: (load_index, load_name)} so
    the caller knows which load an incoming command topic is for."""
    by_slug: dict[str, tuple[int, str]] = {}
    manual_deadlines = optim_conf.get("manual_load_deadline_hour") or []
    for index, load_name in _manual_loads(optim_conf):
        topics = _deadline_topics(discovery_prefix, load_name)
        payload = build_deadline_discovery_payload(load_name, topics)
        await client.publish(topics["config"], payload=_to_json(payload), retain=True)
        current = manual_deadlines[index] if index < len(manual_deadlines) else ""
        await client.publish(
            topics["state"], payload=_deadline_str_to_mqtt_state(current), retain=True
        )
        by_slug[_room_slug(load_name)] = (index, load_name)
    logger.info("mqtt_discovery: published %d deadline-hour discovery configs", len(by_slug))
    return by_slug


def _program_object_id(load_name: str) -> str:
    return f"{_room_slug(load_name)}_programma"


def _program_topics(discovery_prefix: str, load_name: str) -> dict[str, str]:
    object_id = _program_object_id(load_name)
    base = f"{discovery_prefix}/select/{_NODE_ID}/{object_id}"
    return {"config": f"{base}/config", "state": f"{base}/state", "command": f"{base}/set"}


def build_program_discovery_payload(
    load_name: str, options: list[str], topics: dict[str, str]
) -> dict:
    """Discovery payload for one manual load's program-choice `select` entity.

    This is an EMHASS-owned entity, deliberately separate from WashData's own
    select.<device>_cyclusprogramma - that one also drives WashData's live
    cycle-detection override on the appliance itself, so planning ahead with
    it would double as (possibly premature) interference with the appliance's
    own detection. `options` is populated live from that same WashData select
    (see _washdata_program_options) with "auto_detect" dropped: picking ahead
    of time only makes sense as a concrete program, never "let it guess."

    Field names/shape confirmed against
    https://www.home-assistant.io/integrations/select.mqtt/ (same component
    this module already uses for the day-of-week comfort-profile selects).
    `object_id` is set explicitly (same reasoning as the other payloads in
    this module) so the resulting entity_id is guaranteed to be
    `select.<object_id>` - manual_load_program_select_sensor is an entity-ID
    pointer field in data/config.json that must name this exact entity.
    """
    object_id = _program_object_id(load_name)
    return {
        "name": f"Programma {load_name}",
        "object_id": object_id,
        "unique_id": f"emhass_{object_id}",
        "command_topic": topics["command"],
        "state_topic": topics["state"],
        "options": options,
        "device": _DEVICE_BLOCK,
    }


def program_select_entity_id(load_name: str) -> str:
    """The real select.* entity_id a program-select entity for this load will
    have in Home Assistant - mirrors deadline_entity_id/comfort_profile_entity_id."""
    return f"select.emhass_{_program_object_id(load_name)}"


def parse_program_command_topic(topic: str, discovery_prefix: str) -> str | None:
    """The load-slug this program command topic is for, or None if this
    module did not construct it (defensive, mirrors parse_deadline_command_topic)."""
    prefix = f"{discovery_prefix}/select/{_NODE_ID}/"
    suffix = "_programma/set"
    if not (topic.startswith(prefix) and topic.endswith(suffix)):
        return None
    return topic[len(prefix) : -len(suffix)]


def _washdata_select_entity_id(device: str) -> str:
    """WashData's own naming convention for a device's live cycle-program
    select (confirmed live: select.wasmachine_cyclusprogramma,
    select.vaatwasser_cyclusprogramma) - the same device slug
    command_line._resolve_load_profiles already uses for that device's
    sensor.<device>_profiel_<program>_aantal sensors."""
    return f"select.{device}_cyclusprogramma"


async def _washdata_program_options(rh, device: str) -> list[str] | None:
    """The real, currently-offered program choices for this device, read
    live from WashData's own select - everything except "auto_detect" (not a
    real plannable choice: it just means "let EMHASS/WashData guess"). None
    if the entity can't be read or has no usable options."""
    payload = await rh.get_entity_state_and_attributes(_washdata_select_entity_id(device))
    if not payload:
        return None
    options = (payload.get("attributes") or {}).get("options")
    if not isinstance(options, list):
        return None
    filtered = [str(o) for o in options if str(o).strip().lower() != "auto_detect"]
    return filtered or None


async def publish_program_discovery_configs(
    client, rh, optim_conf: dict, logger: logging.Logger, discovery_prefix: str
) -> dict[str, tuple[int, str, list[str]]]:
    """Publish a retained discovery config + initial state for every manual
    load that has a configured+enabled WashData device with real discovered
    program options. Returns {load_slug: (load_index, load_name, options)} so
    the caller knows which load/options an incoming command topic is for.

    A manual load with no load_washdata_device configured (or disabled, or
    whose WashData select can't be read / has no usable options) is skipped
    entirely - there is nothing real yet to let the user pick ahead of time
    for it (zero-config unaffected).
    """
    devices = optim_conf.get("load_washdata_device") or []
    enabled = optim_conf.get("load_washdata_enabled") or []
    by_slug: dict[str, tuple[int, str, list[str]]] = {}
    for index, load_name in _manual_loads(optim_conf):
        device = str(devices[index]).strip() if index < len(devices) else ""
        if not device or not (index < len(enabled) and enabled[index]):
            continue
        options = await _washdata_program_options(rh, device)
        if not options:
            logger.debug(
                "mqtt_discovery: no WashData program options readable yet for "
                "load %d (device '%s'), skipping program-select",
                index,
                device,
            )
            continue
        topics = _program_topics(discovery_prefix, load_name)
        payload = build_program_discovery_payload(load_name, options, topics)
        await client.publish(topics["config"], payload=_to_json(payload), retain=True)
        await client.publish(topics["state"], payload=options[0], retain=True)
        by_slug[_room_slug(load_name)] = (index, load_name, options)
    logger.info("mqtt_discovery: published %d program-select discovery configs", len(by_slug))
    return by_slug


async def mqtt_discovery_loop(
    input_data_dict: dict,
    emhass_conf: dict,
    logger: logging.Logger,
) -> None:
    """Persistent background task (mirrors command_line.continual_publish's
    own shape: an outer retry-forever loop around one connect-and-serve
    attempt, so a transient broker/network failure gets retried on the next
    pass rather than killing the task). Publishes discovery configs + the
    current state of every entity once per (re)connect, then listens for
    incoming selections for the rest of that connection's life.
    """
    retrieve_hass_conf = input_data_dict["retrieve_hass_conf"]
    rh = input_data_dict.get("rh")
    host = retrieve_hass_conf.get("mqtt_broker_host")
    port = int(retrieve_hass_conf.get("mqtt_broker_port", 1883) or 1883)
    username = retrieve_hass_conf.get("mqtt_username") or None
    password = retrieve_hass_conf.get("mqtt_password") or None
    discovery_prefix = retrieve_hass_conf.get("mqtt_discovery_prefix", "homeassistant") or "homeassistant"

    # A plain config check first - no point requiring aiomqtt to be
    # installed just to report a missing host.
    if not host:
        logger.error("mqtt_discovery: mqtt_broker_host is not configured; background task exiting")
        return

    try:
        import aiomqtt
    except ImportError as exc:
        raise ImportError(
            "mqtt_discovery_enabled requires the optional 'aiomqtt' package "
            "(install the 'mqtt' extra, e.g. `uv pip install emhass[mqtt]`)"
        ) from exc

    logger.info("mqtt_discovery: background task started")
    while True:
        try:
            async with aiomqtt.Client(
                hostname=host, port=port, username=username, password=password
            ) as client:
                topics_list = await publish_discovery_configs(client, emhass_conf, logger, discovery_prefix)
                await publish_current_states(client, emhass_conf, logger, topics_list)
                room_slug_to_name = {_room_slug(t["room"]): t["room"] for t in topics_list}

                optim_conf = input_data_dict.get("optim_conf", {})
                deadline_by_slug = await publish_deadline_discovery_configs(
                    client, optim_conf, logger, discovery_prefix
                )
                program_by_slug = await publish_program_discovery_configs(
                    client, rh, optim_conf, logger, discovery_prefix
                )

                for topics in topics_list:
                    await client.subscribe(topics["command"])
                for _load_index, load_name in deadline_by_slug.values():
                    await client.subscribe(_deadline_topics(discovery_prefix, load_name)["command"])
                for _load_index, load_name, _options in program_by_slug.values():
                    await client.subscribe(_program_topics(discovery_prefix, load_name)["command"])

                async for message in client.messages:
                    topic = str(message.topic)
                    payload_str = (
                        message.payload.decode()
                        if isinstance(message.payload, bytes | bytearray)
                        else str(message.payload)
                    )

                    parsed = parse_command_topic(topic, discovery_prefix)
                    if parsed is not None:
                        room_slug, day_en = parsed
                        applied = await _apply_selection(
                            emhass_conf, logger, room_slug_to_name, room_slug, day_en, payload_str
                        )
                        if applied is not None:
                            room_name, applied_day = applied
                            await publish_one_current_state(
                                client, emhass_conf, logger, discovery_prefix, room_name, applied_day
                            )
                        continue

                    load_slug = parse_deadline_command_topic(topic, discovery_prefix)
                    if load_slug is not None and load_slug in deadline_by_slug:
                        load_index, load_name = deadline_by_slug[load_slug]
                        deadline_str = _mqtt_state_to_deadline_str(payload_str)
                        if deadline_str is None:
                            logger.warning(
                                "mqtt_discovery: ignoring unparseable deadline payload %r", payload_str
                            )
                            continue
                        ok = await update_manual_load_deadline_hour(
                            emhass_conf, logger, load_index, deadline_str
                        )
                        if ok:
                            topics = _deadline_topics(discovery_prefix, load_name)
                            await client.publish(
                                topics["state"],
                                payload=_deadline_str_to_mqtt_state(deadline_str),
                                retain=True,
                            )
                        continue

                    prog_slug = parse_program_command_topic(topic, discovery_prefix)
                    if prog_slug is not None and prog_slug in program_by_slug:
                        _load_index, load_name, options = program_by_slug[prog_slug]
                        if payload_str not in options:
                            logger.warning(
                                "mqtt_discovery: ignoring unknown program %r for %s",
                                payload_str,
                                load_name,
                            )
                            continue
                        # Nothing to persist in config.json - this is an entity-ID
                        # pointer field (manual_load_program_select_sensor); EMHASS
                        # reads this entity's own live/retained state directly at
                        # dispatch time, so simply echoing the selection back as
                        # the retained state IS the complete "apply".
                        topics = _program_topics(discovery_prefix, load_name)
                        await client.publish(topics["state"], payload=payload_str, retain=True)
        except Exception as e:
            logger.error(f"mqtt_discovery loop failed; retrying shortly ({type(e).__name__}: {e})")
            import asyncio

            await asyncio.sleep(10)
