"""Small persistent blob storage under emhass_conf['data_path'].

Used for backend-owned state that needs to survive across optimization runs
but isn't part of the user-editable config.json (e.g. per-room comfort
schedules, legionella cycle completion timestamps, fitted model objects).
"""

import asyncio
import errno
import os
import pathlib
import pickle
import shutil
import time
import uuid

import aiofiles
import orjson

from emhass import state_files


def _unique_tmp_path(dest: pathlib.Path) -> pathlib.Path:
    """A temp-file sibling of dest that's unique per call (pid + uuid),
    same convention command_line.py::_atomic_json_write already uses -
    two concurrent saves to the SAME dest (e.g. a UI that fires a save on
    every mouse-move during a drag, faster than one save round-trips)
    must never share a tmp filename: whichever finishes first renaming
    ITS OWN tmp file away must not leave the other one's later
    os.replace() looking for a tmp file that's already gone."""
    return dest.with_name(f"{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _backup_previous(dest: pathlib.Path, logger) -> None:
    """Best-effort copy of dest to dest's own ".previous" sibling, before
    it gets overwritten - e.g. rc_model_params.json ->
    rc_model_params.previous.json. Only called when the caller
    opted into keep_previous AND dest already exists (nothing to back up
    on a room/house's very first deploy). A copy failure logs a warning
    and does not block the actual save - same "never raise, log and
    continue" discipline as the rest of this module."""
    if not dest.exists():
        return
    previous = dest.with_suffix(".previous" + dest.suffix)
    try:
        shutil.copy2(dest, previous)
    except OSError as e:
        logger.warning(f"Failed to back up previous version of {dest.name}: {e}")


async def save_json_blob(
    emhass_conf: dict,
    filename: str,
    data: dict,
    logger,
    keep_previous: bool = False,
) -> bool:
    """Atomically write a JSON-serializable dict to data_path/filename.

    :param emhass_conf: Dictionary containing the needed emhass paths
    :param filename: File name (not a path) to write under emhass_conf["data_path"]
    :param data: JSON-serializable dictionary to persist
    :param logger: Logger instance
    :param keep_previous: When True, copy the file's current content to a
        "<name>.previous.<ext>" sibling before overwriting it (best-effort,
        never blocks the save) - for deploy-time blobs where the previous
        version should stay recoverable, not every intermediate save.
    :return: True on success, False on failure
    """
    dest = pathlib.Path(emhass_conf["data_path"]) / filename
    if keep_previous:
        _backup_previous(dest, logger)
    tmp = _unique_tmp_path(dest)
    try:
        async with aiofiles.open(tmp, "wb") as f:
            await f.write(orjson.dumps(data))
        os.replace(tmp, dest)
        return True
    except Exception as e:
        logger.warning(f"Failed to save {filename} to {emhass_conf['data_path']}: {e}")
        return False


async def load_json_blob(
    emhass_conf: dict,
    filename: str,
    logger,
    default: dict | None = None,
) -> dict:
    """Load a JSON blob from data_path/filename, never raising.

    :param emhass_conf: Dictionary containing the needed emhass paths
    :param filename: File name (not a path) to read under emhass_conf["data_path"]
    :param logger: Logger instance
    :param default: Value returned when the file is missing or unreadable
    :return: The parsed dictionary, or `default` (or {} if None) on any failure
    """
    if default is None:
        default = {}
    src = pathlib.Path(emhass_conf["data_path"]) / filename
    if not src.exists():
        return default
    try:
        async with aiofiles.open(src, "rb") as f:
            content = await f.read()
        return orjson.loads(content)
    except Exception as e:
        logger.warning(f"Failed to load {filename} from {emhass_conf['data_path']}: {e}")
        return default


def validate_room_schedule_day_payload(payload: object) -> str | None:
    """Validate a /room-schedule/day/<day> payload shape (room +
    min_temperatures + optional max_temperatures). Returns an error message,
    or None if valid - shared by web_server's HTTP route and
    mqtt_discovery's command-topic listener so there is exactly one
    implementation of this check. Lives here (not web_server.py) so
    mqtt_discovery.py can import it without a web_server<->mqtt_discovery
    circular import."""
    if not isinstance(payload, dict):
        return "payload must be a JSON object"
    room = payload.get("room")
    min_temps = payload.get("min_temperatures")
    max_temps = payload.get("max_temperatures")
    if not isinstance(room, str) or not room:
        return "room must be a non-empty string"
    if not isinstance(min_temps, list) or not min_temps:
        return "min_temperatures must be a non-empty array"
    if max_temps is not None and (not isinstance(max_temps, list) or len(max_temps) != len(min_temps)):
        return "max_temperatures must be an array the same length as min_temperatures"
    for i, v in enumerate(min_temps):
        if not isinstance(v, int | float):
            return f"min_temperatures[{i}] must be numeric"
    return None


async def save_room_schedule_day_logic(
    emhass_conf: dict, logger, day: str, room: str, min_temps: list, max_temps: list | None
) -> bool:
    """Merge one room's schedule for one day into the persisted weekly blob
    and save it - the plain, request-independent core of
    POST /room-schedule/day/<day>, factored out so mqtt_discovery's
    command-topic listener can call the exact same logic a Home Assistant
    dropdown-driven HTTP call would use, rather than a second
    reimplementation. Caller is responsible for validating day/payload
    shape first (see web_server._VALID_SCHEDULE_DAYS / validate_room_schedule_day_payload).
    Returns True on success, False on save failure.
    """
    slots = [
        {
            "slot": i,
            "temp_min": float(v),
            "temp_max": float(max_temps[i]) if max_temps is not None else 24.0,
        }
        for i, v in enumerate(min_temps)
    ]
    blob = await load_json_blob(
        emhass_conf,
        "room_thermal_schedule.json",
        logger,
        default={"weekSchedule": {}, "presets": {}},
    )
    week_schedule = blob.get("weekSchedule", {})
    day_schedule = dict(week_schedule.get(day, {}))
    day_schedule[room] = slots
    week_schedule = {**week_schedule, day: day_schedule}
    return await save_json_blob(
        emhass_conf,
        "room_thermal_schedule.json",
        {"weekSchedule": week_schedule, "presets": blob.get("presets", {})},
        logger,
    )


async def write_config_json(path: pathlib.Path, content: str) -> None:
    """Replace config.json whole, or write it in place where it cannot be replaced: a
    config.json bind-mounted on its own (docker run -v ./config.json:...) is a mount
    point, and renaming over it fails with EBUSY. The content is built before this runs,
    so only the write itself is left to fail there. In place, a link at config.json is
    refused and never followed (state_files.write_in_place_outside_private).

    Moved here from web_server.py (which still imports and uses it under its own
    private `_write_config_json` name) so mqtt_discovery.py's deadline-hour write-back
    can reuse the exact same atomic-write primitive without a web_server<->mqtt_discovery
    circular import - same reasoning as save_room_schedule_day_logic's own move here.

    SharedFolderWrite (state_files.SharedFolderWrite) when config.json is a link into
    the private folder, a folder, its folder is not there, or, in place, a link, not a
    regular file, a hard link, read-only, replaced on the host or no longer there.

    `emhass.utils.replace_file` is imported locally (not at module level): utils.py
    itself imports persistence.load_json_blob, so a top-level import here would be
    circular.
    """
    from emhass.utils import replace_file

    try:
        await replace_file(path, content)
    except state_files.SharedFolderWrite:
        raise
    except OSError as e:
        if os.path.isdir(path):  # EISDIR (Windows: EACCES); nothing was written
            raise state_files.SharedFolderWrite("config.json was not written: a folder") from e
        if isinstance(e, FileNotFoundError) and not os.path.isdir(
            os.path.dirname(os.path.abspath(path))
        ):
            raise state_files.SharedFolderWrite(
                "config.json was not written: its folder is not there"
            ) from e
        if e.errno not in (errno.EBUSY, errno.EXDEV):
            raise
        try:
            await asyncio.to_thread(
                state_files.write_in_place_outside_private, path, content.encode("utf-8")
            )
        except FileNotFoundError as exc:
            there = os.path.isdir(os.path.dirname(os.path.abspath(path)))
            reason = "not there" if there else "its folder is not there"
            raise state_files.SharedFolderWrite(f"config.json was not written: {reason}") from exc


async def update_manual_load_deadline_hour(
    emhass_conf: dict, logger, load_index: int, deadline_hour: str
) -> bool:
    """Write a single manual load's deadline-hour string directly into the real
    config.json, under the real cross-worker config-save lock, WITHOUT replaying
    /set-config's full UI-form validation (heat_topology compilation, inverter/battery
    shape checks, etc. - all irrelevant to this one already-shape-checked plain
    list-of-strings field). This is a deliberately narrower write path than
    /set-config, reusing its same lock (server_pins.config_save_lock) and its same
    atomic-write primitive (write_config_json above) so file-write SAFETY is shared,
    not duplicated, while skipping validation machinery built for an arbitrary
    UI-submitted whole-config body rather than a single programmatic field update.

    `manual_load_deadline_hour` is itself a plain optim_conf list value (NOT an
    entity-id pointer like manual_load_ready_sensor/manual_load_program_select_sensor -
    see utils.py's _apply_manual_load_runtime_overrides, which reads it straight off
    optim_conf), so there is no live HA entity to just read at dispatch time - the
    value must be persisted into config.json itself for a later run to see it.

    :param load_index: index into optim_conf["manual_load_deadline_hour"] (same
        per-deferrable-load indexing as is_manual_load).
    :param deadline_hour: the new value, e.g. "18:00", or "" to clear a deadline.
    :return: True on success, False on a lock timeout or write failure (logged either
        way, never raised).
    """
    from emhass import server_pins
    from emhass.utils import try_lock_file

    config_path = pathlib.Path(emhass_conf["config_path"])

    # server_pins.config_save_lock is a plain sync @contextmanager (time.sleep retry
    # loop) - calling it directly here would block the whole event loop while busy.
    # Acquire/release it the same way web_server.py's own _wait_for_lock does (off
    # the event loop via asyncio.to_thread), rather than its sync-generator form.
    def _acquire():
        try:
            slot = open(server_pins.config_save_slot(emhass_conf), "a+")  # noqa: SIM115
        except (OSError, KeyError, TypeError):
            return None
        deadline = time.monotonic() + 10.0
        while not try_lock_file(slot):
            if time.monotonic() >= deadline:
                slot.close()
                return None
            time.sleep(0.05)
        return slot

    slot = await asyncio.to_thread(_acquire)
    if slot is None:
        logger.warning("update_manual_load_deadline_hour: config save lock busy, not written")
        return False
    try:
        try:
            raw = await asyncio.to_thread(state_files.read_regular_file, config_path, nofollow=False)
            config = orjson.loads(raw)
        except Exception as e:
            logger.warning(f"update_manual_load_deadline_hour: failed to read config.json: {e}")
            return False
        if not isinstance(config, dict):
            logger.warning("update_manual_load_deadline_hour: config.json is not a JSON object")
            return False
        deadlines = list(config.get("manual_load_deadline_hour") or [])
        if load_index < 0 or load_index >= len(deadlines):
            logger.warning(
                f"update_manual_load_deadline_hour: load_index {load_index} out of range "
                f"(manual_load_deadline_hour has {len(deadlines)} entries)"
            )
            return False
        deadlines[load_index] = deadline_hour
        config["manual_load_deadline_hour"] = deadlines
        try:
            await write_config_json(config_path, orjson.dumps(config).decode("utf-8"))
        except Exception as e:
            logger.warning(f"update_manual_load_deadline_hour: failed to write config.json: {e}")
            return False
        return True
    finally:
        await asyncio.to_thread(_release, slot)


def _release(slot) -> None:
    from emhass.utils import unlock_file

    try:
        unlock_file(slot)
    finally:
        slot.close()


async def save_pickle_blob(
    emhass_conf: dict,
    filename: str,
    obj: object,
    logger,
    keep_previous: bool = False,
) -> bool:
    """Atomically pickle an arbitrary object to data_path/filename.

    Same atomic tmp+rename shape as save_json_blob, for objects that aren't
    JSON-serializable (e.g. fitted sklearn Pipeline objects).

    :param emhass_conf: Dictionary containing the needed emhass paths
    :param filename: File name (not a path) to write under emhass_conf["data_path"]
    :param obj: Picklable object to persist
    :param logger: Logger instance
    :param keep_previous: See save_json_blob's own keep_previous docstring -
        identical behavior here.
    :return: True on success, False on failure
    """
    dest = pathlib.Path(emhass_conf["data_path"]) / filename
    if keep_previous:
        _backup_previous(dest, logger)
    tmp = _unique_tmp_path(dest)
    try:
        async with aiofiles.open(tmp, "wb") as f:
            await f.write(pickle.dumps(obj))
        os.replace(tmp, dest)
        return True
    except Exception as e:
        logger.warning(f"Failed to save {filename} to {emhass_conf['data_path']}: {e}")
        return False


async def load_pickle_blob(
    emhass_conf: dict,
    filename: str,
    logger,
    default: object | None = None,
) -> object | None:
    """Load a pickled object from data_path/filename, never raising.

    :param emhass_conf: Dictionary containing the needed emhass paths
    :param filename: File name (not a path) to read under emhass_conf["data_path"]
    :param logger: Logger instance
    :param default: Value returned when the file is missing or unreadable
    :return: The unpickled object, or `default` on any failure
    """
    src = pathlib.Path(emhass_conf["data_path"]) / filename
    if not src.exists():
        return default
    try:
        async with aiofiles.open(src, "rb") as f:
            content = await f.read()
        return pickle.loads(content)
    except Exception as e:
        logger.warning(f"Failed to load {filename} from {emhass_conf['data_path']}: {e}")
        return default
