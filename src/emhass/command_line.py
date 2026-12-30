#!/usr/bin/env python3

import argparse
import asyncio
import contextlib
import copy
import io
import json
import logging
import os
import pathlib
import pickle
import re
import threading
import time as _time
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import ceil

import numpy as np
import orjson
import pandas as pd

from emhass import battery_identification, last_run, plan_store, state_files, utils
from emhass.atomic_file import atomic_write
from emhass.battery_identification import SCHEMA_VERSION as _BATTERY_ID_SCHEMA_VERSION_V1
from emhass.battery_identification import BatteryIdentification, apply_staleness_fill
from emhass.connection_manager import error_frames, error_type
from emhass.forecast import Forecast
from emhass.forecast_calibration import (
    CALIBRATION_DEFAULT_DAYS,
    CALIBRATION_TEST_DAYS,
    CALIBRATION_VAL_DAYS,
    compute_forecast_calibration,
    trim_to_first_observation,
)
from emhass.machine_learning_forecaster import MLForecaster
from emhass.machine_learning_regressor import MLRegressor
from emhass.optimization import Optimization
from emhass.persistence import load_json_blob, save_json_blob, save_pickle_blob
from emhass.pv_bias_calibration import compute_pv_bias_calibration
from emhass.retrieve_hass import RetrieveHass
from emhass.retrieve_hass import publishing as retrieve_hass_publishing
from emhass.retrieve_hass import read_metadata_text as retrieve_hass_read_metadata_text
from emhass.retrieve_hass import run_metadata_io as retrieve_hass_run_metadata_io
from emhass.utils import log_runtime_banner, stage_timer

default_csv_filename = "opt_res_latest.csv"
# publish-data with no results file (the text of earlier versions)
NO_RESULTS_TEXT = "File not found error, run an optimization task first."
# publish-data on the example results file the repository ships
# (state_files.SHIPPED_RESULTS_SHA256), in the default layout (in a shared layout it is
# refused with NO_RESULTS_TEXT)
SHIPPED_RESULTS_TEXT = (
    "The results file is the example EMHASS ships, not the results of an optimization: "
    "the values published are the example's. Run an optimization first"
)
default_pkl_suffix = "_mlf.pkl"
default_metadata_json = "metadata.json"
test_df_literal = "test_df_final.pkl"
EMHASS_SCHEMA_VERSION = "1.2"


def is_dry_run(input_data_dict: dict) -> bool:
    """Whether this run is a dry run, which writes nothing.

    Only the dry-run URL sets the flag (set_input_data_dict's dry_run); no
    runtime parameter does. Only an actual True counts, so a stray value can
    never turn a live run into one that writes nothing.

    :param input_data_dict: The action's input data, with ``params`` as a dict
        or a JSON string.
    :return: True for a dry run.
    """
    params = input_data_dict.get("params") or {}
    if not isinstance(params, dict):
        params = orjson.loads(params)
    return (params.get("passed_data") or {}).get("dry_run", False) is True


def _record_optim_snapshot(
    input_data_dict: dict,
    action: str,
    opt_res,
    t0_monotonic: float,
    logger: logging.Logger,
    origin: str | None = None,
) -> str | None:
    """Persist a last_run snapshot after an optim wrapper completes.

    ``origin``: what made the plan, when not this EMHASS's own run (see
    plan_store.record). Returns the saved plan's stamp (plan_store.stamp),
    or None when the structured plan was not saved.

    A dry run stores nothing: the snapshot it would have stored goes in
    ``input_data_dict["run_record"]``, for the dry-run response.

    Best-effort: any failure is logged with a traceback but does not
    propagate so the wrapper's return path stays intact.
    """
    try:
        optim_status = (
            opt_res["optim_status"].iloc[0]
            if isinstance(opt_res, pd.DataFrame) and "optim_status" in opt_res
            else "Unknown"
        )
        run = {
            "action": action,
            "stage_times": input_data_dict["stage_times"],
            "optim_status": optim_status,
            "infeasible": (optim_status == "Infeasible"),
            "duration_total_seconds": _time.monotonic() - t0_monotonic,
            "schema_version": EMHASS_SCHEMA_VERSION,
        }
        if is_dry_run(input_data_dict):
            input_data_dict["run_record"] = last_run.snapshot(**run)
            return None
        ts = last_run.record(input_data_dict["emhass_conf"]["data_path"], **run)
        # Publish the structured plan ONLY for a successful run (OK_OPTIM_STATUSES), reusing
        # the SAME timestamp last_run stamped so /api/v1/plan's generated_at matches
        # /api/v1/last-run for that run. Only the timestamp is shared, not the
        # verdict: a failed/infeasible run is still recorded by last_run (status
        # error/infeasible) but must not surface on /api/v1/plan as status "ok" —
        # the plan endpoint keeps serving the last VALID plan (or no-run). Gating on
        # last_run.OK_OPTIM_STATUSES reuses last_run's own "ok" criterion, so the
        # two endpoints stay consistent (plan published iff last-run is "ok").
        if optim_status in last_run.OK_OPTIM_STATUSES:
            return plan_store.record(
                input_data_dict["emhass_conf"]["data_path"],
                plan=plan_store.serialize(opt_res),
                generated_at=ts,
                schema_version=EMHASS_SCHEMA_VERSION,
                origin=origin,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("last_run: failed to record %s snapshot", action, exc_info=exc)
    return None


async def _record_ui_snapshot(
    opt_res: pd.DataFrame, input_data_dict: dict, action_name: str, logger: logging.Logger
) -> None:
    """Build and save this run's dashboard/results-page data (web_server's
    get_injection_dict/_save_injection_dict), the same way web_server's own
    action-dispatch route already did - but called here, BEFORE the slower,
    network-dependent entity-save publish step below, for the same reason as
    _record_optim_snapshot above: a caller whose own HTTP timeout is tighter
    than solve-time + publish-time can drop the connection partway through
    that step, and an ASGI server cancels the in-flight request coroutine on
    client disconnect - silently skipping this wrapper's own return, and so
    web_server's dispatch route, and so its dashboard-saving call, with no
    exception raised. Calling it here first means the dashboard always
    reflects this run, whatever happens to the publish afterward.

    Best-effort: any failure is logged but never raised, so a dashboard
    rendering bug can never break the optimization's own return path.
    """
    try:
        _attach_ui_metadata(opt_res, input_data_dict, action_name=action_name)
        injection_dict = utils.get_injection_dict(opt_res)
        await state_files.write_injection(input_data_dict["emhass_conf"], injection_dict)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to save dashboard data for %s", action_name, exc_info=exc)


def _attach_ui_metadata(
    opt_res: pd.DataFrame, input_data_dict: dict, action_name: str = ""
) -> None:
    """Attach optional runtime metadata onto ``opt_res.attrs`` for ``get_injection_dict``."""
    optim_conf = input_data_dict.get("optim_conf") or {}
    retrieve_hass_conf = input_data_dict.get("retrieve_hass_conf") or {}
    fcst = input_data_dict.get("fcst")
    data_path = (input_data_dict.get("emhass_conf") or {}).get("data_path")
    persisted_snap = last_run.read(data_path) if data_path is not None else None
    cur_stages = input_data_dict.get("stage_times")
    if isinstance(cur_stages, dict) and cur_stages:
        cur_stages_dict = dict(cur_stages)
        if (
            isinstance(persisted_snap, dict)
            and persisted_snap.get("action") == action_name
            and persisted_snap.get("stage_times") == cur_stages_dict
        ):
            last_run_snap = persisted_snap
        else:
            top_level_stages = [
                float(v)
                for k, v in cur_stages_dict.items()
                if "." not in str(k) and isinstance(v, int | float)
            ]
            last_run_snap = {
                "status": "ok",
                "action": action_name,
                "stage_times": cur_stages_dict,
                "duration_total_seconds": sum(top_level_stages),
                "emhass_version": last_run.emhass_version(),
                "schema_version": EMHASS_SCHEMA_VERSION,
            }
    else:
        last_run_snap = persisted_snap

    load_history_meta = None
    df_hist = input_data_dict.get("df_input_data")
    if isinstance(df_hist, pd.DataFrame) and not df_hist.empty:
        var_load = retrieve_hass_conf.get(
            "sensor_power_load_no_var_loads", "sensor.power_load_no_var_loads"
        )
        for col in (f"{var_load}_positive", var_load):
            if col in df_hist.columns:
                hist_s = pd.to_numeric(df_hist[col], errors="coerce").dropna()
                if not hist_s.empty:
                    load_history_meta = {
                        "timestamps": [str(ts) for ts in hist_s.index],
                        "values": [float(v) for v in hist_s.to_numpy()],
                    }
                break

    raw_q = getattr(fcst, "last_pv_quantiles", None) if fcst is not None else None
    pv_quantiles_meta = None
    if isinstance(raw_q, dict):
        pv_quantiles_meta = {
            "bias": raw_q.get("bias"),
            "source": raw_q.get("source"),
        }
        for q_key in ("p50", "p10", "p90"):
            q_val = raw_q.get(q_key)
            if isinstance(q_val, pd.Series) and "timestamps" not in pv_quantiles_meta:
                pv_quantiles_meta["timestamps"] = [str(ts) for ts in q_val.index]
            if isinstance(q_val, list | tuple | pd.Series) or (
                hasattr(q_val, "tolist") and not isinstance(q_val, str | bytes)
            ):
                arr = pd.to_numeric(pd.Series(q_val), errors="coerce")
                pv_quantiles_meta[q_key] = [
                    float(v) if pd.notna(v) else None for v in arr.to_numpy()
                ]
            else:
                pv_quantiles_meta[q_key] = None

    raw_step = retrieve_hass_conf.get("optimization_time_step")
    step_hours = None
    if hasattr(raw_step, "total_seconds"):
        step_hours = float(raw_step.total_seconds() / 3600.0)
    elif isinstance(raw_step, int | float) and raw_step > 0:
        step_hours = float(raw_step) / 60.0

    # Friendly per-load names for the "P_deferrableN" chart/heatmap traces -
    # a thermal room's own name (def_load_config[k].thermal_battery.name) or
    # an EV charger's own name (def_load_config[k].name - utils.py's EV
    # auto-append puts "name" as a sibling of "ev_battery", not nested
    # inside it like the room case, confirmed live: an EV charger named via
    # ev_charger_names still showed as the raw "P_deferrable3" trace before
    # this check existed) wins over load_names[k], matching how each is
    # otherwise surfaced to the user; None where none is set, so
    # get_injection_dict leaves that trace's raw column name alone.
    def_load_config = optim_conf.get("def_load_config") or []
    load_names_cfg = optim_conf.get("load_names") or []
    load_display_names = []
    for k in range(optim_conf.get("number_of_deferrable_loads", 0) or 0):
        name = None
        if k < len(def_load_config) and isinstance(def_load_config[k], dict):
            thermal_battery = def_load_config[k].get("thermal_battery")
            if isinstance(thermal_battery, dict) and thermal_battery.get("name"):
                name = str(thermal_battery["name"])
            elif def_load_config[k].get("ev_battery") and def_load_config[k].get("name"):
                name = str(def_load_config[k]["name"])
        if name is None and k < len(load_names_cfg) and load_names_cfg[k]:
            name = str(load_names_cfg[k])
        load_display_names.append(name)

    opt_res.attrs["emhass_ui_meta"] = {
        "emhass_version": last_run.emhass_version(),
        "last_run": last_run_snap,
        "optimization_time_step_hours": step_hours,
        "optim_conf": {
            key: optim_conf.get(key)
            for key in (
                "set_use_pv",
                "set_use_battery",
                "set_nodischarge_to_grid",
                "is_electric_load",
                "number_of_deferrable_loads",
                "load_forecast_method",
                "weather_forecast_method",
                "weather_forecast_pv_quantile_bias",
                "optimization_backend",
                "costfun",
            )
            if key in optim_conf
        },
        "pv_quantiles": pv_quantiles_meta,
        "load_history_series": load_history_meta,
        "load_display_names": load_display_names,
    }


def _check_first_step_not_expired(effective_time: str | None) -> None:
    """Refuse a shortened plan whose effective instant has passed (no-op when not shortened)."""
    # Same parser as validate_first_step_effective_time, so no accepted value fails here.
    if effective_time is not None and pd.Timestamp(utils._get_now()) > pd.Timestamp(
        datetime.fromisoformat(effective_time)
    ):
        raise utils.RuntimeParamError(
            "Shortened first timestep effective time passed before optimization completed"
        )


def _write_results(
    input_data_dict: dict,
    opt_res: pd.DataFrame,
    filename: str,
    first_time_step_effective_time: str | None = None,
) -> None:
    """Write the results CSV that publish-data reads, except on a dry run.

    A shortened plan is re-checked before each atomic replace attempt, so one that expired
    while being staged leaves the previous plan in place.
    """
    if not is_dry_run(input_data_dict):
        target = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)

        atomic_write(
            target,
            lambda stream: opt_res.to_csv(stream, index_label="timestamp"),
            lambda: _check_first_step_not_expired(first_time_step_effective_time),
        )


def _saves_entities(input_data_dict: dict, params: dict) -> bool:
    """Whether the run saves its results as entity files for continual publish.

    A dry run never does: the continual-publish loop would post them to Home
    Assistant on its next tick.
    """
    if is_dry_run(input_data_dict):
        return False
    return bool(
        input_data_dict["retrieve_hass_conf"].get("continual_publish", False)
        or params["passed_data"].get("entity_save", False)
    )


@dataclass
class SetupContext:
    """
    A dataclass that serves as a context container for optimization preparation helpers.
    This context object encapsulates all necessary configuration and utility objects
    required for setting up and preparing optimization tasks.

    Attributes:
        retrieve_hass_conf (dict): Configuration dictionary for Home Assistant data retrieval.
        optim_conf (dict): Configuration dictionary for optimization parameters.
        plant_conf (dict): Configuration dictionary for plant/system parameters.
        emhass_conf (dict): Configuration dictionary for EMHASS settings.
        params (dict): Additional parameters dictionary.
        logger (logging.Logger): Logger instance for logging messages.
        get_data_from_file (bool): Flag indicating whether to retrieve data from file instead of live source.
        rh (RetrieveHass): RetrieveHass instance for retrieving Home Assistant data.
        fcst (Forecast | None): Optional Forecast object for weather or energy forecasting. Defaults to None.
    """

    retrieve_hass_conf: dict
    optim_conf: dict
    plant_conf: dict
    emhass_conf: dict
    params: dict
    logger: logging.Logger
    get_data_from_file: bool
    rh: RetrieveHass
    fcst: Forecast | None = None


@dataclass
class PublishContext:
    """
    Context object for data publishing helpers.

    Attributes:
        input_data_dict (dict): Dictionary containing input data with keys 'rh' (RetrieveHass),
            'opt' (Optimization - may be None for publish-data), and 'fcst' (Forecast) objects.
        params (dict): Parameters dictionary for publishing configuration.
        idx (int): Index identifier for the current publishing operation.
        common_kwargs (dict): Common keyword arguments shared across publishing helpers.
        logger (logging.Logger): Logger instance for recording publishing operations.
    """

    input_data_dict: dict
    params: dict
    idx: int
    common_kwargs: dict
    logger: logging.Logger

    @property
    def rh(self) -> RetrieveHass:
        return self.input_data_dict["rh"]

    @property
    def opt(self) -> Optimization:
        return self.input_data_dict["opt"]

    @property
    def optim_conf(self) -> dict:
        """Access optim_conf directly from input_data_dict (works even when opt is None)."""
        return self.input_data_dict["optim_conf"]

    @property
    def plant_conf(self) -> dict:
        """Access plant_conf directly from input_data_dict (works even when opt is None)."""
        return self.input_data_dict["plant_conf"]

    @property
    def emhass_conf(self) -> dict:
        """Access emhass_conf directly from input_data_dict (paths/settings)."""
        return self.input_data_dict["emhass_conf"]

    @property
    def fcst(self) -> Forecast:
        return self.input_data_dict["fcst"]


_TOKENS_SALT = os.urandom(16)  # per process: a digest says nothing of a token


def _tokens_digest(tokens) -> str:
    """A salted digest of a remote-token map (empty for none)."""
    if not isinstance(tokens, dict) or not tokens:
        return ""
    import hashlib

    data = json.dumps(sorted((str(k), str(v)) for k, v in tokens.items())).encode()
    return hashlib.sha256(_TOKENS_SALT + data).hexdigest()[:16]


@dataclass(frozen=True)
class OptimizationCacheKey:
    """
    Frozen dataclass representing configuration fields that affect optimization structure.

    Changes to any of these fields require rebuilding the optimization problem.
    Using a frozen dataclass makes the cache key explicit, hashable, and easy to extend.
    """

    number_of_deferrable_loads: int
    set_use_battery: bool
    set_use_pv: bool
    treat_deferrable_load_as_semi_cont: tuple
    set_deferrable_load_single_constant: tuple
    set_deferrable_startup_penalty: tuple
    deferrable_load_max_cost: tuple
    set_deferrable_max_startups: tuple
    set_deferrable_load_as_timeseries: tuple
    nominal_power_of_deferrable_loads: tuple
    def_load_config_structure: tuple  # (index, type) tuples for each load
    deferrable_load_groups: tuple
    shared_thermal_tanks: tuple  # shared-tank multi-source topology structure
    is_electric_load: tuple  # per-load electric-bus membership flag
    sequence_load_running_state: tuple  # (index, current state, completed steps) per sequence load
    inverter_is_hybrid: bool
    compute_curtailment: bool | tuple
    optimization_time_step_s: float | None
    delta_forecast_daily_s: float | None
    num_timesteps: int | None
    costfun: str
    plant_conf_hash: str
    optim_conf_structural_hash: str  # Hash of optim_conf keys that affect problem structure
    # The remote solvers' tokens a coordinator presents, as a salted digest (a
    # field's value is logged when the cache misses): each token map has its
    # own optimizer, so no request solves with another's tokens
    remote_tokens_digest: str = ""


class OptimizationCache:
    """
    In-memory cache for Optimization objects to enable warm-starting.

    Warm-starting reuses the previous solution as a starting point for the solver,
    which can significantly speed up repeated MPC optimizations where consecutive
    problems are similar.

    The cache is invalidated when configuration changes that affect the optimization
    structure (number of variables, constraints, etc.).

    Thread-safe: Uses a lock to prevent race conditions when multiple optimizations
    run concurrently in async code.
    """

    _instance: "Optimization | None" = None
    _cache_key: OptimizationCacheKey | None = None
    _last_used: datetime | None = None
    _lock: threading.Lock = threading.Lock()

    @classmethod
    def _compute_cache_key(
        cls,
        optim_conf: dict,
        plant_conf: dict,
        costfun: str,
        retrieve_hass_conf: dict,
        num_timesteps: int | None = None,
    ) -> OptimizationCacheKey:
        """
        Compute a cache key from configuration that affects optimization structure.

        Returns a frozen dataclass that can be directly compared for equality.
        Changes to any field require rebuilding the optimization problem.
        """
        # Canonicalise the structural multi-component capacity-charge params
        # (#540 Part B) on a copy before hashing, so capacity_cost_per_kw == 3.0
        # and == [3.0] (a config-UI singleton list) yield the SAME cache key and
        # the SAME K=1 model. treat_runtimeparams normally does this upstream;
        # this keeps direct callers / tests consistent.
        optim_conf = utils.canonicalize_capacity_charge_config(dict(optim_conf))

        def to_seconds(val):
            """Convert Timedelta/timedelta to seconds."""
            if val is None:
                return None
            return val.total_seconds() if hasattr(val, "total_seconds") else float(val)

        def groups_key(groups) -> tuple:
            """deferrable_load_groups as the problem bakes them in (#1366).

            Each group is keyed on its names, mutual exclusion flag, weights and
            max_power. A scalar or a one-entry list is keyed by value, as before. A
            list of 2 or more entries is keyed by its length only, since its values
            go into a Parameter refreshed on every run. Unknown group keys are left
            out. Never raises: a shape the validation would refuse is keyed by repr.
            """
            try:
                key = []
                for group in groups or []:
                    max_power = group.get("max_power")
                    if isinstance(max_power, list):
                        max_power = (
                            ("per_step", len(max_power))
                            if len(max_power) >= 2
                            else tuple(max_power)
                        )
                    weights = group.get("weights")
                    if isinstance(weights, dict):
                        weights = tuple(
                            sorted(
                                (name, tuple(sorted(w.items())) if isinstance(w, dict) else w)
                                for name, w in weights.items()
                            )
                        )
                    key.append(
                        (
                            tuple(group.get("names", [])),
                            max_power,
                            group.get("mutual_exclusion", False),
                            weights,
                        )
                    )
                return tuple(key)
            except (AttributeError, TypeError):
                return (repr(groups),)

        def to_tuple(val) -> tuple:
            """Convert lists/arrays to tuples for hashability."""
            if val is None:
                items = []
            else:
                if hasattr(val, "tolist"):
                    val = val.tolist()
                items = val if isinstance(val, list | tuple) else [val]
            # Handle nested lists (e.g., nominal_power with sequences)
            return tuple(tuple(v) if isinstance(v, list | tuple) else v for v in items)

        def config_hash(cfg: dict, exclude_keys: set | None = None) -> str:
            """Create a stable hash of config dict for cache key comparison.

            Args:
                cfg: The config dict to hash
                exclude_keys: Keys to exclude from hash (runtime params)
            """
            import hashlib

            if exclude_keys is None:
                exclude_keys = set()
            # Sort keys for deterministic ordering, exclude runtime parameters
            sorted_items = sorted(
                ((k, v) for k, v in cfg.items() if k not in exclude_keys),
                key=lambda x: str(x[0]),
            )
            config_str = str(sorted_items)
            return hashlib.md5(config_str.encode()).hexdigest()[:8]

        # Runtime parameters that should NOT affect cache key
        # These change between MPC iterations but don't affect problem structure
        thermal_runtime_keys = {
            "start_temperature",
            "desired_temperatures",
            "indoor_target_temperature",  # thermal_battery runtime param
            "q_input_initial",  # thermal inertia warm-start override
            "draw_off_demand",  # hot water tank daily profile (updates heating_demand param)
            "custom_heating_demand_profile",  # boiler DHW draw forecast (updates thermal_balance param)
            # NOT listed here on purpose: prior_heat. Although it is per-run state
            # (like start_temperature), it is baked into the dead-zone constraint as
            # a raw array at build time rather than parameterized, so it is
            # STRUCTURAL - excluding it would let a cached problem silently reuse a
            # stale initial condition. Move it here only together with making it a
            # cp.Parameter refreshed before each solve.
        }
        # Plant parameters that are updated dynamically (no rebuild needed)
        plant_runtime_keys = {
            "soc_init",
            "battery_target_state_of_charge",
            "battery_charge_power_max",
            "battery_discharge_power_max",
        }
        # Optim conf parameters that don't affect problem structure
        # (parameterized via CVXPY Parameters, solver options, or forecast method selection)
        optim_conf_runtime_keys = {
            # Parameterized via CVXPY Parameters
            "operating_hours_of_each_deferrable_load",
            "operating_timesteps_of_each_deferrable_load",
            "start_timesteps_of_each_deferrable_load",
            "end_timesteps_of_each_deferrable_load",
            "def_current_state",
            # Per-call elapsed on-time for min-on remainder (issue #952); value
            # is read via cp.Parameter so no rebuild on cache hit.
            "def_current_on_timesteps",
            # Per-call elapsed off-time for min-off remainder (#952 follow-on); value
            # is read via cp.Parameter so no rebuild on cache hit.
            "def_current_off_timesteps",
            # Per-call current power in watts (issue #605); pin value is a cp.Parameter.
            "def_current_power",
            # Per-call previous executed setpoint and its validity are soft-cost
            # references (issue #1195), refreshed on cache hits as Parameters.
            "def_previous_power",
            "def_previous_power_valid",
            # Per-call completed operating timesteps today (issue #983); decrements
            # required_timesteps + target_energy via cp.Parameter (no rebuild on cache hit).
            "def_current_operating_timesteps",
            "minimum_power_of_deferrable_loads",
            "cost_forecast_per_deferrable_load",
            # EV scheduled-discharge virtual-battery overrides (minlp_scip
            # only): soc_init and the trip-derived discharge/unavailable
            # arrays change every MPC cycle by design, like the deferrable-load
            # timing keys above - excluded so they don't bust the cache on
            # every push even though, unlike those, minlp_scip always rebuilds
            # its own pyscipopt model from scratch regardless of a cache hit.
            "ev_battery_soc_init",
            "ev_battery_capacity_kwh",
            "ev_battery_scheduled_discharge_steps",
            "ev_battery_scheduled_discharge_kwh",
            "ev_battery_unavailable_windows",
            "ev_battery_soc_floor_steps",
            "ev_battery_soc_floor_fractions",
            # shared_thermal_tanks has its own structural hash field above
            "shared_thermal_tanks",
            # deferrable_load_groups has its own explicit field below, which keys a
            # per-step max_power list on its length only: the values go into a
            # cp.Parameter refreshed on every run (#1366)
            "deferrable_load_groups",
            # heat_topology is compiled down to the structural fields which ARE
            # part of the cache key (def_load_config_structure,
            # deferrable_load_groups, shared_thermal_tanks). The raw
            # heat_topology itself is excluded to avoid double-counting.
            "heat_topology",
            # Solver options (updated on cache hit)
            "lp_solver_timeout",
            "lp_solver_mip_rel_gap",
            "num_threads",
            "lp_solver",
            # Forecast method selection (not optimization structure)
            "weather_forecast_method",
            "load_cost_forecast_method",
            "production_price_forecast_method",
            "load_forecast_method",
            # Already handled by explicit fields or separate hash
            "def_load_config",
            "delta_forecast_daily",
        }
        # Extract def_load_config structure (which loads are thermal/thermal_battery/standard)
        # Include hash of thermal config contents to detect parameter changes
        def_load_config = optim_conf.get("def_load_config", []) or []
        def_structure = []
        for i, cfg in enumerate(def_load_config):
            cfg = cfg or {}
            if "thermal_config" in cfg:
                # Include hash of thermal_config contents to detect parameter changes
                # Exclude runtime parameters (start_temperature, desired_temperatures) from hash
                thermal_hash = config_hash(cfg["thermal_config"], thermal_runtime_keys)
                load_type = f"thermal_config:{thermal_hash}"
            elif "thermal_battery" in cfg:
                # Include hash of thermal_battery contents to detect parameter changes
                # Exclude runtime parameters (start_temperature, desired_temperatures) from hash
                thermal_hash = config_hash(cfg["thermal_battery"], thermal_runtime_keys)
                load_type = f"thermal_battery:{thermal_hash}"
            elif "thermal_source" in cfg:
                # Shared-tank source block (compiled from heat_topology). Its fields
                # (COP parameters, max_supply_temperature, ...) are baked into the
                # problem at build time, not parameterized, so any change must miss
                # the cache and force a rebuild.
                thermal_hash = config_hash(cfg["thermal_source"], thermal_runtime_keys)
                load_type = f"thermal_source:{thermal_hash}"
            else:
                load_type = "standard"
            def_structure.append((i, load_type))

        # Sequence loads read def_current_state and def_current_operating_timesteps
        # when the problem is built (they size the start-time variable and cut the
        # completed steps from the power sequence), so for these loads a change in
        # either value must miss the cache and rebuild the problem.
        nominal_powers = optim_conf.get("nominal_power_of_deferrable_loads")
        if nominal_powers is None:
            nominal_powers = []
        current_states = to_tuple(optim_conf.get("def_current_state", []))
        completed_steps = to_tuple(optim_conf.get("def_current_operating_timesteps", []))
        sequence_load_running_state = tuple(
            (
                i,
                current_states[i] if i < len(current_states) else None,
                completed_steps[i] if i < len(completed_steps) else None,
            )
            for i, power in enumerate(nominal_powers)
            if isinstance(power, list)
        )

        # Above one inverter the optimizer does not read the plant-wide hybrid flag (it is
        # fixed here and left out of the plant hash) and curtailment is a per-inverter
        # list, kept hashable as a tuple (#1150).
        n_inv = utils.validate_num_inverters(plant_conf)
        inverter_is_hybrid = False if n_inv > 1 else plant_conf.get("inverter_is_hybrid", False)
        compute_curtailment = plant_conf.get("compute_curtailment", False)
        if isinstance(compute_curtailment, list):
            compute_curtailment = tuple(compute_curtailment)
        plant_hash_skips = (
            (plant_runtime_keys | {"inverter_is_hybrid"}) if n_inv > 1 else plant_runtime_keys
        )

        return OptimizationCacheKey(
            number_of_deferrable_loads=optim_conf.get("number_of_deferrable_loads", 0),
            set_use_battery=optim_conf.get("set_use_battery", False),
            set_use_pv=optim_conf.get("set_use_pv", True),
            treat_deferrable_load_as_semi_cont=to_tuple(
                optim_conf.get("treat_deferrable_load_as_semi_cont", [])
            ),
            set_deferrable_load_single_constant=to_tuple(
                optim_conf.get("set_deferrable_load_single_constant", [])
            ),
            set_deferrable_startup_penalty=to_tuple(
                optim_conf.get("set_deferrable_startup_penalty", [])
            ),
            deferrable_load_max_cost=to_tuple(optim_conf.get("deferrable_load_max_cost", [])),
            set_deferrable_max_startups=to_tuple(optim_conf.get("set_deferrable_max_startups", [])),
            set_deferrable_load_as_timeseries=to_tuple(
                optim_conf.get("set_deferrable_load_as_timeseries", [])
            ),
            # Note: The following are parameterized and don't require rebuild:
            # - start_timesteps and end_timesteps (via window masks)
            # - operating_hours_of_each_deferrable_load (via Big-M energy constraints)
            nominal_power_of_deferrable_loads=to_tuple(
                optim_conf.get("nominal_power_of_deferrable_loads", [])
            ),
            def_load_config_structure=tuple(def_structure),
            deferrable_load_groups=groups_key(optim_conf.get("deferrable_load_groups")),
            # shared_thermal_tanks change problem structure (new tank state
            # variable + dynamics constraints), so include a structure hash.
            shared_thermal_tanks=tuple(
                (
                    t.get("id", ""),
                    tuple(int(k) for k in t.get("load_ids", [])),
                    config_hash(
                        {
                            k: v
                            for k, v in t.items()
                            if k not in {"start_temperature", "draw_off_demand"}
                        },
                    ),
                )
                for t in optim_conf.get("shared_thermal_tanks", []) or []
            ),
            # is_electric_load changes p_def_sum membership, hence the electric
            # power balance shape, hence structural.
            is_electric_load=to_tuple(optim_conf.get("is_electric_load", [])),
            sequence_load_running_state=sequence_load_running_state,
            inverter_is_hybrid=inverter_is_hybrid,
            compute_curtailment=compute_curtailment,
            optimization_time_step_s=to_seconds(retrieve_hass_conf.get("optimization_time_step")),
            delta_forecast_daily_s=to_seconds(optim_conf.get("delta_forecast_daily")),
            num_timesteps=num_timesteps,
            costfun=costfun,
            plant_conf_hash=config_hash(plant_conf, plant_hash_skips),
            optim_conf_structural_hash=config_hash(optim_conf, optim_conf_runtime_keys),
            remote_tokens_digest=_tokens_digest(retrieve_hass_conf.get("remote_tokens")),
        )

    @classmethod
    def get(
        cls,
        optim_conf: dict,
        plant_conf: dict,
        costfun: str,
        retrieve_hass_conf: dict,
        logger: logging.Logger,
        num_timesteps: int | None = None,
    ) -> "Optimization | None":
        """
        Get cached Optimization object if configuration matches.

        Returns None if cache is empty or configuration has changed.
        Thread-safe via internal locking.
        """
        cache_key = cls._compute_cache_key(
            optim_conf, plant_conf, costfun, retrieve_hass_conf, num_timesteps
        )

        with cls._lock:
            if cls._instance is not None and cls._cache_key == cache_key:
                age = datetime.now() - cls._last_used if cls._last_used else timedelta(0)
                logger.debug(
                    f"OptimizationCache HIT: Reusing cached optimization object "
                    f"(age={age.total_seconds():.1f}s) - warm-start enabled"
                )
                cls._last_used = datetime.now()
                return cls._instance

            if cls._instance is not None:
                # Log which fields changed for debugging
                if cls._cache_key is not None:
                    changed_fields = []
                    for field in cache_key.__dataclass_fields__:
                        old_val = getattr(cls._cache_key, field)
                        new_val = getattr(cache_key, field)
                        if old_val != new_val:
                            changed_fields.append(f"{field}: {old_val!r} -> {new_val!r}")
                    if changed_fields:
                        logger.debug(
                            f"OptimizationCache MISS: Config changed - {', '.join(changed_fields)}"
                        )
                    else:
                        logger.debug("OptimizationCache MISS: Config changed (unknown diff)")
                else:
                    logger.debug("OptimizationCache MISS: Config changed, rebuilding optimization")
            else:
                logger.debug("OptimizationCache MISS: Empty cache, building new optimization")

            return None

    @classmethod
    def put(
        cls,
        opt: "Optimization",
        optim_conf: dict,
        plant_conf: dict,
        costfun: str,
        retrieve_hass_conf: dict,
        logger: logging.Logger,
        num_timesteps: int | None = None,
    ) -> None:
        """Store Optimization object in cache. Thread-safe via internal locking."""
        cache_key = cls._compute_cache_key(
            optim_conf, plant_conf, costfun, retrieve_hass_conf, num_timesteps
        )
        with cls._lock:
            cls._instance = opt
            cls._cache_key = cache_key
            cls._last_used = datetime.now()
            logger.debug(
                f"OptimizationCache: Stored optimization object "
                f"(loads={cache_key.number_of_deferrable_loads}, battery={cache_key.set_use_battery})"
            )

    @classmethod
    def clear(cls, logger: logging.Logger | None = None) -> None:
        """Clear the cache (e.g., for testing or explicit invalidation). Thread-safe."""
        with cls._lock:
            cls._instance = None
            cls._cache_key = None
            cls._last_used = None
            if logger:
                logger.debug("OptimizationCache: CLEARED")

    @classmethod
    def get_stats(cls) -> dict:
        """Get cache statistics for debugging. Thread-safe."""
        with cls._lock:
            return {
                "has_instance": cls._instance is not None,
                "cache_key": cls._cache_key,
                "last_used": cls._last_used.isoformat() if cls._last_used else None,
            }


async def _retrieve_from_file(
    emhass_conf: dict,
    test_df_literal: str,
    rh: RetrieveHass,
    retrieve_hass_conf: dict,
    optim_conf: dict,
) -> tuple[bool, object]:
    """Helper to retrieve data from a pickle file and configure variables."""
    rh.df_final, days_list, var_list, rh.ha_config = await state_files.load_history(
        emhass_conf, test_df_literal
    )
    rh.var_list = var_list
    # Assign variables based on set_type
    retrieve_hass_conf["sensor_power_load_no_var_loads"] = str(var_list[0])
    if optim_conf.get("set_use_pv", True):
        retrieve_hass_conf["sensor_power_photovoltaics"] = str(var_list[1])
        retrieve_hass_conf["sensor_linear_interp"] = [
            retrieve_hass_conf["sensor_power_photovoltaics"],
            retrieve_hass_conf["sensor_power_load_no_var_loads"],
        ]
        retrieve_hass_conf["sensor_replace_zero"] = [
            retrieve_hass_conf["sensor_power_photovoltaics"],
            var_list[2],
        ]
    else:
        retrieve_hass_conf["sensor_linear_interp"] = [
            retrieve_hass_conf["sensor_power_load_no_var_loads"]
        ]
        retrieve_hass_conf["sensor_replace_zero"] = []
    return True, days_list


def _append_entity_ids(var_list: list, value) -> None:
    """
    Append a battery_id sensor config value to ``var_list``.

    A list (N>1, already resolved and duplicate-checked by
    :func:`_resolve_battery_sensor_lists`) is appended element-wise, deduped
    against ``var_list``. The resolver only rejects a within-list or
    cross-list duplicate, not a battery sensor equal to the load sensor
    already at ``var_list[0]``, so this guard is genuinely reachable there,
    not redundant with it. A bare string (N=1) is appended unconditionally.
    """
    if isinstance(value, list):
        for entity_id in value:
            if entity_id not in var_list:
                var_list.append(entity_id)
    else:
        var_list.append(value)


def _append_battery_id_sensors(var_list: list, retrieve_hass_conf: dict) -> None:
    """Append the battery power and SoC sensor config values to ``var_list``."""
    _append_entity_ids(var_list, retrieve_hass_conf["sensor_power_battery"])
    _append_entity_ids(var_list, retrieve_hass_conf["sensor_battery_state_of_charge"])


async def _retrieve_from_hass(
    set_type: str,
    retrieve_hass_conf: dict,
    optim_conf: dict,
    rh: RetrieveHass,
    logger: logging.Logger | None,
) -> tuple[bool, object]:
    """Helper to retrieve live data from Home Assistant."""
    # Determine days_list based on set_type
    if set_type in ("perfect-optim", "adjust_pv", "battery_id"):
        days_list = utils.get_days_list(retrieve_hass_conf["historic_days_to_retrieve"])
    elif set_type == "naive-mpc-optim":
        days_list = utils.get_days_list(1)
    else:
        days_list = None  # Not needed for dayahead
    var_list = [retrieve_hass_conf["sensor_power_load_no_var_loads"]]
    if set_type == "battery_id":
        # Battery identification needs signed battery power and measured SoC,
        # one pair per battery. The load sensor stays at var_list[0] so
        # prepare_data's load handling is unchanged; the battery columns are
        # passed to prepare_data as protected_columns so its set_zero_min clip
        # cannot destroy the discharge direction or a measured 0% SoC (#1041).
        # A list value (N>1, already resolved by _identify_battery_impl) is
        # appended per-id, deduped against var_list; a bare string (N=1) is
        # the plain single-sensor case.
        _append_battery_id_sensors(var_list, retrieve_hass_conf)
        if logger:
            logger.debug(f"Variable list for battery_id retrieval: {var_list}")
    elif optim_conf.get("set_use_pv", True):
        var_list.append(retrieve_hass_conf["sensor_power_photovoltaics"])
        if optim_conf.get("set_use_adjusted_pv", True):
            var_list.append(retrieve_hass_conf["sensor_power_photovoltaics_forecast"])
            if logger:
                logger.debug(f"Variable list for data retrieval: {var_list}")
    if set_type != "battery_id":
        # Per-phase load/PV sensors (see number_of_phases/_add_phase_balance_constraints)
        # - purely opt-in via the sensor fields themselves, no extra
        # number_of_phases check needed here: an unconfigured (blank) entry
        # simply contributes nothing.
        for conf_key in ("sensor_power_load_phase", "sensor_power_photovoltaics_phase"):
            for entity_id in retrieve_hass_conf.get(conf_key, []) or []:
                if entity_id and entity_id not in var_list:
                    var_list.append(entity_id)
    success = await rh.get_data(
        days_list,
        var_list,
        minimal_response=False,
        significant_changes_only=False,
        # A stale battery's sensor shouldn't cost a healthy battery days it did
        # have data for; each battery's fit only reads its own two columns (#1061).
        keep_partial_days=(set_type == "battery_id"),
        # Lets battery identification hold short silences of its sensors at the
        # last recorded state (#1073); every other set_type is unchanged.
        record_staleness=(set_type == "battery_id"),
        # On the websocket path, a stretch with no statistics reaches battery
        # identification as a gap, as on REST, instead of being forward filled
        # (#1360); every other set_type gets the filled frame.
        keep_websocket_gaps=(set_type == "battery_id"),
    )
    return success, days_list


async def retrieve_home_assistant_data(
    set_type: str,
    get_data_from_file: bool,
    retrieve_hass_conf: dict,
    optim_conf: dict,
    rh: RetrieveHass,
    emhass_conf: dict,
    test_df_literal: str,
    logger: logging.Logger | None = None,
) -> tuple[bool, pd.DataFrame | None, list | None]:
    """Retrieve data from Home Assistant or file and prepare it for optimization."""

    if get_data_from_file:
        success, days_list = await _retrieve_from_file(
            emhass_conf, test_df_literal, rh, retrieve_hass_conf, optim_conf
        )
    else:
        success, days_list = await _retrieve_from_hass(
            set_type, retrieve_hass_conf, optim_conf, rh, logger
        )
    if not success:
        return False, None, days_list
    protected_columns = None
    if set_type == "battery_id":
        # The identifier needs both flow directions of the signed battery
        # power sensor and any legitimately measured 0% SoC sample, so these
        # columns are exempt from the set_zero_min clip (#1041). Columns not
        # present in the retrieved frame are ignored by prepare_data.
        protected_columns = []
        _append_battery_id_sensors(protected_columns, retrieve_hass_conf)
    rh.prepare_data(
        retrieve_hass_conf["sensor_power_load_no_var_loads"],
        load_negative=retrieve_hass_conf["load_negative"],
        set_zero_min=retrieve_hass_conf["set_zero_min"],
        var_replace_zero=retrieve_hass_conf["sensor_replace_zero"],
        var_interp=retrieve_hass_conf["sensor_linear_interp"],
        protected_columns=protected_columns,
    )
    return True, rh.df_final.copy(), days_list


def is_model_outdated(
    model_path: pathlib.Path,
    max_age_hours: int,
    logger: logging.Logger,
    label: str = "Adjusted PV model",
) -> bool:
    """
    Check if the saved model file is outdated based on its modification time.

    Format-agnostic: only the file mtime is inspected, so this serves both the
    adjusted-PV regressor pickle and the battery-identification JSON.

    :param model_path: Path to the saved model file.
    :type model_path: pathlib.Path
    :param max_age_hours: Maximum age in hours before model is considered outdated.
    :type max_age_hours: int
    :param logger: Logger object for logging information.
    :type logger: logging.Logger
    :param label: Human-readable name of the artifact, used in the log lines so
        the message matches the caller (e.g. "Battery identification model").
    :type label: str
    :return: True if model is outdated or doesn't exist, False otherwise.
    :rtype: bool
    """
    if not model_path.exists():
        logger.info(f"{label} file does not exist, will train new model")
        return True

    if max_age_hours <= 0:
        logger.info(f"{label} max age is set to 0, forcing model re-fit")
        return True

    model_mtime = datetime.fromtimestamp(model_path.stat().st_mtime)
    model_age = datetime.now() - model_mtime
    max_age = timedelta(hours=max_age_hours)

    if model_age > max_age:
        logger.info(
            f"{label} is outdated (age: {model_age.total_seconds() / 3600:.1f}h, "
            f"max: {max_age_hours}h), will train new model"
        )
        return True
    else:
        logger.info(
            f"Using existing {label} (age: {model_age.total_seconds() / 3600:.1f}h, "
            f"max: {max_age_hours}h)"
        )
        return False


async def _retrieve_and_fit_pv_model(
    fcst: Forecast,
    get_data_from_file: bool,
    retrieve_hass_conf: dict,
    optim_conf: dict,
    rh: RetrieveHass,
    emhass_conf: dict,
    test_df_literal: pd.DataFrame,
) -> bool:
    """
    Helper function to retrieve data and fit the PV adjustment model.

    :param fcst: Forecast object used for PV forecast adjustment.
    :type fcst: Forecast
    :param get_data_from_file: Whether to retrieve data from a file instead of Home Assistant.
    :type get_data_from_file: bool
    :param retrieve_hass_conf: Configuration dictionary for retrieving data from Home Assistant.
    :type retrieve_hass_conf: dict
    :param optim_conf: Configuration dictionary for optimization settings.
    :type optim_conf: dict
    :param rh: RetrieveHass object for interacting with Home Assistant.
    :type rh: RetrieveHass
    :param emhass_conf: Configuration dictionary for emhass paths and settings.
    :type emhass_conf: dict
    :param test_df_literal: DataFrame containing test data for debugging purposes.
    :type test_df_literal: pd.DataFrame
    :return: True if successful, False otherwise.
    :rtype: bool
    """
    # Retrieve data from Home Assistant
    success, df_input_data, days_list = await retrieve_home_assistant_data(
        "adjust_pv",
        get_data_from_file,
        retrieve_hass_conf,
        optim_conf,
        rh,
        emhass_conf,
        test_df_literal,
    )
    if not success:
        return False
    # Best-effort retrieval of the curtailment history: timesteps where PV was
    # curtailed must not train the adjustment model (issue #1026). Any failure
    # here (no history, entity missing) falls back to unfiltered training.
    curtailment_series = None
    plant_conf = getattr(fcst, "plant_conf", None) or {}
    if utils.any_inverter_curtails(plant_conf) and not get_data_from_file:
        params = getattr(fcst, "params", None) or {}
        curtailment_entity = (
            params.get("passed_data", {})
            .get("custom_pv_curtailment_id", {})
            .get("entity_id", "sensor.p_pv_curtailment")
        )
        try:
            success_curtailment = await rh.get_data(days_list, [curtailment_entity])
            if success_curtailment is not False and curtailment_entity in rh.df_final.columns:
                curtailment_series = rh.df_final[curtailment_entity].copy()
            else:
                fcst.logger.info(
                    f"No history for curtailment entity {curtailment_entity}, "
                    "training the PV adjustment on unfiltered data."
                )
        except Exception as e:
            # The type only: the error's text can quote Home Assistant's reply
            fcst.logger.info(
                f"Could not retrieve curtailment history ({error_type(e)}), "
                "training the PV adjustment on unfiltered data."
            )
    # Call data preparation method
    fcst.adjust_pv_forecast_data_prep(df_input_data, curtailment_series=curtailment_series)
    n_splits = 5
    x_adjust_pv = getattr(fcst, "x_adjust_pv", None)
    if x_adjust_pv is not None and len(x_adjust_pv) <= n_splits:
        fcst.logger.warning(
            f"Not enough data to fit the PV model (found {len(x_adjust_pv)} samples, "
            f"require > {n_splits}). Falling back to unadjusted PV forecast."
        )
        return False
    # Call the fit method
    await fcst.adjust_pv_forecast_fit(
        n_splits=n_splits,
        regression_model=optim_conf["adjusted_pv_regression_model"],
    )
    return True


async def adjust_pv_forecast(
    logger: logging.Logger,
    fcst: Forecast,
    p_pv_forecast: pd.Series,
    get_data_from_file: bool,
    retrieve_hass_conf: dict,
    optim_conf: dict,
    rh: RetrieveHass,
    emhass_conf: dict,
    test_df_literal: pd.DataFrame,
) -> pd.Series:
    """
    Adjust the photovoltaic (PV) forecast using historical data and a regression model.

    This method retrieves historical data, prepares it for model fitting, trains a regression
    model, and adjusts the provided PV forecast based on the trained model.

    :param logger: Logger object for logging information and errors.
    :type logger: logging.Logger
    :param fcst: Forecast object used for PV forecast adjustment.
    :type fcst: Forecast
    :param p_pv_forecast: The initial PV forecast to be adjusted.
    :type p_pv_forecast: pd.Series
    :param get_data_from_file: Whether to retrieve data from a file instead of Home Assistant.
    :type get_data_from_file: bool
    :param retrieve_hass_conf: Configuration dictionary for retrieving data from Home Assistant.
    :type retrieve_hass_conf: dict
    :param optim_conf: Configuration dictionary for optimization settings.
    :type optim_conf: dict
    :param rh: RetrieveHass object for interacting with Home Assistant.
    :type rh: RetrieveHass
    :param emhass_conf: Configuration dictionary for emhass paths and settings.
    :type emhass_conf: dict
    :param test_df_literal: DataFrame containing test data for debugging purposes.
    :type test_df_literal: pd.DataFrame
    :return: The adjusted PV forecast as a pandas Series. On handled model training
        or loading failures, the original unadjusted PV forecast is returned.
    :rtype: pd.Series
    """
    # Normalize data_path to Path object for safety (handles both str and Path types)
    data_path = pathlib.Path(emhass_conf["data_path"])
    model_filename = "adjust_pv_regressor.pkl"
    model_path = data_path / model_filename
    max_age_hours = optim_conf.get("adjusted_pv_model_max_age", 24)
    # Check if model needs to be re-fitted
    if is_model_outdated(model_path, max_age_hours, logger):
        logger.info("Adjusting PV forecast, retrieving history data for model fit")
        success = await _retrieve_and_fit_pv_model(
            fcst,
            get_data_from_file,
            retrieve_hass_conf,
            optim_conf,
            rh,
            emhass_conf,
            test_df_literal,
        )
        if not success:
            logger.warning(
                "Could not train adjusted PV model, falling back to unadjusted PV forecast."
            )
            return p_pv_forecast
    else:
        # Load existing model
        logger.info("Loading existing adjusted PV model from file")
        try:
            # An UntrustedPickle is an UnpicklingError: the model is fitted again
            fcst.model_adjust_pv = await state_files.load_trusted_file(
                model_path, state_files.KIND_ADJUST_PV, emhass_conf
            )
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError) as e:
            logger.error(f"Failed to load existing adjusted PV model: {type(e).__name__}: {str(e)}")
            logger.warning(
                "Model file may be corrupted or incompatible. Falling back to re-fitting the model."
            )
            # Use helper function to retrieve data and re-fit model
            success = await _retrieve_and_fit_pv_model(
                fcst,
                get_data_from_file,
                retrieve_hass_conf,
                optim_conf,
                rh,
                emhass_conf,
                test_df_literal,
            )
            if not success:
                logger.error(
                    "Failed to retrieve data for model re-fit after load error. Falling back to unadjusted forecast."
                )
                return p_pv_forecast
            logger.info("Successfully re-fitted model after load failure")
        except Exception as e:
            logger.error(
                f"Unexpected error loading adjusted PV model: {type(e).__name__}: {str(e)}"
            )
            logger.warning(
                "Unable to load the adjusted PV model. Falling back to unadjusted PV forecast."
            )
            return p_pv_forecast
    # Call the predict method
    p_pv_forecast_in = p_pv_forecast.rename("forecast").to_frame()
    try:
        p_pv_forecast_out = fcst.adjust_pv_forecast_predict(forecasted_pv=p_pv_forecast_in)
    except ValueError as e:
        # A model persisted by an older version may have been trained on a
        # different feature set (e.g. the raw integer "hour" feature that was
        # replaced by the cyclic hour encoding). scikit-learn then raises a
        # ValueError on predict (feature-name mismatch). Re-fit once with the
        # current feature set and retry; other exception types propagate.
        logger.warning(
            f"Adjusted PV model prediction failed ({type(e).__name__}: {e}). "
            "The saved model may predate a feature-set change. Re-fitting."
        )
        success = await _retrieve_and_fit_pv_model(
            fcst,
            get_data_from_file,
            retrieve_hass_conf,
            optim_conf,
            rh,
            emhass_conf,
            test_df_literal,
        )
        if not success:
            logger.warning(
                "Could not re-fit the adjusted PV model, falling back to unadjusted PV forecast."
            )
            return p_pv_forecast
        p_pv_forecast_out = fcst.adjust_pv_forecast_predict(forecasted_pv=p_pv_forecast_in)
    # Update the PV forecast
    return p_pv_forecast_out["adjusted_forecast"].rename(None)


# Suggest-tier HA sensor entity ids (fixed; not user-configurable).
BATTERY_ID_CAPACITY_SENSOR = "sensor.battery_identified_capacity"
BATTERY_ID_RTE_SENSOR = "sensor.battery_identified_round_trip_efficiency"


def _batt_conf_val(value, k: int | None):
    """
    Scalar-or-list read for a plant_conf battery value (#1032 array-ifies 9
    plant_conf battery params at number_of_batteries > 1).

    k=None (N=1) always returns ``value`` unchanged, so every call site's N=1
    output is identical to master regardless of this helper's existence. This
    is unrelated to the sensor-key list/bare-string ambiguity (CONTRACT.md's
    SCOPE NOTE on invariant 1): this helper only ever reads plant_conf battery
    params, which keep #1032's own scalar-at-N=1 normalisation. At N>1, k
    selects index k of a per-battery list; a value that is still a bare
    scalar despite k being given is returned as-is (defensive: normal configs
    are already array-ified by check_batt_params before plant_conf reaches
    here, but a hand-built plant_conf, e.g. in a test fixture, may not be).
    """
    if k is None or not isinstance(value, list):
        return value
    return value[k]


def _resolve_battery_sensor_lists(
    retrieve_hass_conf: dict, num_batteries: int, logger: logging.Logger
) -> tuple[list, list] | None:
    """
    Resolve sensor_power_battery / sensor_battery_state_of_charge into exact-
    length per-battery lists, index-matched to the battery config lists.

    Deliberately NO scalar broadcast at num_batteries > 1: one HA sensor
    cannot identify two independent batteries, unlike the numeric plant_conf
    params check_batt_params fans out. At N=1 a bare scalar (today's only
    supported shape) and a length-1 list both resolve to a single-element
    list. Anything else at N>1 (a scalar, or a list of the wrong length) is a
    misconfiguration. So is any list entry that is not a non-empty entity-id
    string, a duplicate id within one list (two batteries sharing a meter), or
    an id shared between the power and SOC lists (one entity cannot be both
    signals). Every rejection returns None after logging one precise warning
    naming the offending key and what's wrong, so the caller can skip cleanly
    before ever touching retrieval.
    """
    resolved: dict[str, list] = {}
    for key in ("sensor_power_battery", "sensor_battery_state_of_charge"):
        raw = retrieve_hass_conf.get(key)
        if isinstance(raw, list):
            if len(raw) != num_batteries:
                logger.warning(
                    "Battery identification: '%s' is a list of length %d but "
                    "number_of_batteries=%d requires exactly %d entity ids "
                    "(one per battery); skipping.",
                    key,
                    len(raw),
                    num_batteries,
                    num_batteries,
                )
                return None
            for idx, entry in enumerate(raw):
                if not isinstance(entry, str) or not entry:
                    logger.warning(
                        "Battery identification: '%s'[%d] is %r, expected a "
                        "non-empty entity-id string; skipping.",
                        key,
                        idx,
                        entry,
                    )
                    return None
            if num_batteries > 1:
                seen: set[str] = set()
                for entry in raw:
                    if entry in seen:
                        logger.warning(
                            "Battery identification: '%s' has duplicate entity id "
                            "%r; one sensor cannot identify two batteries; skipping.",
                            key,
                            entry,
                        )
                        return None
                    seen.add(entry)
            resolved[key] = list(raw)
        else:
            if num_batteries > 1:
                logger.warning(
                    "Battery identification: '%s' is a single value (%r) but "
                    "number_of_batteries=%d requires a list of %d entity ids "
                    "(one per battery, no broadcast for per-battery sensors); "
                    "skipping.",
                    key,
                    raw,
                    num_batteries,
                    num_batteries,
                )
                return None
            resolved[key] = [raw]
    power_list = resolved["sensor_power_battery"]
    soc_list = resolved["sensor_battery_state_of_charge"]
    if num_batteries > 1:
        overlap = set(power_list) & set(soc_list)
        if overlap:
            logger.warning(
                "Battery identification: entity id(s) %s used as both a power "
                "and a state-of-charge sensor; one entity cannot be both "
                "signals; skipping.",
                sorted(overlap),
            )
            return None
    return power_list, soc_list


# On-disk persistence: flat v1 payload at N=1 (same JSON shape as master for
# both a bare-string and a length-1-list sensor config - see CONTRACT.md's
# SCOPE NOTE on invariant 1); a schema_version=2 container of per-battery
# v1-style payloads at N>1, keyed by str(k), so one battery's freshness/
# failure never touches another's entry.
_BATTERY_ID_SCHEMA_VERSION_V2 = 2
# _BATTERY_ID_SCHEMA_VERSION_V1 is imported above (aliased from
# emhass.battery_identification.SCHEMA_VERSION): written into a failure-only
# N=1 payload or N>1 slot (see _record_battery_identification_failed_attempt)
# when there is no usable prior fit to retain. Importing it (rather than
# redeclaring the literal here) keeps the flat-payload schema_version and
# BatteryIdentificationResult.to_dict()'s own schema_version in sync by
# construction.


def _load_battery_identification_container(
    json_path: pathlib.Path, logger: logging.Logger, *, warn_unreadable: bool = True
) -> dict:
    """
    Read the persisted battery-identification JSON as a v2 per-battery container.

    Tolerant of every "not a usable v2 container" shape: missing file,
    unreadable JSON, a flat v1 payload (has "status" at top level, no
    "batteries" dict), and a foreign/future schema_version all normalise to an
    empty container, so every battery in the per-k loop is treated as
    absent/stale and re-fits - exactly like a missing file does today. A v1
    (or v3+) file is never partially parsed as v2.
    """
    empty = {"schema_version": _BATTERY_ID_SCHEMA_VERSION_V2, "batteries": {}}
    if not json_path.exists():
        return empty
    try:
        payload = json.loads(_read_battery_identification_bytes(json_path))
    except (KeyError, ValueError, OSError, RecursionError) as e:
        if warn_unreadable:
            logger.warning(
                f"Battery identification result unreadable ({type(e).__name__}); will re-fit."
            )
        return empty
    if not isinstance(payload, dict) or not isinstance(payload.get("batteries"), dict):
        return empty
    if payload.get("schema_version") != _BATTERY_ID_SCHEMA_VERSION_V2:
        return empty
    return {
        "schema_version": _BATTERY_ID_SCHEMA_VERSION_V2,
        "batteries": dict(payload["batteries"]),
    }


def _atomic_json_write(json_path: pathlib.Path, data: dict) -> None:
    """
    Write ``data`` as JSON to ``json_path`` atomically (tmp + os.replace).

    Unique temp name (pid + uuid) so overlapping identify_battery calls in
    the same process never share a tmp file before the replace.
    """
    state_files.replace_whole_sync(
        json_path, json.dumps(data, indent=2).encode("utf-8"), state_files.SHARED_MODE
    )


# The battery identification file is a few KiB; a larger one is not EMHASS's
_BATTERY_ID_MAX_BYTES = 16 << 20


def _read_battery_identification_bytes(json_path: pathlib.Path) -> bytes:
    """The file's bytes: a regular file only, read without blocking (state_files)."""
    return state_files.read_regular_file(json_path, nofollow=False, max_size=_BATTERY_ID_MAX_BYTES)


def _read_raw_battery_identification_json(json_path: pathlib.Path):
    """
    Read the raw persisted JSON with no shape normalisation, or ``None`` if
    the file is missing or unreadable.

    Used by the failure-recording paths, which must distinguish v1/v2/foreign
    shapes themselves rather than have
    :func:`_load_battery_identification_container` silently normalise a
    foreign shape away before they get a chance to look at it.
    """
    try:
        return json.loads(_read_battery_identification_bytes(json_path))
    except (KeyError, ValueError, OSError, RecursionError):
        return None


def _write_battery_identification_container(
    json_path: pathlib.Path, logger: logging.Logger, k: int, entry: dict
) -> None:
    """
    Read-modify-write a single battery's entry into the on-disk v2 container.

    Re-reads the container from disk immediately before merging, rather than
    writing back an in-memory copy loaded at the start of the run: two
    concurrent identify_battery runs (e.g. a dayahead call racing an MPC cron)
    both loading before either writes would otherwise let the second writer's
    whole-container overwrite silently drop the first writer's entry. Re-
    reading here shrinks that lost-update window to the time between this
    read and this write, not the whole per-k loop. The write itself is still
    atomic (tmp + os.replace), so a crash mid-write can never corrupt the file
    or lose any OTHER battery's already-persisted entry.
    """
    # The initial read already reports an unreadable file; do not repeat it
    # during the per-battery merge.
    container = _load_battery_identification_container(json_path, logger, warn_unreadable=False)
    container["batteries"][str(k)] = entry
    _atomic_json_write(json_path, container)


def _battery_id_sensors_match(sensors, current_power: str, current_soc: str) -> bool:
    """
    True iff ``sensors`` (an entry's or a last_attempt's own recorded
    ``{"power": ..., "soc": ...}`` pair) matches the CURRENTLY resolved
    ``(current_power, current_soc)`` pair.

    Missing (e.g. an entry written before this field existed) or malformed
    ``sensors`` both count as not-matching. Shared by
    :func:`_battery_fit_is_stale` (both its ok-record and last_attempt
    freshness branches) and the N>1 not-stale publish gate, so "does this
    record's sensors match the current pair" has one definition, not two.
    """
    return (
        isinstance(sensors, dict)
        and sensors.get("power") == current_power
        and sensors.get("soc") == current_soc
    )


def _battery_id_estimate_is_readable(entry: dict) -> bool:
    """
    False when a stored record holds ``capacity_kwh`` or
    ``round_trip_efficiency`` as something other than an object. Such a record
    cannot be logged or published, so it is not served: it is re-fitted, subject
    to the same recorded-attempt backoff as any other record.
    """
    return all(
        isinstance(entry.get(key, {}), dict) for key in ("capacity_kwh", "round_trip_efficiency")
    )


def _battery_identification_last_attempt(entry) -> dict | None:
    """
    Return ``entry["last_attempt"]`` if it is well-formed enough to trust as a
    recorded failure - a dict with a truthy ``status`` and a parsable
    ``attempted_at`` - else ``None``.

    The backoff readers (the N=1 cache-hit branch and :func:`_battery_fit_is_stale`)
    fall through to a re-fit when this returns ``None``, so a malformed
    last_attempt (missing, not a dict, no status, unparsable attempted_at -
    e.g. a hand-edited or truncated file) can never become a permanent no-fit
    trap.
    """
    if not isinstance(entry, dict):
        return None
    attempt = entry.get("last_attempt")
    if not isinstance(attempt, dict) or not attempt.get("status"):
        return None
    try:
        datetime.fromisoformat(attempt.get("attempted_at"))
    except (TypeError, ValueError):
        return None
    return attempt


def _battery_id_agreement_hold(entry) -> bool:
    """
    True when a retained ok record must not be served because a fit attempt
    since it was stored was held back by the same-source agreement gate and
    none has passed since (#1072, #1294).

    The gate holds back a fresh fit above the 0.985 one-way efficiency edge
    when its cross-check agrees, but a record in that range stored before the
    gate existed, or fitted from a history too short for the cross-check to
    run, would otherwise keep being served as the retained record (#1052). So
    the record is held only when its stored ``eta_charge_symmetric`` is above
    that same edge and its well-formed ``last_attempt`` carries
    ``agreement_hold: true`` (the failure recorder keeps the flag through
    later failures until a fit passes). A record at or below the edge is
    served as before. A record above the edge is held whatever its own
    cross-check said: newer data agreeing near the ceiling counts against it.

    No sensor pair is checked here. At N>1 the flag only ever means the
    record's own pair was held (the failure recorder never records a hold
    for another pair, it only carries one), and the N>1 publish gate already
    requires the record's sensors to match the current pair before asking.

    Anything malformed returns False and the record is served as before, so a
    hand-edited file can never become a silent permanent suppression.
    """
    if not isinstance(entry, dict) or entry.get("status") != "ok":
        return False
    eta = entry.get("eta_charge_symmetric")
    edge = battery_identification.SQRT_RTE_HIGH - battery_identification.AGREEMENT_EDGE_MARGIN
    # bool is an int subclass; NaN and infinity fail the chained comparison.
    if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not edge < eta < float("inf"):
        return False
    attempt = _battery_identification_last_attempt(entry)
    return attempt is not None and attempt.get("agreement_hold") is True


def _record_battery_identification_failed_attempt(
    existing: dict | None,
    status: str,
    messages: list[str],
    sensors: dict | None = None,
    agreement_hold: bool = False,
) -> dict:
    """
    Build the payload/slot to persist for a failed identification attempt.

    If ``existing`` is a retained ok record (a dict with ``status == "ok"``),
    every field is kept and ``last_attempt`` is added/replaced - a failed fit
    never destroys a retained ok record. Otherwise (missing, unreadable, or
    already non-ok) the result is a failure-only payload: ``schema_version``
    and ``last_attempt`` only, deliberately with NO top-level/slot-level
    ``status``, so it can never be mistaken for a fit result by any of the
    several places that gate on ``status == "ok"``.

    ``sensors`` is recorded inside ``last_attempt`` only when given. N>1
    callers pass the attempted ``(power, soc)`` pair - required so a later
    sensor-list edit can void the backoff (see _battery_fit_is_stale). The
    N=1 caller does not pass it: the N=1 cache-hit branch is deliberately
    sensor-indifferent (it never consults sensor_power_battery/
    sensor_battery_state_of_charge on a cache hit), so recording sensors
    there would be dead data.

    ``agreement_hold`` is the result's flag from the same-source agreement
    gate. Against a retained ok record the flag means "the record's own
    sensor pair was held and no fit has passed since":
    ``"agreement_hold": true`` is recorded in ``last_attempt`` when the gate
    held this attempt and it was made against the record's own pair (always
    at N=1, which passes no ``sensors``), or when the previous well-formed
    last_attempt already carried it, whatever pair this attempt used. A gate
    hold against another pair is not recorded, so it can never suppress this
    record after the list is edited back. With no retained ok record the
    flag is recorded as given. Every other attempt keeps the same keys as
    before. It is what stops a retained near-ceiling record being served
    (see :func:`_battery_id_agreement_hold`).

    ``existing`` must already be known to be the SAME schema shape this
    caller expects (flat v1 at N=1, a v2 container slot at N>1): this
    function only distinguishes "ok" from "not ok" within that shape, it
    does not detect a foreign shape (e.g. a v2 container passed in at N=1).
    A foreign shape would fail the ``status == "ok"`` check and take the
    "no usable prior payload" branch, silently discarding it - so both call
    sites check for a foreign shape and skip the write entirely BEFORE
    calling this, rather than relying on this function to notice.
    """
    attempt = {
        "status": status,
        "attempted_at": datetime.now(UTC).isoformat(),
        "messages": messages,
    }
    if sensors is not None:
        attempt["sensors"] = sensors
    if isinstance(existing, dict) and existing.get("status") == "ok":
        new_payload = dict(existing)
        # Only a hold of the record's own pair counts. A hold lasts until a fit
        # passes (a pass replaces the record and its last_attempt), so a later
        # failure for another reason, or against another pair and back, keeps
        # it rather than serving the record again.
        own_pair = sensors is None or (
            isinstance(sensors, dict)
            and _battery_id_sensors_match(
                existing.get("sensors"), sensors.get("power"), sensors.get("soc")
            )
        )
        previous = _battery_identification_last_attempt(existing)
        if (agreement_hold is True and own_pair) or (
            previous is not None and previous.get("agreement_hold") is True
        ):
            attempt["agreement_hold"] = True
    else:
        if agreement_hold is True:
            attempt["agreement_hold"] = True
        new_payload = {"schema_version": _BATTERY_ID_SCHEMA_VERSION_V1}
    new_payload["last_attempt"] = attempt
    return new_payload


def _battery_fit_is_stale(
    logger: logging.Logger,
    entry,
    current_power: str,
    current_soc: str,
    max_age_hours: float,
    k: int,
) -> bool:
    """
    Per-battery counterpart to :func:`is_model_outdated`: freshness comes from
    the stored entry's own timestamp fields, not the shared file's mtime, so
    one battery's fresh fit (or fresh recorded failure) can never suppress
    another battery's retry.

    ``entry`` is whatever the persisted container has under ``batteries[str(k)]``
    - possibly ``None`` (missing), possibly corrupt (hand-edited or from a
    future incompatible writer). This function must never raise, since it
    runs inside an eager per-k scan (`stale_ks`) computed before the main
    loop, and one corrupt entry must not abort every other battery's
    freshness read for the whole cycle.

    Not stale (a re-fit is skipped) iff, for the CURRENT ``(power, soc)`` pair:

    * the entry has a retained ``status == "ok"`` record fitted against this
      exact pair, within ``max_age_hours`` of its ``fitted_at``; OR
    * the entry has a well-formed ``last_attempt`` (a recorded failure, see
      :func:`_battery_identification_last_attempt`) made against this exact pair, within
      ``max_age_hours`` of its ``attempted_at`` - this is the backoff #1052
      adds: a battery whose fits keep failing retries at ``max_age_hours``
      cadence instead of re-fitting every run.

    Either branch requires the record's own ``sensors`` to match the
    currently resolved pair: missing (e.g. an entry written before this field
    existed) or mismatched (the lists were edited or reordered since the fit
    or attempt) both count as not-matching for that branch, so a cached ok
    result or a backed-off failure is never served for a different sensor
    pair than it was fitted/attempted against.

    ``max_age_hours <= 0`` is checked BEFORE either branch, so "0 means
    attempt every run" can never be defeated by a fresh last_attempt.

    A genuinely unusable entry (not a dict, or a dict with neither a usable
    ok record nor a well-formed last_attempt at all) logs a WARNING and is
    treated as stale. An entry that DOES have a usable ok record or
    last_attempt, just not a fresh-and-matching one right now (a sensor-pair
    change, ordinary expiry, or an unparsable/missing timestamp), logs at
    INFO instead - this includes a well-formed recorded failure simply still
    inside its backoff window, which is normal, expected operation, not a
    problem (see #1052: a WARNING firing every cycle for a backoff that is
    working as designed was the complaint this feature exists to fix).
    """
    label = f"Battery {k} identification model"
    if not isinstance(entry, dict):
        if entry is not None:
            logger.warning(
                f"{label} persisted entry is not a usable object "
                f"({type(entry).__name__}); will re-fit."
            )
        else:
            logger.info(f"{label} has no recorded fit, will train new model")
        return True

    if max_age_hours <= 0:
        logger.info(f"{label} max age is set to 0, forcing model re-fit")
        return True

    def _age_of(timestamp) -> timedelta | None:
        if not timestamp:
            return None
        try:
            dt = datetime.fromisoformat(timestamp)
        except (ValueError, TypeError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return datetime.now(UTC) - dt

    max_age = timedelta(hours=max_age_hours)

    if (
        entry.get("status") == "ok"
        and _battery_id_estimate_is_readable(entry)
        and _battery_id_sensors_match(entry.get("sensors"), current_power, current_soc)
    ):
        age = _age_of(entry.get("fitted_at"))
        if age is not None and age <= max_age:
            logger.info(
                f"Using existing {label} (age: {age.total_seconds() / 3600:.1f}h, "
                f"max: {max_age_hours}h)"
            )
            return False

    attempt = _battery_identification_last_attempt(entry)
    if attempt is not None and _battery_id_sensors_match(
        attempt.get("sensors"), current_power, current_soc
    ):
        age = _age_of(attempt.get("attempted_at"))
        if age is not None and age <= max_age:
            logger.info(
                f"{label} recorded a failed attempt "
                f"(status={_battery_id_safe_log_value(attempt.get('status'))}, "
                f"age: {age.total_seconds() / 3600:.1f}h, max: {max_age_hours}h); "
                "keeping configured battery values, backing off."
            )
            return False

    # Neither branch is fresh-and-matching: either a genuinely unusable entry
    # (warn) or a normal expiry / sensor-pair change / expired attempt (info).
    # The INFO wording deliberately doesn't claim WHICH of those it is - it
    # also covers a missing/unparsable fitted_at or attempted_at (_age_of
    # returned None above), which is neither "outdated" nor "re-bound".
    if entry.get("status") == "ok" or attempt is not None:
        logger.info(
            f"{label} has no fresh, matching record for the current sensor pair "
            "(outdated, re-bound, or an unreadable timestamp); will re-fit."
        )
    else:
        logger.warning(
            f"{label} persisted entry has status "
            f"{_battery_id_safe_log_value(entry.get('status'))!r}, not 'ok', "
            "and no usable recorded attempt; will re-fit."
        )
    return True


def _battery_id_safe_log_value(value: object) -> str:
    """Render persisted battery identification scalars as bounded, single-line log text.

    Normal numeric, None and status values remain unchanged. Untrusted control
    characters are escaped before reaching the existing plain-text logger.
    """
    if value is not None and not isinstance(value, (str, int, float, bool)):
        return "<invalid>"
    raw = str(value)
    if len(raw) > 160:
        raw = raw[:160] + "...[truncated]"
    return json.dumps(raw, ensure_ascii=True)[1:-1].replace("\x7f", r"\u007f")


def _battery_id_log_number(value: object) -> float:
    """A persisted numeric value for %f logging, or NaN for malformed data."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float("nan")
    try:
        return float(value)
    except OverflowError:
        return float("nan")


def _log_battery_identification_summary(
    logger: logging.Logger, payload: dict, plant_conf: dict, k: int | None = None
) -> None:
    """
    Log the identified values and, in reported units, how they compare to config.

    k=None: N=1, wording byte-identical to master for a bare-string sensor
    config; a length-1-list config (e.g. the config UI's saved shape, see
    CONTRACT.md's SCOPE NOTE) reaches this with the same payload and produces
    the same wording either way. k=<int>: N>1, per-battery plant_conf reads
    via :func:`_batt_conf_val` and a "Battery {k} " infix, matching every
    other per-battery log line in this module (e.g. the guardrail-failure
    warning in the N>1 loop).
    """
    cap = payload.get("capacity_kwh", {})
    rte = payload.get("round_trip_efficiency", {})
    configured_cap_kwh = (
        float(_batt_conf_val(plant_conf.get("battery_nominal_energy_capacity", 0), k)) / 1000.0
    )
    configured_eta = float(_batt_conf_val(plant_conf.get("battery_charge_efficiency", 0), k))
    battery_tag = "" if k is None else f" {k}"
    logger.info(
        "Battery%s identification: capacity %.2f kWh (CI [%s, %s]) vs configured %.2f kWh; "
        "round-trip efficiency %.3f (one-way %.3f) vs configured one-way %.3f.",
        battery_tag,
        _battery_id_log_number(cap.get("value") or float("nan")),
        _battery_id_safe_log_value(cap.get("ci_low")),
        _battery_id_safe_log_value(cap.get("ci_high")),
        configured_cap_kwh,
        _battery_id_log_number(rte.get("value") or float("nan")),
        _battery_id_log_number(payload.get("eta_charge_symmetric") or float("nan")),
        configured_eta,
    )


def _log_battery_identification_recommendation(
    logger: logging.Logger, payload: dict, plant_conf: dict, k: int | None = None
) -> None:
    """
    Log a plain 'consider updating X from A to B' recommendation (suggest tier).

    k=None: N=1, log wording unchanged from master (independent of whether the
    sensor config is a bare string or a length-1 list). k=<int>: N>1,
    per-battery plant_conf reads via :func:`_batt_conf_val` and the same
    "Battery {k} " infix as :func:`_log_battery_identification_summary`.
    """
    cap = payload.get("capacity_kwh", {})
    identified_cap_kwh = cap.get("value")
    configured_cap_kwh = (
        float(_batt_conf_val(plant_conf.get("battery_nominal_energy_capacity", 0), k) or 0) / 1000.0
    )
    identified_eta = payload.get("eta_charge_symmetric")
    configured_eta = _batt_conf_val(plant_conf.get("battery_charge_efficiency"), k)
    configured_discharge_eta = _batt_conf_val(plant_conf.get("battery_discharge_efficiency"), k)
    battery_tag = "" if k is None else f" {k}"
    identified_cap_num = _battery_id_log_number(identified_cap_kwh)
    # Compare at the precision the message prints, so "no change" agrees with what is shown.
    cap_matches = (
        not np.isnan(identified_cap_num)
        and f"{configured_cap_kwh:.2f}" == f"{identified_cap_num:.2f}"
    )
    eta_matches = False
    try:
        # A boolean is not an efficiency; float(True) would read as 1.0.
        if not any(
            isinstance(v, bool) for v in (identified_eta, configured_eta, configured_discharge_eta)
        ):
            identified_rounded = round(float(identified_eta), 4)
            eta_matches = (
                round(float(configured_eta), 4) == identified_rounded
                and round(float(configured_discharge_eta), 4) == identified_rounded
            )
    except (TypeError, ValueError, OverflowError):
        pass
    # Show the discharge value too when it differs from the charge value.
    configured_eta_text = _battery_id_safe_log_value(configured_eta)
    if configured_discharge_eta is not None:
        discharge_text = _battery_id_safe_log_value(configured_discharge_eta)
        if discharge_text != configured_eta_text:
            configured_eta_text = f"{configured_eta_text} (charge) / {discharge_text} (discharge)"
    if cap_matches and eta_matches:
        logger.info(
            "Battery%s identification recommendation: no change needed, configured "
            "battery_nominal_energy_capacity (%.2f kWh) and "
            "battery_charge_efficiency / battery_discharge_efficiency (%s) "
            "already match the identified values.",
            battery_tag,
            configured_cap_kwh,
            _battery_id_safe_log_value(configured_eta),
        )
        return
    if cap_matches or eta_matches:
        # Only recommend the setting that differs; report the other as matching.
        if cap_matches:
            logger.info(
                "Battery%s identification recommendation: battery_nominal_energy_capacity "
                "(%.2f kWh) already matches the identified value; consider updating "
                "battery_charge_efficiency / battery_discharge_efficiency from %s to %s "
                "(symmetric sqrt of the identified round-trip efficiency).",
                battery_tag,
                configured_cap_kwh,
                configured_eta_text,
                _battery_id_safe_log_value(identified_eta),
            )
        else:
            logger.info(
                "Battery%s identification recommendation: consider updating "
                "battery_nominal_energy_capacity from %.2f kWh to %.2f kWh; "
                "battery_charge_efficiency / battery_discharge_efficiency (%s) already "
                "match the identified value.",
                battery_tag,
                configured_cap_kwh,
                identified_cap_num,
                _battery_id_safe_log_value(configured_eta),
            )
        return
    logger.info(
        "Battery%s identification recommendation: consider updating "
        "battery_nominal_energy_capacity from %.2f kWh to %.2f kWh, and "
        "battery_charge_efficiency / battery_discharge_efficiency from %s to %s "
        "(symmetric sqrt of the identified round-trip efficiency).",
        battery_tag,
        configured_cap_kwh,
        _battery_id_log_number(identified_cap_kwh),
        configured_eta_text,
        _battery_id_safe_log_value(identified_eta),
    )


async def _publish_battery_identification(
    rh: RetrieveHass, payload: dict, logger: logging.Logger, k: int | None = None
) -> None:
    """
    Publish the two read-only advisory sensors (suggest tier only).

    Attributes carry the confidence interval, sample counts, the last successful
    fit time, and the assumptions, so a user can judge trust from the sensor
    itself. ``fitted_at`` reflects the last SUCCESSFUL fit, never the publish time.

    k=None: N=1, exactly today's two fixed entity ids (zero new entities) -
    true for both a bare-string and a length-1-list sensor config, since
    publish only depends on ``k``, never on the sensor config itself.
    k=<int>: N>1, entity ids suffixed ``_battery<k>`` and friendly names
    suffixed ``Battery {k}``, mirroring the #1032 ``_publish_battery_data``
    per-battery convention (no separator before the digit).
    """
    cap = payload.get("capacity_kwh", {})
    rte = payload.get("round_trip_efficiency", {})
    common = {
        "fitted_at": payload.get("fitted_at"),
        "assumptions": payload.get("assumptions"),
        "n_charge_segments": payload.get("n_charge_segments"),
        "n_discharge_segments": payload.get("n_discharge_segments"),
    }
    cap_entity = (
        BATTERY_ID_CAPACITY_SENSOR if k is None else f"{BATTERY_ID_CAPACITY_SENSOR}_battery{k}"
    )
    rte_entity = BATTERY_ID_RTE_SENSOR if k is None else f"{BATTERY_ID_RTE_SENSOR}_battery{k}"
    name_suffix = "" if k is None else f" Battery {k}"
    await rh.post_scalar_sensor(
        cap_entity,
        cap.get("value"),
        {
            "friendly_name": f"Battery identified capacity{name_suffix}",
            "unit_of_measurement": "kWh",
            "device_class": "energy_storage",
            "ci_low": cap.get("ci_low"),
            "ci_high": cap.get("ci_high"),
            "method": cap.get("method"),
            "crosscheck_theil_sen_kwh": cap.get("crosscheck_theil_sen_kwh"),
            **common,
        },
    )
    await rh.post_scalar_sensor(
        rte_entity,
        rte.get("value"),
        {
            "friendly_name": f"Battery identified round-trip efficiency{name_suffix}",
            "one_way_efficiency_sqrt": payload.get("eta_charge_symmetric"),
            "ci_low": rte.get("ci_low"),
            "ci_high": rte.get("ci_high"),
            "crosscheck_energy_balance": rte.get("crosscheck_energy_balance"),
            **common,
        },
    )


async def identify_battery(
    logger: logging.Logger,
    optim_conf: dict,
    plant_conf: dict,
    retrieve_hass_conf: dict,
    rh: RetrieveHass,
    emhass_conf: dict,
    get_data_from_file: bool,
    test_df_literal: str,
) -> None:
    """
    Opt-in battery self-identification (observe/suggest). Structural twin of
    :func:`adjust_pv_forecast`: cadence-gated on a persisted artifact, retrieves
    HA history only when the estimate is stale, and NEVER raises - any failure
    logs a warning and returns, leaving the configured battery values in force.

    v1 never touches ``plant_conf``. In the ``observe`` tier it writes the
    estimate to a JSON under ``data_path`` and logs it; in the ``suggest``
    tier it additionally publishes two read-only HA sensors at N=1, or 2N of
    them (one capacity + one round-trip-efficiency sensor per battery) at
    N>1.

    At ``number_of_batteries`` > 1 each battery is identified independently
    (own config reads, own retrieval columns, own persisted entry, own
    publish): one pack can fit and publish while another still lacks enough
    cycles. See :func:`_identify_battery_impl` for the per-battery loop.

    :param logger: Logger.
    :type logger: logging.Logger
    :param optim_conf: Optimization config (holds the three feature params).
    :type optim_conf: dict
    :param plant_conf: Plant config; read-only here, used for the sanity bound
        and the "configured vs identified" comparison.
    :type plant_conf: dict
    :param retrieve_hass_conf: Retrieve config (holds sensor_power_battery and
        sensor_battery_state_of_charge - a bare entity-id string at N=1, or a
        list of ``number_of_batteries`` entity ids at N>1). At N>1,
        ``_identify_battery_impl`` temporarily mutates these two keys in place
        for the duration of the retrieval ``await`` and restores the original
        values in a ``finally``, so this dict is briefly not what the caller
        put in it if this coroutine is inspected concurrently.
    :type retrieve_hass_conf: dict
    :param rh: RetrieveHass instance.
    :type rh: RetrieveHass
    :param emhass_conf: emhass paths.
    :type emhass_conf: dict
    :param get_data_from_file: Whether history comes from a file instead of HA.
    :type get_data_from_file: bool
    :param test_df_literal: Test data filename for file mode.
    :type test_df_literal: str
    :rtype: None
    """
    # Never-raise boundary: this is an advisory side-feature and must never be
    # able to break an optimization run, so ANY unexpected error is swallowed
    # with a warning, leaving the configured battery values in force.
    try:
        await _identify_battery_impl(
            logger,
            optim_conf,
            plant_conf,
            retrieve_hass_conf,
            rh,
            emhass_conf,
            get_data_from_file,
            test_df_literal,
        )
    except Exception as e:
        # The type only: the error's text can quote Home Assistant's reply
        logger.warning(
            f"Battery identification failed unexpectedly ({error_type(e)}); "
            "keeping configured battery values."
        )
        logger.debug("Battery identification failed at:\n%s", error_frames(e))


async def _identify_battery_impl(
    logger: logging.Logger,
    optim_conf: dict,
    plant_conf: dict,
    retrieve_hass_conf: dict,
    rh: RetrieveHass,
    emhass_conf: dict,
    get_data_from_file: bool,
    test_df_literal: str,
) -> None:
    """Implementation of :func:`identify_battery`; wrapped for the never-raise guarantee."""
    num_batteries = utils.validate_num_batteries(plant_conf)

    data_path = pathlib.Path(emhass_conf["data_path"])
    json_path = data_path / "battery_identification.json"
    max_age_hours = optim_conf.get("battery_identification_model_max_age", 24)
    tier = optim_conf.get("battery_identification_trust_tier", "observe")

    if num_batteries == 1:
        # Flat v1 shape, same as master for a bare-string sensor config (a
        # length-1-list config, e.g. the config UI's saved shape, takes the
        # equivalent list-handling path further below - see CONTRACT.md's
        # SCOPE NOTE on invariant 1). In particular: the freshness gate and
        # cached publish come FIRST, exactly like base, WITHOUT ever
        # consulting sensor_power_battery/sensor_battery_state_of_charge -
        # base only read those after a successful retrieval, on the re-fit
        # path, so a cache hit must stay indifferent to whatever (even
        # malformed) shape those two keys happen to be in.
        if not is_model_outdated(
            json_path, max_age_hours, logger, label="Battery identification model"
        ):
            try:
                payload = json.loads(
                    await asyncio.to_thread(_read_battery_identification_bytes, json_path)
                )
            except (KeyError, ValueError, OSError, RecursionError) as e:
                logger.warning(
                    f"Battery identification result unreadable ({type(e).__name__}); will re-fit."
                )
                payload = None
            if isinstance(payload, dict) and payload.get("status") == "ok":
                if _battery_id_agreement_hold(payload):
                    logger.info(
                        "Battery identification: stored estimate (one-way efficiency %s) is "
                        "above %.3f and a later fit was held back by the agreement check "
                        "with none passing since, so it is not served; keeping configured "
                        "battery values, backing off until max_age.",
                        _battery_id_safe_log_value(payload.get("eta_charge_symmetric")),
                        battery_identification.SQRT_RTE_HIGH
                        - battery_identification.AGREEMENT_EDGE_MARGIN,
                    )
                    return
                if _battery_id_estimate_is_readable(payload):
                    _log_battery_identification_summary(logger, payload, plant_conf)
                    if tier == "suggest":
                        _log_battery_identification_recommendation(logger, payload, plant_conf)
                        await _publish_battery_identification(rh, payload, logger)
                    return
            attempt = _battery_identification_last_attempt(payload)
            if attempt is not None:
                # A fresh, well-formed recorded failure: back off (retry at
                # max_age cadence, per #1052) instead of re-fitting every run.
                # Logged at INFO - this is expected operation, not a problem.
                logger.info(
                    "Battery identification: recorded attempt at "
                    f"{_battery_id_safe_log_value(attempt.get('attempted_at'))} "
                    "failed guardrails (status="
                    f"{_battery_id_safe_log_value(attempt.get('status'))}); keeping configured "
                    "battery values, backing off until max_age."
                )
                return
            # Fall through to a re-fit on an unreadable, non-ok payload with
            # no (or malformed) last_attempt (also covers a v2 container left
            # over from a reverted N>1 run: it has no top-level "status", so
            # it reads as not-ok here). A malformed last_attempt must fall
            # through too, so a hand-edited or truncated file can never
            # become a permanent no-fit trap.

        # Refit path only: resolve the sensor keys now, matching where base
        # first read power_col (after a successful retrieval was decided on,
        # never on the cache-hit path above).
        resolved = _resolve_battery_sensor_lists(retrieve_hass_conf, num_batteries, logger)
        if resolved is None:
            return
        power_list, soc_list = resolved

        logger.info("Battery identification: retrieving history for a fresh fit")
        success, df, _ = await retrieve_home_assistant_data(
            "battery_id",
            get_data_from_file,
            retrieve_hass_conf,
            optim_conf,
            rh,
            emhass_conf,
            test_df_literal,
            logger,
        )
        if not success or df is None:
            logger.warning(
                "Battery identification: could not retrieve history; keeping configured battery values."
            )
            return
        power_col = power_list[0]
        soc_col = soc_list[0]
        if power_col not in df.columns or soc_col not in df.columns:
            logger.warning(
                f"Battery identification: sensors '{power_col}'/'{soc_col}' missing from retrieved "
                "history; keeping configured battery values."
            )
            return
        configured_capacity_wh = float(plant_conf.get("battery_nominal_energy_capacity", 0) or 0)
        df = apply_staleness_fill(
            df,
            power_col,
            soc_col,
            getattr(rh, "bucket_last_state", {}),
            getattr(rh, "marker_buckets", {}),
            retrieve_hass_conf.get("optimization_time_step"),
            logger,
            row_counts=getattr(rh, "bucket_row_count", {}),
        )
        result = BatteryIdentification(
            logger, time_step=retrieve_hass_conf.get("optimization_time_step")
        ).identify(df, power_col, soc_col, configured_capacity_wh)
        for msg in result.messages:
            logger.info("Battery identification: %s", msg)
        if not result.is_ok:
            # Record the failed attempt via a read-modify-write of the file: a
            # retained ok payload keeps every field and gains last_attempt; a
            # missing/unreadable/already-non-ok payload becomes a
            # failure-only payload (see
            # _record_battery_identification_failed_attempt). This DOES bump
            # the file mtime - that is now the intended mechanism: it is what
            # makes is_model_outdated (and the cache-hit branch above) back
            # off retrying for max_age_hours instead of re-fitting every run
            # (#1052).
            #
            # Read-then-write, not a single atomic transaction: a concurrent
            # writer (e.g. a dayahead call racing an MPC cron, both fitting
            # this same battery) could complete its own write in the
            # millisecond window between this read and _atomic_json_write
            # below, and get silently overwritten. Same lost-update class the
            # container writer's docstring already accepts for N>1; self-
            # heals within max_age_hours. Not worth file locking for.
            existing = _read_raw_battery_identification_json(json_path)
            existing_batteries = existing.get("batteries") if isinstance(existing, dict) else None
            if isinstance(existing_batteries, dict) and any(
                isinstance(slot, dict) and slot.get("status") == "ok"
                for slot in existing_batteries.values()
            ):
                # Foreign shape WORTH PROTECTING: a v2 (N>1) container left on
                # disk (e.g. after reverting number_of_batteries from >1 back
                # to 1) that still holds at least one retained ok slot.
                # _record_battery_identification_failed_attempt only knows
                # how to retain a flat v1 "ok" record; handing it this
                # container would fail its status=="ok" check and take the
                # "no usable prior payload" branch, silently discarding every
                # retained per-battery slot (invariant 2 violation across an
                # N-transition - a failed fit must never destroy a retained
                # ok record, not even one in the "wrong" shape). Skip the
                # write entirely and retry every run instead, exactly like
                # master's failed-fit-writes-nothing behaviour, until either a
                # successful N=1 fit overwrites the file or the leftover file
                # is deleted.
                #
                # Deliberately narrower than "any v2 container": a container
                # whose slots are ALL failure-only has nothing to protect, so
                # skipping here would just re-create the every-run re-pull
                # #1052 exists to fix, with no self-clearing path (only a
                # successful N=1 fit removes the leftover shape, and that
                # can't happen while every N=1 fit keeps failing). Proceed to
                # the normal failure write below in that case - it discards
                # the empty container and starts a fresh N=1 backoff.
                logger.info(
                    "Battery identification: existing file has the multi-battery "
                    "layout with a retained estimate; not recording the attempt, "
                    "will retry next run."
                )
                return
            new_payload = _record_battery_identification_failed_attempt(
                existing, result.status, result.messages, agreement_hold=result.agreement_hold
            )
            _atomic_json_write(json_path, new_payload)
            logger.warning(
                f"Battery identification did not pass guardrails (status={result.status}); "
                "keeping configured battery values and recording the failed attempt. Any "
                "previously stored estimate is kept."
            )
            return

        # Persist a successful estimate, atomically; this replaces the whole
        # file (including any previously recorded last_attempt), which is how
        # a success after a run of failures clears the backoff record.
        payload = result.to_dict()
        payload["fitted_at"] = datetime.now(UTC).isoformat()
        payload["trust_tier"] = tier
        payload["configured_at_fit_time"] = {
            "battery_nominal_energy_capacity": plant_conf.get("battery_nominal_energy_capacity"),
            "battery_charge_efficiency": plant_conf.get("battery_charge_efficiency"),
            "battery_discharge_efficiency": plant_conf.get("battery_discharge_efficiency"),
        }
        _atomic_json_write(json_path, payload)

        _log_battery_identification_summary(logger, payload, plant_conf)
        if tier == "suggest":
            _log_battery_identification_recommendation(logger, payload, plant_conf)
            await _publish_battery_identification(rh, payload, logger)
        return

    # N > 1: schema_version=2 container, one entry per battery. Each battery is
    # independent end to end (own freshness, own fit, own persisted entry, own
    # publish) under the one global trust tier; a v1 flat file left over from a
    # reverted N=1 run is treated as absent (re-fit every battery), never
    # partially parsed. Resolver-first here (unlike N=1): the mutation below
    # needs the resolved lists before any retrieval, and the sensor pair is
    # also an input to the per-battery freshness check.
    resolved = _resolve_battery_sensor_lists(retrieve_hass_conf, num_batteries, logger)
    if resolved is None:
        # Warning already logged by the resolver, naming the offending key.
        return
    power_list, soc_list = resolved

    container = _load_battery_identification_container(json_path, logger)
    batteries = container["batteries"]
    stale_ks = [
        k
        for k in range(num_batteries)
        if _battery_fit_is_stale(
            logger, batteries.get(str(k)), power_list[k], soc_list[k], max_age_hours, k
        )
    ]

    df = None
    if stale_ks:
        # One batched retrieval covering only the currently-stale batteries'
        # sensors, not the full lists: the per-k loop below only ever reads
        # power_list[k]/soc_list[k] for a stale k, so an already-fresh
        # battery's columns would just be fetched and never read. Restricting
        # the mutation to the stale subset means a fresh battery's sensor
        # going away (or lacking history) can never affect a stale sibling's
        # re-fit, and an unreachable sensor among the stale batteries defers
        # only those batteries, not the fresh ones (which are never part of
        # this batch). _retrieve_from_hass's append site reads
        # sensor_power_battery/sensor_battery_state_of_charge straight off
        # retrieve_hass_conf; presenting the resolved subset here - restored
        # immediately after - is the narrowest way to get the stale
        # batteries' entity ids into one var_list without threading a new
        # argument through retrieve_home_assistant_data/_retrieve_from_hass,
        # which are shared with every other set_type.
        logger.info("Battery identification: retrieving history for a fresh fit")
        stale_power = [power_list[k] for k in stale_ks]
        stale_soc = [soc_list[k] for k in stale_ks]
        original_power = retrieve_hass_conf.get("sensor_power_battery")
        original_soc = retrieve_hass_conf.get("sensor_battery_state_of_charge")
        retrieve_hass_conf["sensor_power_battery"] = stale_power
        retrieve_hass_conf["sensor_battery_state_of_charge"] = stale_soc
        try:
            success, df, _ = await retrieve_home_assistant_data(
                "battery_id",
                get_data_from_file,
                retrieve_hass_conf,
                optim_conf,
                rh,
                emhass_conf,
                test_df_literal,
                logger,
            )
        finally:
            retrieve_hass_conf["sensor_power_battery"] = original_power
            retrieve_hass_conf["sensor_battery_state_of_charge"] = original_soc
        if not success:
            df = None

    for k in range(num_batteries):
        if k not in stale_ks:
            # Not stale, per _battery_fit_is_stale - but that can now mean
            # either a fresh ok record OR a fresh, well-formed backed-off
            # last_attempt: a slot can hold a retained ok record fitted
            # against an OLD sensor pair plus a fresh last_attempt against
            # the CURRENTLY resolved pair (e.g. after a sensor-list edit
            # followed by a failed re-fit), which _battery_fit_is_stale
            # correctly treats as not-stale. Only an actual ok record for
            # THIS battery's currently resolved sensor pair is ever published
            # or summarised; a backed-off failure-only entry (or an ok record
            # whose own sensors no longer match the current pair) is logged
            # at info and skipped, never mistaken for a publishable result -
            # this is what stops the old pair's capacity ever being served as
            # the new pair's.
            entry = batteries[str(k)]
            entry_matches_current_pair = _battery_id_sensors_match(
                entry.get("sensors") if isinstance(entry, dict) else None,
                power_list[k],
                soc_list[k],
            )
            if (
                isinstance(entry, dict)
                and entry.get("status") == "ok"
                and entry_matches_current_pair
                and _battery_id_estimate_is_readable(entry)
            ):
                if _battery_id_agreement_hold(entry):
                    logger.info(
                        "Battery %d identification: stored estimate (one-way efficiency %s) is "
                        "above %.3f and a later fit was held back by the agreement check "
                        "with none passing since, so it is not served; keeping configured "
                        "battery values, backing off until max_age.",
                        k,
                        _battery_id_safe_log_value(entry.get("eta_charge_symmetric")),
                        battery_identification.SQRT_RTE_HIGH
                        - battery_identification.AGREEMENT_EDGE_MARGIN,
                    )
                    continue
                _log_battery_identification_summary(logger, entry, plant_conf, k=k)
                if tier == "suggest":
                    _log_battery_identification_recommendation(logger, entry, plant_conf, k=k)
                    await _publish_battery_identification(rh, entry, logger, k=k)
            else:
                logger.info(
                    f"Battery {k} identification: recorded attempt is backed off; "
                    "keeping configured battery values, nothing to publish."
                )
            continue
        if df is None:
            logger.warning(
                f"Battery {k} identification: could not retrieve history; "
                "keeping configured battery values."
            )
            continue
        power_col = power_list[k]
        soc_col = soc_list[k]
        if power_col not in df.columns or soc_col not in df.columns:
            logger.warning(
                f"Battery {k} identification: sensors '{power_col}'/'{soc_col}' missing from "
                "retrieved history; keeping configured battery values."
            )
            continue
        configured_capacity_wh = float(
            _batt_conf_val(plant_conf.get("battery_nominal_energy_capacity", 0), k) or 0
        )
        # Only this battery's two columns change; the shared frame stays as
        # retrieved for the other batteries.
        df_k = apply_staleness_fill(
            df,
            power_col,
            soc_col,
            getattr(rh, "bucket_last_state", {}),
            getattr(rh, "marker_buckets", {}),
            retrieve_hass_conf.get("optimization_time_step"),
            logger,
            row_counts=getattr(rh, "bucket_row_count", {}),
        )
        result = BatteryIdentification(
            logger, time_step=retrieve_hass_conf.get("optimization_time_step")
        ).identify(df_k, power_col, soc_col, configured_capacity_wh)
        for msg in result.messages:
            logger.info("Battery %d identification: %s", k, msg)
        if not result.is_ok:
            # Record the failed attempt in battery k's slot only, via the
            # same read-modify-write container helper the success path uses
            # below (_write_battery_identification_container): an entry with
            # status == "ok" keeps every field and gains last_attempt (with
            # "sensors" recording the pair this attempt was against - unlike
            # N=1, see _record_battery_identification_failed_attempt);
            # otherwise the slot becomes a failure-only payload with no
            # slot-level "status", mirroring the N=1 shape. No other
            # battery's entry is touched.
            #
            # Read-then-write, not a single atomic transaction: same narrow,
            # self-healing lost-update window as the N=1 failure write and
            # the container writer's own documented concurrency note (a
            # concurrent successful write for this exact battery landing
            # inside this window could be overwritten; corrects itself within
            # max_age_hours). Not worth file locking for.
            #
            # Read the RAW file first (bypassing the v2-container loader,
            # which would silently normalise a foreign shape to an empty
            # container): a flat v1 payload left on disk (e.g. after raising
            # number_of_batteries from 1 to >1) must not be discarded by a
            # FAILURE the way the success path's existing treat-v1-as-absent
            # normalisation already discards it on success (invariant 1,
            # unchanged) - a failed fit destroying a retained ok record
            # would violate invariant 2, even across an N-transition.
            raw_existing = _read_raw_battery_identification_json(json_path)
            if (
                isinstance(raw_existing, dict)
                and "status" in raw_existing
                and "batteries" not in raw_existing
            ):
                logger.info(
                    f"Battery {k} identification: existing file has the single-battery "
                    "layout; not recording the attempt, will retry next run."
                )
                continue
            prior = _load_battery_identification_container(
                json_path, logger, warn_unreadable=False
            )["batteries"].get(str(k))
            failed_entry = _record_battery_identification_failed_attempt(
                prior,
                result.status,
                result.messages,
                sensors={"power": power_col, "soc": soc_col},
                agreement_hold=result.agreement_hold,
            )
            _write_battery_identification_container(json_path, logger, k, failed_entry)
            logger.warning(
                f"Battery {k} identification did not pass guardrails (status={result.status}); "
                "keeping configured battery values and recording the failed attempt. Any "
                "previously stored estimate is kept."
            )
            continue

        # Persist a successful estimate for battery k, read-modify-write,
        # atomic; this replaces battery k's whole slot (including any
        # previously recorded last_attempt), which is how a success after a
        # run of failures clears the backoff record. A failed fit for battery
        # k (above) never touches battery k's (or any other battery's)
        # previously stored entry. "sensors" binds this entry to the exact
        # pair it was fitted from, so a later run that edits or reorders the
        # lists can never serve it as a stale-free cache hit for the wrong
        # sensor pair (see _battery_fit_is_stale).
        new_entry = result.to_dict()
        new_entry["fitted_at"] = datetime.now(UTC).isoformat()
        new_entry["trust_tier"] = tier
        new_entry["sensors"] = {"power": power_col, "soc": soc_col}
        new_entry["configured_at_fit_time"] = {
            "battery_nominal_energy_capacity": _batt_conf_val(
                plant_conf.get("battery_nominal_energy_capacity"), k
            ),
            "battery_charge_efficiency": _batt_conf_val(
                plant_conf.get("battery_charge_efficiency"), k
            ),
            "battery_discharge_efficiency": _batt_conf_val(
                plant_conf.get("battery_discharge_efficiency"), k
            ),
        }
        _write_battery_identification_container(json_path, logger, k, new_entry)

        _log_battery_identification_summary(logger, new_entry, plant_conf, k=k)
        if tier == "suggest":
            _log_battery_identification_recommendation(logger, new_entry, plant_conf, k=k)
            await _publish_battery_identification(rh, new_entry, logger, k=k)


async def _prepare_perfect_optim(ctx: SetupContext):
    """Helper to prepare data for perfect optimization."""
    success, df_input_data, days_list = await retrieve_home_assistant_data(
        "perfect-optim",
        ctx.get_data_from_file,
        ctx.retrieve_hass_conf,
        ctx.optim_conf,
        ctx.rh,
        ctx.emhass_conf,
        test_df_literal,
        ctx.logger,
    )
    if not success:
        return None
    return {
        "df_input_data": df_input_data,
        "days_list": days_list,
    }


async def _get_dayahead_pv_forecast(ctx: SetupContext):
    """Helper to retrieve and optionally adjust PV forecast.

    Returns ``(p_pv_forecast, df_weather, p_pv_plants)``; ``p_pv_plants`` is the per-plant
    split of the final aggregate, or None (see ``Forecast.get_pv_plant_split``).
    """
    # Check if we should calculate PV forecast
    if not (
        ctx.optim_conf["set_use_pv"]
        or ctx.optim_conf.get("weather_forecast_method", None) == "list"
    ):
        return pd.Series(0, index=ctx.fcst.forecast_dates), None, None
    # Get weather forecast
    df_weather = await ctx.fcst.get_weather_forecast(
        method=ctx.optim_conf["weather_forecast_method"]
    )
    # None: e.g. a rejected runtime PV forecast (#1135) - fail, don't crash.
    if df_weather is None or (isinstance(df_weather, bool) and not df_weather):
        return None, None, None
    p_pv_forecast = ctx.fcst.get_power_from_weather(df_weather)
    # Adjust PV forecast if needed
    if ctx.optim_conf["set_use_adjusted_pv"]:
        p_pv_forecast = await adjust_pv_forecast(
            ctx.logger,
            ctx.fcst,
            p_pv_forecast,
            ctx.get_data_from_file,
            ctx.retrieve_hass_conf,
            ctx.optim_conf,
            ctx.rh,
            ctx.emhass_conf,
            test_df_literal,
        )
    # After the adjustment (also when it failed and returned the raw series, or was off), so the
    # plants add up to the aggregate the optimization uses.
    return p_pv_forecast, df_weather, ctx.fcst.get_pv_plant_split(p_pv_forecast)


def _apply_df_freq_horizon(
    df: pd.DataFrame, retrieve_hass_conf: dict, prediction_horizon: int | None
) -> pd.DataFrame:
    """Helper to apply frequency adjustment and prediction horizon slicing."""
    # Handle Frequency
    if retrieve_hass_conf.get("optimization_time_step"):
        step = retrieve_hass_conf["optimization_time_step"]
        if not isinstance(step, pd._libs.tslibs.timedeltas.Timedelta):
            step = pd.to_timedelta(step, "minute")
        df = df[~df.index.duplicated(keep="last")]
        df = df.asfreq(step)
    else:
        df = utils.set_df_index_freq(df)
    # Handle Prediction Horizon
    if prediction_horizon:
        # Slice the dataframe up to the horizon
        df = copy.deepcopy(df)[df.index[0] : df.index[min(prediction_horizon, len(df)) - 1]]
    return df


async def _prepare_dayahead_optim(ctx: SetupContext, stage_times: dict | None = None):
    """Helper to prepare data for day-ahead optimization.

    :param stage_times: Optional dict to record per-stage elapsed times (seconds).
    :type stage_times: dict, optional
    """
    if stage_times is None:
        stage_times = {}
    # Get PV Forecast
    with stage_timer(stage_times, "pv_forecast", ctx.logger):
        p_pv_forecast, df_weather, p_pv_plants = await _get_dayahead_pv_forecast(ctx)
    if p_pv_forecast is None:
        return None
    # Get Load Forecast
    with stage_timer(stage_times, "load_forecast", ctx.logger):
        p_load_forecast = await ctx.fcst.get_load_forecast(
            days_min_load_forecast=ctx.optim_conf["delta_forecast_daily"].days,
            method=ctx.optim_conf["load_forecast_method"],
        )
    if isinstance(p_load_forecast, bool) and not p_load_forecast:
        ctx.logger.error("Unable to get load forecast.")
        return None
    # Build Input DataFrame
    df_input_data_dayahead = pd.DataFrame(
        np.transpose(np.vstack([p_pv_forecast.values, p_load_forecast.values])),
        index=p_pv_forecast.index,
        columns=["p_pv_forecast", "p_load_forecast"],
    )
    # Apply Frequency and Prediction Horizon
    # Use explicitly passed horizon, avoiding JSON re-parsing
    prediction_horizon = ctx.params["passed_data"].get("prediction_horizon")
    df_input_data_dayahead = _apply_df_freq_horizon(
        df_input_data_dayahead, ctx.retrieve_hass_conf, prediction_horizon
    )
    return {
        "df_input_data_dayahead": df_input_data_dayahead,
        "df_weather": df_weather,
        "p_pv_forecast": p_pv_forecast,
        "p_pv_plants": p_pv_plants,
        "pv_plant_inverters": ctx.fcst.get_pv_plant_inverters(),
        "p_load_forecast": p_load_forecast,
    }


async def _get_naive_mpc_history(ctx: SetupContext):
    """Helper to retrieve historical data for Naive MPC."""
    # Check if we need to skip historical data retrieval
    is_list_forecast = ctx.optim_conf.get("load_forecast_method") == "list"
    is_list_weather = ctx.optim_conf.get("weather_forecast_method") == "list"
    no_pv = not ctx.optim_conf["set_use_pv"]

    if (is_list_forecast and is_list_weather) or (is_list_forecast and no_pv):
        return True, None, None, False  # success, df, days_list, set_mix_forecast
    # Retrieve data from Home Assistant
    success, df_input_data, days_list = await retrieve_home_assistant_data(
        "naive-mpc-optim",
        ctx.get_data_from_file,
        ctx.retrieve_hass_conf,
        ctx.optim_conf,
        ctx.rh,
        ctx.emhass_conf,
        test_df_literal,
        ctx.logger,
    )
    return success, df_input_data, days_list, True


async def _get_naive_mpc_pv_forecast(ctx: SetupContext, set_mix_forecast, df_input_data):
    """Helper to generate PV forecast for Naive MPC.

    Returns ``(p_pv_forecast, df_weather, p_pv_plants)``; ``p_pv_plants`` is the per-plant
    split of the final aggregate, or None (see ``Forecast.get_pv_plant_split``).
    """
    # If PV is disabled and no weather list, return zero series
    if not (
        ctx.optim_conf["set_use_pv"] or ctx.optim_conf.get("weather_forecast_method") == "list"
    ):
        return pd.Series(0, index=ctx.fcst.forecast_dates), None, None
    # Get weather forecast
    df_weather = await ctx.fcst.get_weather_forecast(
        method=ctx.optim_conf["weather_forecast_method"]
    )
    # None: e.g. a rejected runtime PV forecast (#1135) - fail, don't crash.
    if df_weather is None or (isinstance(df_weather, bool) and not df_weather):
        return None, None, None
    # Calculate PV power
    p_pv_forecast = ctx.fcst.get_power_from_weather(
        df_weather, set_mix_forecast=set_mix_forecast, df_now=df_input_data
    )
    # Adjust PV forecast if needed
    if ctx.optim_conf["set_use_adjusted_pv"]:
        p_pv_forecast = await adjust_pv_forecast(
            ctx.logger,
            ctx.fcst,
            p_pv_forecast,
            ctx.get_data_from_file,
            ctx.retrieve_hass_conf,
            ctx.optim_conf,
            ctx.rh,
            ctx.emhass_conf,
            test_df_literal,
        )
    # After the adjustment (also when it failed and returned the raw series, or was off), so the
    # plants add up to the aggregate the optimization uses.
    return p_pv_forecast, df_weather, ctx.fcst.get_pv_plant_split(p_pv_forecast)


async def _prepare_naive_mpc_optim(ctx: SetupContext, stage_times: dict | None = None):
    """Helper to prepare data for Naive MPC optimization.

    :param stage_times: Optional dict to record per-stage elapsed times (seconds).
    :type stage_times: dict, optional
    """
    if stage_times is None:
        stage_times = {}
    # Retrieve Historical Data
    success, df_input_data, days_list, set_mix_forecast = await _get_naive_mpc_history(ctx)
    if not success:
        return None
    # Get PV Forecast
    with stage_timer(stage_times, "pv_forecast", ctx.logger):
        p_pv_forecast, df_weather, p_pv_plants = await _get_naive_mpc_pv_forecast(
            ctx, set_mix_forecast, df_input_data
        )
    if p_pv_forecast is None:
        return None
    # Get Load Forecast
    with stage_timer(stage_times, "load_forecast", ctx.logger):
        p_load_forecast = await ctx.fcst.get_load_forecast(
            days_min_load_forecast=ctx.optim_conf["delta_forecast_daily"].days,
            method=ctx.optim_conf["load_forecast_method"],
            set_mix_forecast=set_mix_forecast,
            df_now=df_input_data,
        )
    if isinstance(p_load_forecast, bool) and not p_load_forecast:
        return None
    # Build and Format Input DataFrame
    df_input_data_dayahead = pd.concat([p_pv_forecast, p_load_forecast], axis=1)
    df_input_data_dayahead.columns = ["p_pv_forecast", "p_load_forecast"]
    # Reuse freq/horizon helper
    prediction_horizon = ctx.params["passed_data"].get("prediction_horizon")
    df_input_data_dayahead = _apply_df_freq_horizon(
        df_input_data_dayahead, ctx.retrieve_hass_conf, prediction_horizon
    )
    return {
        "df_input_data": df_input_data,
        "days_list": days_list,
        "df_input_data_dayahead": df_input_data_dayahead,
        "df_weather": df_weather,
        "p_pv_forecast": p_pv_forecast,
        "p_pv_plants": p_pv_plants,
        "pv_plant_inverters": ctx.fcst.get_pv_plant_inverters(),
        "p_load_forecast": p_load_forecast,
    }


async def _prepare_ml_fit_predict(ctx: SetupContext):
    """Helper to prepare data for ML fit/predict/tune."""
    days_to_retrieve = ctx.params["passed_data"]["historic_days_to_retrieve"]
    model_type = ctx.params["passed_data"]["model_type"]
    var_model = ctx.params["passed_data"]["var_model"]
    if ctx.get_data_from_file:
        filename = model_type + ".pkl"
        filename_path = utils.data_file_path(ctx.emhass_conf["data_path"], filename)
        df_input_data, _, _, _ = await state_files.load_history(ctx.emhass_conf, filename_path.name)
        df_input_data = df_input_data[df_input_data.index[-1] - pd.offsets.Day(days_to_retrieve) :]
        return {"df_input_data": df_input_data}
    else:
        days_list = utils.get_days_list(days_to_retrieve)
        var_list = [var_model]
        if not await ctx.rh.get_data(days_list, var_list):
            return None
        ctx.rh.prepare_data(
            var_model,
            load_negative=ctx.retrieve_hass_conf.get("load_negative", False),
            set_zero_min=ctx.retrieve_hass_conf.get("set_zero_min", True),
            var_replace_zero=ctx.retrieve_hass_conf.get("sensor_replace_zero", []),
            var_interp=ctx.retrieve_hass_conf.get("sensor_linear_interp", []),
            skip_renaming=True,
        )
        return {"df_input_data": ctx.rh.df_final.copy()}


def _read_regressor_csv(emhass_conf: dict, csv_file: str, logger: logging.Logger):
    """The regressor's CSV file from the data folder, as a DataFrame, or None (logged).

    In a shared layout (state_files) it is read by name without following a link, and
    a .csv file EMHASS wrote itself (export-influxdb-to-csv) is found in the private
    folder when the data folder has none of that name."""
    folder = state_files.input_dir(emhass_conf)
    path = folder / utils.data_file_path(folder, csv_file).name
    own = pathlib.Path(emhass_conf["data_path"]) / path.name
    try:
        if state_files.input_file_exists(emhass_conf, path):
            return pd.read_csv(state_files.input_source(emhass_conf, path), parse_dates=True)
        if state_files.shared_layout(emhass_conf) and own.suffix.lower() == ".csv":
            content = state_files.read_regular_file(own, nofollow=True)
            return pd.read_csv(io.BytesIO(content), parse_dates=True)
    except FileNotFoundError:
        pass
    except state_files.NotARegularFile as exc:
        logger.error("The CSV file %s was not read: %s", csv_file, exc)
        return None
    logger.error(f"The CSV file {csv_file} was not found in path: {folder}")
    return None


def _prepare_regressor_fit(ctx: SetupContext):
    """Helper to prepare data for Regressor fit/predict."""
    csv_file = ctx.params["passed_data"].get("csv_file", None)
    if not csv_file:
        ctx.logger.error("csv_file is required for regressor actions but was not provided.")
        return None
    df_input_data = _read_regressor_csv(ctx.emhass_conf, csv_file, ctx.logger)
    if df_input_data is None:
        return None
    # Validate columns
    required_columns = []
    if "features" in ctx.params["passed_data"]:
        required_columns.extend(ctx.params["passed_data"]["features"])
    if "target" in ctx.params["passed_data"]:
        required_columns.append(ctx.params["passed_data"]["target"])
    if "timestamp" in ctx.params["passed_data"]:
        required_columns.append(ctx.params["passed_data"]["timestamp"])
    if not set(required_columns).issubset(df_input_data.columns):
        ctx.logger.error(
            f"The csv file does not contain the required columns: {', '.join(required_columns)}"
        )
        return None
    return {"df_input_data": df_input_data}


def _apply_cached_opt_runtime_updates(
    opt: "Optimization",
    input_data_dict: dict,
    logger: logging.Logger,
) -> None:
    """Update runtime references and CVXPY parameters on a cached Optimization object.

    Must be called under opt._solve_lock to ensure atomic setup and solve across
    concurrent requests.
    """
    fcst = input_data_dict.get("fcst")
    optim_conf = input_data_dict.get("optim_conf", {})
    plant_conf = input_data_dict.get("plant_conf", {})
    opt.logger = logger
    if fcst is not None:
        opt.var_load_cost = fcst.var_load_cost
        opt.var_prod_price = fcst.var_prod_price
    opt.plant_conf = plant_conf
    opt.optim_conf = optim_conf
    # The time zone is not part of the cache key: a run in another zone (a request's
    # time_zone) reuses the problem, and its own zone is used for it
    time_zone = (input_data_dict.get("retrieve_hass_conf") or {}).get("time_zone")
    if time_zone is not None:
        opt.time_zone = time_zone
    opt.update_thermal_start_temps(optim_conf)
    opt.update_battery_power_limits(plant_conf)
    runtime_solver_opts = [
        "lp_solver_timeout",
        "lp_solver_mip_rel_gap",
        "num_threads",
    ]
    for key in runtime_solver_opts:
        if key in optim_conf:
            opt.optim_conf[key] = optim_conf[key]


# The errors a value of the wrong type or shape in the run's settings raises while the
# run is set up; answered with SETTINGS_REFUSED (a 400), not a 500
_SHAPE_ERRORS = (ValueError, TypeError, KeyError, AttributeError, IndexError)
# Errors of that kind with their own answer
_OWN_ANSWER_ERRORS = (utils.SocFractionError, utils.InverterConfigError, utils.BatteryConfigError)
# The package's own directory: the last frame of an error in it is the one logged
_EMHASS_DIR = pathlib.Path(__file__).resolve().parent
SETTINGS_REFUSED = (
    "The run's settings could not be used: a value has the wrong type or shape; see the log"
)


def error_place(exc: BaseException) -> str:
    """The text ``" at <file>:<line>"`` for the last place in EMHASS ``exc`` passed (the
    last frame of its traceback when none is in EMHASS), or "" when it has no traceback."""
    where = traceback.extract_tb(exc.__traceback__)
    ours = [frame for frame in where if _EMHASS_DIR in pathlib.Path(frame.filename).parents]
    frame = (ours or where)[-1] if where else None
    return f" at {pathlib.Path(frame.filename).name}:{frame.lineno}" if frame else ""


def _settings_refused(exc: BaseException, logger: logging.Logger) -> utils.RuntimeParamError:
    """The fixed RuntimeParamError for ``exc``. The error line names its type and the
    last place in EMHASS it passed, never its text: that can quote the value, and the dry
    run returns the warnings and errors it logs. The text of a utils.SettingsError, which
    names settings and counts only, is logged as it is. The whole error, with its
    traceback, is logged at DEBUG level, which the dry run does not return."""
    place = error_place(exc)
    if isinstance(exc, utils.SettingsError):
        logger.error("The run's settings could not be used (%s%s): %s", "SettingsError", place, exc)
    else:
        logger.error("The run's settings could not be used (%s%s)", type(exc).__name__, place)
    logger.debug("The run's settings could not be used, the error in full:", exc_info=exc)
    return utils.RuntimeParamError(SETTINGS_REFUSED)


def _built(logger: logging.Logger, build, *args, **kwargs):
    """``build(*args, **kwargs)``: the run's Forecast, its Optimization or the cache
    lookup that hashes its settings. A value of the wrong type or shape they meet is
    answered as treat_runtimeparams answers it (_settings_refused)."""
    try:
        return build(*args, **kwargs)
    except (utils.RuntimeParamError, *_OWN_ANSWER_ERRORS):
        raise
    except _SHAPE_ERRORS as exc:
        raise _settings_refused(exc, logger) from None


async def set_input_data_dict(
    emhass_conf: dict,
    costfun: str,
    params: str,
    runtimeparams: str,
    set_type: str,
    logger: logging.Logger,
    get_data_from_file: bool | None = False,
    dry_run: bool = False,
) -> dict:
    """
    Set up some of the data needed for the different actions.

    :param emhass_conf: Dictionary containing the needed emhass paths
    :type emhass_conf: dict
    :param costfun: The type of cost function to use for optimization problem
    :type costfun: str
    :param params: Configuration parameters passed from data/options.json
    :type params: str
    :param runtimeparams: Runtime optimization parameters passed as a dictionary
    :type runtimeparams: str
    :param set_type: Set the type of setup based on following type of optimization
    :type set_type: str
    :param logger: The passed logger object
    :type logger: logging object
    :param get_data_from_file: Use data from saved CSV file (useful for debug)
    :type get_data_from_file: bool, optional
    :param dry_run: Prepare a dry run: it reads every cache, model and file as
        a live run does and writes none, and it leaves the OptimizationCache
        untouched. Set only by the dry-run URL.
    :type dry_run: bool, optional
    :return: A dictionnary with multiple data used by the action functions
    :rtype: dict

    """
    # Close the Home Assistant session when setting up fails, by an exception
    # or by answering False: the caller closes it only after a success.
    opened: list[RetrieveHass] = []
    try:
        input_data_dict = await _set_input_data_dict(
            emhass_conf,
            costfun,
            params,
            runtimeparams,
            set_type,
            logger,
            get_data_from_file,
            dry_run,
            opened,
        )
    except state_files.InputFileRefused:
        # a link, FIFO, folder, oversized or unreadable input file in a shared data
        # folder: the action stops with a fixed text, as for any other setup failure
        logger.error(state_files.INPUT_REFUSED_TEXT)
        input_data_dict = False
    except BaseException:
        for rh in opened:
            await rh.close()
        raise
    if not input_data_dict:
        for rh in opened:
            await rh.close()
    return input_data_dict


async def _set_input_data_dict(
    emhass_conf: dict,
    costfun: str,
    params: str,
    runtimeparams: str,
    set_type: str,
    logger: logging.Logger,
    get_data_from_file: bool | None,
    dry_run: bool,
    opened: list,
) -> dict | bool:
    """set_input_data_dict's work. Each RetrieveHass it creates goes in ``opened``."""
    stage_times = {}
    logger.info("Setting up needed data")
    # Parse Parameters
    if (params is not None) and (params != "null"):
        if isinstance(params, str):
            params = dict(orjson.loads(params))
    else:
        params = {}
    retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params, logger)
    if type(retrieve_hass_conf) is bool:
        return False
    try:
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams,
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
    except (utils.SocFractionError, utils.InverterConfigError, utils.BatteryConfigError):
        # The fraction-vs-percentage, inverter and battery count errors are already
        # logged. Stop before the solver.
        return False
    except utils.RuntimeParamError:
        raise
    except _SHAPE_ERRORS as exc:
        # A value of the wrong type or shape (a def_load_config entry that is not an
        # object, a soc_init that is not a number, a forecast mapping with a key that is
        # not a time...) fails deep in the parsing: a 400 with a fixed text, not a 500.
        raise _settings_refused(exc, logger) from None
    log_runtime_banner(logger, optim_conf=optim_conf)
    if isinstance(params, str):
        params = dict(orjson.loads(params))
    # Initialize Core Objects
    rh = RetrieveHass(
        retrieve_hass_conf["hass_url"],
        retrieve_hass_conf["long_lived_token"],
        retrieve_hass_conf["optimization_time_step"],
        retrieve_hass_conf["time_zone"],
        params,
        emhass_conf,
        logger,
        get_data_from_file=get_data_from_file,
    )
    opened.append(rh)
    # Retrieve HA config
    if get_data_from_file:
        _, _, _, rh.ha_config = await state_files.load_history(emhass_conf, test_df_literal)
    elif not await rh.get_ha_config():
        return False
    if isinstance(params, dict):
        params_str = orjson.dumps(params).decode("utf-8")
        params = utils.update_params_with_ha_config(params_str, rh.ha_config)
    else:
        params = utils.update_params_with_ha_config(params, rh.ha_config)
    if isinstance(params, str):
        params = dict(orjson.loads(params))
    # Before the Forecast is built: it copies params, and reads the flag to
    # leave the weather caches and the adjusted-PV model as they are.
    if dry_run:
        params.setdefault("passed_data", {})["dry_run"] = True
    costfun = optim_conf.get("costfun", costfun)
    # Two-tier guard:
    #   - actions_without_fcst_or_opt: read saved results only; build neither.
    #   - actions_skip_optim_cache: need a Forecast object but no Optimization.
    #     Keeping these out of the OptimizationCache path stops them poisoning
    #     the cache key with config-default values that a subsequent
    #     naive-mpc-optim call would then miss against.
    actions_without_fcst_or_opt = ["publish-data", "export-influxdb-to-csv"]
    actions_skip_optim_cache = [
        "forecast-model-fit",
        "forecast-model-predict",
        "forecast-model-tune",
        "forecast-calibration",
        "pv-horizon-refit",
    ]
    if set_type in actions_without_fcst_or_opt:
        fcst = None
        opt = None
        # No Forecast consumes the captured start, so do not carry it along.
        (params.get("passed_data") or {}).pop("forecast_start", None)
        logger.debug(f"Skipping Optimization creation for action: {set_type}")
    else:
        if optim_conf.get("pv_horizon_learning_enabled", False):
            # A missing/never-refit profile means _apply_pv_horizon_mask
            # (forecast.py) silently no-ops - see pv-horizon-refit's own
            # docstring (refit_pv_horizon_model).
            horizon_state = await load_json_blob(
                emhass_conf, "pv_horizon_profile.json", logger, default=None
            )
            plant_conf["pv_horizon_profile"] = (horizon_state or {}).get("profile")
            plant_conf["pv_horizon_partial_transmittance"] = (horizon_state or {}).get(
                "profile_partial_transmittance"
            )
            plant_conf["pv_horizon_sun_path_envelope"] = (horizon_state or {}).get(
                "sun_path_envelope"
            )
            plant_conf["pv_horizon_diffuse_transmission_factor"] = (horizon_state or {}).get(
                "diffuse_transmission_factor"
            )
        if set_type not in actions_skip_optim_cache:
            await _resolve_load_profiles(
                rh, optim_conf, params.get("optim_conf", {}), retrieve_hass_conf, params, logger
            )
        fcst = _built(
            logger,
            Forecast,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params,
            emhass_conf,
            logger,
            get_data_from_file=get_data_from_file,
        )
        # load_cost_forecast_method/production_price_forecast_method ==
        # "sensor_chain": resolve the live dynamic-price chain here (this
        # function is already async and fcst.forecast_dates is now known,
        # unlike inside get_load_cost_forecast/get_prod_price_forecast,
        # which are sync and have ~40 existing sync call sites across the
        # test suite) and hand it to those two methods as if it had been
        # pushed as a plain "list" runtimeparam - reusing their existing,
        # already-tested length-validation/alignment logic unchanged.
        needs_buy_sensor_chain = optim_conf.get("load_cost_forecast_method") == "sensor_chain"
        needs_sell_sensor_chain = (
            optim_conf.get("production_price_forecast_method") == "sensor_chain"
        )
        if needs_buy_sensor_chain or needs_sell_sensor_chain:
            raw_prices = await _resolve_dynamic_price_sensor_chain(rh, fcst, optim_conf, logger)
            if raw_prices is None:
                return False
            if needs_buy_sensor_chain:
                markup = float(optim_conf.get("dynamic_price_buy_markup", 0.0) or 0.0)
                vat = float(optim_conf.get("dynamic_price_buy_vat_factor", 1.0) or 1.0)
                fcst.params["passed_data"]["load_cost_forecast"] = _apply_dynamic_price_markup(
                    raw_prices, markup, vat
                )
                optim_conf["load_cost_forecast_method"] = "list"
            if needs_sell_sensor_chain:
                markup = float(optim_conf.get("dynamic_price_sell_markup", 0.0) or 0.0)
                vat = float(optim_conf.get("dynamic_price_sell_vat_factor", 1.0) or 1.0)
                fcst.params["passed_data"]["prod_price_forecast"] = _apply_dynamic_price_markup(
                    raw_prices, -markup, vat
                )
                optim_conf["production_price_forecast_method"] = "list"
        if set_type in actions_skip_optim_cache:
            opt = None
            logger.debug(f"Skipping OptimizationCache for action: {set_type}")
        elif dry_run:
            # A dry run must leave the live problem exactly as it was, so it
            # builds its own and never touches the cache. Reading it would hand
            # the dry run the live object to reconfigure and solve - the next
            # live solve would then warm-start from, and carry thermal state
            # from, the dry run - and storing would evict the live problem.
            # The price is a cold start for the dry run, nothing else.
            opt = _built(
                logger,
                Optimization,
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                fcst.var_load_cost,
                fcst.var_prod_price,
                costfun,
                emhass_conf,
                logger,
                num_timesteps=len(fcst.forecast_dates),
            )
        else:
            # Try to get cached Optimization object for warm-starting
            _num_ts = len(fcst.forecast_dates)
            # Shared thermal tanks bake ALL forecast-dependent state
            # (start_temperature, heating demand, COP arrays, thermal losses,
            # min/max temperatures) into the problem as plain constants in
            # _add_shared_thermal_tank_constraints. The warm-start cache reuses a
            # built problem (self.prob) and the cache-hit refresh path only
            # updates thermal_config / thermal_battery CVXPY Parameters, never
            # shared tanks. Reusing it would therefore re-solve every MPC tick
            # against the FIRST tick's tank temperature and forecast, silently
            # discarding the MPC feedback signal (issue #970). Build fresh each
            # run when shared tanks are present so the live tank state and
            # forecast are honored. (A future optimization could parameterize
            # these like thermal_battery to restore warm-starting.)
            shortened_step = params["passed_data"].get("first_time_step_effective_time") is not None
            use_optim_cache = not optim_conf.get("shared_thermal_tanks") and not shortened_step
            opt = (
                _built(
                    logger,
                    OptimizationCache.get,
                    optim_conf,
                    plant_conf,
                    costfun,
                    retrieve_hass_conf,
                    logger,
                    _num_ts,
                )
                if use_optim_cache
                else None
            )
            if opt is None:
                # Cache miss (or cache bypassed) - create new Optimization object
                if shortened_step:
                    logger.debug("OptimizationCache bypassed for shortened first timestep")
                elif not use_optim_cache:
                    logger.debug(
                        "OptimizationCache bypassed: shared_thermal_tanks present; "
                        "rebuilding so MPC tank-temperature feedback is honored (#970)"
                    )
                opt = _built(
                    logger,
                    Optimization,
                    retrieve_hass_conf,
                    optim_conf,
                    plant_conf,
                    fcst.var_load_cost,
                    fcst.var_prod_price,
                    costfun,
                    emhass_conf,
                    logger,
                    num_timesteps=_num_ts,
                )
                # Store in cache for future warm-starts (not for shared tanks)
                if use_optim_cache:
                    OptimizationCache.put(
                        opt, optim_conf, plant_conf, costfun, retrieve_hass_conf, logger, _num_ts
                    )
            else:
                # Cache hit - serialize updates under _solve_lock to prevent mutating
                # shared instance while a concurrent optimization solve is running.
                lock = getattr(opt, "_solve_lock", None)
                if lock is not None:
                    with lock:
                        _apply_cached_opt_runtime_updates(
                            opt,
                            {
                                "fcst": fcst,
                                "optim_conf": optim_conf,
                                "plant_conf": plant_conf,
                                "retrieve_hass_conf": retrieve_hass_conf,
                            },
                            logger,
                        )
                else:
                    _apply_cached_opt_runtime_updates(
                        opt,
                        {
                            "fcst": fcst,
                            "optim_conf": optim_conf,
                            "plant_conf": plant_conf,
                            "retrieve_hass_conf": retrieve_hass_conf,
                        },
                        logger,
                    )
        if opt is not None:
            # Under _solve_lock, as the cache-hit updates above: a cached
            # optimizer may be solving for another request.
            lock = getattr(opt, "_solve_lock", None)
            with lock if lock is not None else contextlib.nullcontext():
                # A coordinator backend asks remote solvers to run their part of a
                # live plan only: a dry run has no effect anywhere
                opt.fed_dry_run = bool((params.get("passed_data") or {}).get("dry_run", False))
                # The remote solvers' tokens as configured now: a cached problem keeps
                # the retrieve_hass_conf it was built with, which a rotated token
                # leaves stale.
                if (
                    "remote_tokens" in retrieve_hass_conf
                    or "remote_tokens" in opt.retrieve_hass_conf
                ):
                    opt.retrieve_hass_conf["remote_tokens"] = dict(
                        retrieve_hass_conf.get("remote_tokens") or {}
                    )
    # Create SetupContext
    ctx = SetupContext(
        retrieve_hass_conf=retrieve_hass_conf,
        optim_conf=optim_conf,
        plant_conf=plant_conf,
        emhass_conf=emhass_conf,
        params=params,
        logger=logger,
        get_data_from_file=get_data_from_file,
        rh=rh,
        fcst=fcst,
    )
    # Initialize Default Return Data
    data_results = {
        "df_input_data": None,
        "df_input_data_dayahead": None,
        "df_weather": None,
        "p_pv_forecast": None,
        "p_pv_plants": None,
        "pv_plant_inverters": None,
        "p_load_forecast": None,
        "days_list": None,
    }
    # Delegate to Helpers based on set_type
    result = None
    if set_type == "dayahead-optim":
        # Dayahead uses granular per-stage timing inside _prepare_dayahead_optim;
        # no coarse outer wrap here to avoid double-counting.
        result = await _prepare_dayahead_optim(ctx, stage_times=stage_times)
    elif set_type == "perfect-optim":
        # Perfect uses historical HA data; no input_data stage timing —
        # price_prep / optim_solve / publish are timed inside perfect_forecast_optim.
        result = await _prepare_perfect_optim(ctx)
    elif set_type == "naive-mpc-optim":
        # Naive MPC uses granular per-stage timing inside _prepare_naive_mpc_optim;
        # no coarse outer wrap here to avoid double-counting.
        result = await _prepare_naive_mpc_optim(ctx, stage_times=stage_times)
    elif set_type in ["forecast-model-fit", "forecast-model-predict", "forecast-model-tune"]:
        result = await _prepare_ml_fit_predict(ctx)
    elif set_type == "forecast-calibration":
        # The calibration action retrieves its own (longer) history window inside
        # forecast_calibration(); no ML-prep here.
        result = {}
    elif set_type == "regressor-model-fit":
        result = _prepare_regressor_fit(ctx)
    elif set_type == "regressor-model-predict":
        if get_data_from_file:
            result = _prepare_regressor_fit(ctx)
        else:
            result = {}
    elif set_type == "publish-data" or set_type == "export-influxdb-to-csv":
        result = {}
    else:
        logger.error(f"The passed action set_type parameter '{set_type}' is not valid")
        result = {}
    if result is None:
        return False
    # Opt-in battery self-identification (observe/suggest). Runs alongside the
    # optimization prep for the two live optim actions; never affects the
    # optimizer in v1. Cadence-gated and never raises, so it cannot break an
    # optimization run. Not on a dry run: it saves its estimate, restarts its
    # cadence, and publishes to Home Assistant.
    if (
        not dry_run
        and set_type in ("dayahead-optim", "naive-mpc-optim")
        and optim_conf.get("set_use_battery", False)
        and optim_conf.get("set_use_battery_identification", False)
    ):
        await identify_battery(
            logger,
            optim_conf,
            plant_conf,
            retrieve_hass_conf,
            rh,
            emhass_conf,
            get_data_from_file,
            test_df_literal,
        )
    data_results.update(result)
    # Build Final Dictionary
    input_data_dict = {
        "emhass_conf": emhass_conf,
        "retrieve_hass_conf": retrieve_hass_conf,
        "optim_conf": optim_conf,
        "plant_conf": plant_conf,
        "rh": rh,
        "opt": opt,
        "fcst": fcst,
        "costfun": costfun,
        "params": params,
        "stage_times": stage_times,
        **data_results,
    }
    return input_data_dict


async def weather_forecast_cache(
    emhass_conf: dict, params: str, runtimeparams: str, logger: logging.Logger
) -> bool:
    """
    Perform a call to get forecast function, intend to save results to cache.

    :param emhass_conf: Dictionary containing the needed emhass paths
    :type emhass_conf: dict
    :param params: Configuration parameters passed from data/options.json
    :type params: str
    :param runtimeparams: Runtime optimization parameters passed as a dictionary
    :type runtimeparams: str
    :param logger: The passed logger object
    :type logger: logging object
    :return: A bool for function completion
    :rtype: bool

    """
    # Parsing yaml
    retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params, logger)
    # Treat runtimeparams
    (
        params,
        retrieve_hass_conf,
        optim_conf,
        plant_conf,
    ) = await utils.treat_runtimeparams(
        runtimeparams,
        params,
        retrieve_hass_conf,
        optim_conf,
        plant_conf,
        "forecast",
        logger,
        emhass_conf,
    )
    # csv reads the caller's file on every run, so there is nothing to cache. The cache action
    # doubles the horizon, which a correctly sized file would not cover.
    if optim_conf["weather_forecast_method"] == "csv":
        logger.info("weather_forecast_method 'csv' is not cached: nothing to do")
        return True
    # Make sure weather_forecast_cache is true
    if (params is not None) and (params != "null"):
        params = orjson.loads(params)
    else:
        params = {}
    params["passed_data"]["weather_forecast_cache"] = True
    params = orjson.dumps(params).decode("utf-8")
    # Create Forecast object
    fcst = Forecast(retrieve_hass_conf, optim_conf, plant_conf, params, emhass_conf, logger)
    result = await fcst.get_weather_forecast(optim_conf["weather_forecast_method"])
    if result is None or (isinstance(result, bool) and not result):
        return False

    return True


def _log_optimization_summary(input_data_dict: dict, logger: logging.Logger) -> None:
    """Emit the one-line optimization summary (total elapsed + top stage).

    Reads per-stage timings recorded by the orchestrators in ``input_data_dict["stage_times"]``.
    No-op if no stages were recorded.
    """
    stage_times = input_data_dict.get("stage_times", {})
    if not stage_times:
        return
    total = sum(stage_times.values())
    top_name, top_s = max(stage_times.items(), key=lambda x: x[1])
    pct = int(100 * top_s / total) if total > 0 else 0
    logger.info(f"Optimization completed in {total:.1f}s (top: {top_name}={top_s:.1f}s, {pct}%)")


async def perfect_forecast_optim(
    input_data_dict: dict,
    logger: logging.Logger,
    save_data_to_file: bool | None = True,
    debug: bool | None = False,
) -> pd.DataFrame:
    """
    Perform a call to the perfect forecast optimization routine.

    :param input_data_dict:  A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging object
    :param save_data_to_file: Save optimization results to CSV file
    :type save_data_to_file: bool, optional
    :param debug: A debug option useful for unittests
    :type debug: bool, optional
    :return: The output data of the optimization
    :rtype: pd.DataFrame

    """
    _t0 = _time.monotonic()
    logger.info("Performing perfect forecast optimization")
    # Load cost and prod price forecast
    with stage_timer(input_data_dict["stage_times"], "price_prep", logger):
        df_input_data = input_data_dict["fcst"].get_load_cost_forecast(
            input_data_dict["df_input_data"],
            method=input_data_dict["fcst"].optim_conf["load_cost_forecast_method"],
            list_and_perfect=True,
        )
        if isinstance(df_input_data, bool) and not df_input_data:
            return False
        df_input_data = input_data_dict["fcst"].get_prod_price_forecast(
            df_input_data,
            method=input_data_dict["fcst"].optim_conf["production_price_forecast_method"],
            list_and_perfect=True,
        )
    if isinstance(df_input_data, bool) and not df_input_data:
        return False
    with stage_timer(input_data_dict["stage_times"], "optim_solve", logger):
        opt = input_data_dict["opt"]
        lock = getattr(opt, "_solve_lock", None)
        if lock is not None:
            with lock:
                _apply_cached_opt_runtime_updates(opt, input_data_dict, logger)
                opt_res = opt.perform_perfect_forecast_optim(
                    df_input_data, input_data_dict["days_list"]
                )
        else:
            opt_res = opt.perform_perfect_forecast_optim(
                df_input_data, input_data_dict["days_list"]
            )
    # Save CSV file for analysis
    if save_data_to_file:
        filename = "opt_res_perfect_optim_" + input_data_dict["costfun"] + ".csv"
    else:  # Just save the latest optimization results
        filename = default_csv_filename
    if not debug:
        _write_results(input_data_dict, opt_res, filename)

    # Record last_run/plan BEFORE the (slower, network-dependent) HA publish
    # step below - a caller whose own HTTP timeout is tighter than a long
    # solve + publish can drop the connection and cancel this coroutine
    # partway through; recording first means last_run/the plan are never
    # lost to that, whatever happens to the publish afterward.
    _log_optimization_summary(input_data_dict, logger)
    _record_optim_snapshot(input_data_dict, last_run.ACTION_PERFECT_OPTIM, opt_res, _t0, logger)
    await _record_ui_snapshot(opt_res, input_data_dict, last_run.ACTION_PERFECT_OPTIM, logger)

    if not isinstance(input_data_dict["params"], dict):
        params = orjson.loads(input_data_dict["params"])
    else:
        params = input_data_dict["params"]

    # if continual_publish, save perfect results to data_path/entities json
    if _saves_entities(input_data_dict, params):
        with stage_timer(input_data_dict["stage_times"], "publish", logger):
            # Trigger the publish function, save entity data and not post to HA
            await publish_data(input_data_dict, logger, entity_save=True, dont_post=True)

    return opt_res


def prepare_forecast_and_weather_data(
    input_data_dict: dict,
    logger: logging.Logger,
    warn_on_resolution: bool = False,
) -> pd.DataFrame | bool:
    """
    Prepare forecast data with load costs, production prices, outdoor temperature, and GHI.

    This helper function eliminates duplication between dayahead_forecast_optim and naive_mpc_optim.

    :param input_data_dict: Dictionary with forecast and input data
    :type input_data_dict: dict
    :param logger: Logger object
    :type logger: logging.Logger
    :param warn_on_resolution: Whether to warn about GHI resolution mismatch
    :type warn_on_resolution: bool
    :return: Prepared DataFrame or False on error
    :rtype: pd.DataFrame | bool
    """
    # Get load cost forecast
    df_input_data_dayahead = input_data_dict["fcst"].get_load_cost_forecast(
        input_data_dict["df_input_data_dayahead"],
        method=input_data_dict["fcst"].optim_conf["load_cost_forecast_method"],
    )
    if isinstance(df_input_data_dayahead, bool) and not df_input_data_dayahead:
        return False

    # Get production price forecast
    df_input_data_dayahead = input_data_dict["fcst"].get_prod_price_forecast(
        df_input_data_dayahead,
        method=input_data_dict["fcst"].optim_conf["production_price_forecast_method"],
    )
    if isinstance(df_input_data_dayahead, bool) and not df_input_data_dayahead:
        return False

    # Add outdoor temperature if provided
    passed_outdoor_temp = input_data_dict["params"]["passed_data"].get(
        "outdoor_temperature_forecast"
    )
    # Absence and rejection are different contracts. A genuinely omitted
    # runtime temperature may use the existing weather-temperature fallback;
    # a supplied value rejected by #1135 must fail closed.
    if passed_outdoor_temp is None and input_data_dict["params"]["passed_data"].get(
        "_outdoor_temperature_forecast_rejected", False
    ):
        logger.error(
            "outdoor_temperature_forecast was supplied but rejected; "
            "not falling back to the weather forecast temperature."
        )
        return False

    if passed_outdoor_temp is not None:
        forecast_len = len(df_input_data_dayahead)

        # If the passed forecast is shorter than the horizon, pad it with the last value to prevent Pandas crashes
        if len(passed_outdoor_temp) < forecast_len:
            logger.warning(
                "Passed outdoor_temperature_forecast length (%s) "
                "is shorter than the prediction horizon (%s). Padding with the last value.",
                len(passed_outdoor_temp),
                forecast_len,
            )
            last_val = passed_outdoor_temp[-1] if len(passed_outdoor_temp) > 0 else 15.0
            passed_outdoor_temp = passed_outdoor_temp + [last_val] * (
                forecast_len - len(passed_outdoor_temp)
            )

        # If it's longer (e.g. 48h data for 13h horizon), slice it securely
        df_input_data_dayahead["outdoor_temperature_forecast"] = passed_outdoor_temp[:forecast_len]

    # Auto-fallback to temp_air from Open-Meteo weather forecast
    elif (
        input_data_dict["df_weather"] is not None
        and "temp_air" in input_data_dict["df_weather"].columns
    ):
        dayahead_index = df_input_data_dayahead.index
        weather_series = input_data_dict["df_weather"]["temp_air"].copy()

        # Handle Timezone Mismatches
        # If optimization is naive but weather is aware -> Strip weather TZ
        if dayahead_index.tz is None and weather_series.index.tz is not None:
            weather_series.index = weather_series.index.tz_localize(None)
        # If optimization is aware but weather is naive -> Localize weather
        elif dayahead_index.tz is not None and weather_series.index.tz is None:
            weather_series.index = weather_series.index.tz_localize(dayahead_index.tz)
        # If both are aware -> Convert weather to optimization TZ
        elif dayahead_index.tz is not None and weather_series.index.tz is not None:
            weather_series.index = weather_series.index.tz_convert(dayahead_index.tz)

        # Robust Reindexing (The fix for "Found 48 NaNs")
        # method='nearest' snaps 10:00:15 to 10:00:00
        # tolerance='1h' prevents filling data from too far away
        df_input_data_dayahead["outdoor_temperature_forecast"] = weather_series.reindex(
            dayahead_index, method="nearest", tolerance=pd.Timedelta("1h")
        )

        # Final safety fill (forward/backward) for any remaining gaps
        if df_input_data_dayahead["outdoor_temperature_forecast"].isnull().any():
            df_input_data_dayahead["outdoor_temperature_forecast"] = (
                df_input_data_dayahead["outdoor_temperature_forecast"].ffill().bfill()
            )

    # Merge GHI (Global Horizontal Irradiance) from weather forecast if available
    if input_data_dict["df_weather"] is not None and "ghi" in input_data_dict["df_weather"].columns:
        dayahead_index = df_input_data_dayahead.index
        ghi_series = input_data_dict["df_weather"]["ghi"].copy()

        # Handle Timezone Mismatches (Same as above)
        if dayahead_index.tz is None and ghi_series.index.tz is not None:
            ghi_series.index = ghi_series.index.tz_localize(None)
        elif dayahead_index.tz is not None and ghi_series.index.tz is None:
            ghi_series.index = ghi_series.index.tz_localize(dayahead_index.tz)
        elif dayahead_index.tz is not None and ghi_series.index.tz is not None:
            ghi_series.index = ghi_series.index.tz_convert(dayahead_index.tz)

        # Check time resolution if requested
        if (
            warn_on_resolution
            and len(input_data_dict["df_weather"].index) > 1
            and len(dayahead_index) > 1
        ):
            weather_index = input_data_dict["df_weather"].index
            weather_freq = (weather_index[1] - weather_index[0]).total_seconds()
            dayahead_freq = (dayahead_index[1] - dayahead_index[0]).total_seconds()
            if weather_freq > 2 * dayahead_freq:
                logger.warning(
                    "Weather data time resolution (%.0fs) is much coarser than dayahead index (%.0fs). "
                    "Step changes in GHI may occur.",
                    weather_freq,
                    dayahead_freq,
                )

        # Robust Reindexing
        df_input_data_dayahead["ghi"] = ghi_series.reindex(
            dayahead_index, method="nearest", tolerance=pd.Timedelta("1h")
        )

        # Final safety fill
        if df_input_data_dayahead["ghi"].isnull().any():
            df_input_data_dayahead["ghi"] = df_input_data_dayahead["ghi"].ffill().bfill()

        logger.debug(
            "Merged GHI data into optimization input: mean=%.1f W/m², max=%.1f W/m²",
            df_input_data_dayahead["ghi"].mean(),
            df_input_data_dayahead["ghi"].max(),
        )

    # Per-phase load/PV columns for the additive phase-balance safety
    # constraint (see optimization.py::_add_phase_balance_constraints). This is
    # a ratio-based split of the ALREADY-computed aggregate p_load_forecast/
    # p_pv_forecast columns above by each phase's historical share
    # (utils.compute_phase_power_shares), not a separate per-phase forecast
    # pipeline - the tuned aggregate forecast itself is untouched. Only
    # computed when number_of_phases > 1 - a pure no-op otherwise, matching
    # every other single-phase deployment's byte-identical behavior.
    retrieve_hass_conf = input_data_dict.get("retrieve_hass_conf", {}) or {}
    plant_conf = input_data_dict.get("plant_conf", {}) or {}
    n_phases = int(plant_conf.get("number_of_phases", 1) or 1)
    if n_phases > 1:
        phase_labels = [f"L{i + 1}" for i in range(n_phases)]
        df_history = input_data_dict.get("df_input_data")
        load_phase_sensors = retrieve_hass_conf.get("sensor_power_load_phase", []) or []
        pv_phase_sensors = retrieve_hass_conf.get("sensor_power_photovoltaics_phase", []) or []

        load_share = None
        if len(load_phase_sensors) == n_phases:
            load_share = utils.compute_phase_power_shares(df_history, load_phase_sensors, logger)
        elif any(load_phase_sensors):
            logger.warning(
                "sensor_power_load_phase has %d entries but number_of_phases=%d - "
                "ignoring it (provide exactly %d entity ids, one per phase).",
                len(load_phase_sensors),
                n_phases,
                n_phases,
            )
        if load_share is None:
            logger.warning(
                "Phase balancing is on (number_of_phases=%d) but no usable per-phase "
                "load sensors are configured - the per-phase safety constraint will "
                "only cover phase-assigned deferrable loads/battery, not your "
                "uncontrolled household base load; fuse-overload protection is not "
                "guaranteed.",
                n_phases,
            )

        pv_share = None
        if len(pv_phase_sensors) == n_phases:
            pv_share = utils.compute_phase_power_shares(df_history, pv_phase_sensors, logger)
        elif any(pv_phase_sensors):
            logger.warning(
                "sensor_power_photovoltaics_phase has %d entries but "
                "number_of_phases=%d - ignoring it (provide exactly %d entity ids, "
                "one per phase).",
                len(pv_phase_sensors),
                n_phases,
                n_phases,
            )
        if pv_share is None:
            # PV, unlike the uncontrolled load, has a reasonable default: one
            # central inverter usually balances its own AC output across its
            # legs by hardware design.
            pv_share = [1.0 / n_phases] * n_phases

        for i, label in enumerate(phase_labels):
            df_input_data_dayahead[f"p_load_phase_{label}"] = (
                (load_share[i] if load_share is not None else 0.0)
                * df_input_data_dayahead["p_load_forecast"]
            )
            df_input_data_dayahead[f"p_pv_phase_{label}"] = (
                pv_share[i] * df_input_data_dayahead["p_pv_forecast"]
            )

    return df_input_data_dayahead


_ARX_MODEL_SENSOR_COLUMN_MAP = {
    "heatpump_power_sensor": "electric_power",
    "heatpump_gas_meter_sensor": "gas_consumption",
    "heatpump_duty_sensor": "heatpump_duty",
    "heatpump_flow_temp_sensor": "supply_temp",
    "heatpump_outdoor_temp_sensor": "outdoor_temp",
    "heatpump_weather_wind_speed_sensor": "wind_speed",
    "heatpump_weather_dni_sensor": "dni",
    "heatpump_weather_dhi_sensor": "dhi",
}
_ARX_MODEL_REQUIRED_SENSORS = ("heatpump_power_sensor", "heatpump_duty_sensor")
_ARX_MODEL_MIN_ROWS = 500  # same rationale as the hybrid-heatpump-model/RC refits
# Coarse noise floor for undeclared-pair candidate-coupling suggestions (see
# refit_arx_model's candidate-probe pass) - well under a typical real
# conductance (the shipped test/example values sit in the 0.05-0.6 kW/K
# range) but high enough to filter out near-zero fit noise. A coarse
# heuristic, not a statistical significance test - candidates are always
# informational suggestions for a human to sanity-check, never auto-applied.
_CANDIDATE_COUPLING_MIN_KW_PER_K = 0.02


def _resolve_room_temp_entity_map(optim_conf: dict, retrieve_hass_conf: dict) -> dict[str, str]:
    """room name -> its heatpump_room_temp_sensors entity_id, for every room
    with both a non-empty name and a configured sensor (unnamed/unsensored
    rooms are simply absent from the result, not an error)."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_sensors = retrieve_hass_conf.get("heatpump_room_temp_sensors", []) or []
    entity_map: dict[str, str] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        entity_id = str(room_sensors[i]).strip() if i < len(room_sensors) else ""
        if name and entity_id:
            entity_map[name] = entity_id
    return entity_map


def _resolve_room_temp_entity_lists(
    optim_conf: dict, retrieve_hass_conf: dict
) -> dict[str, list[str]]:
    """room name -> its heatpump_room_temp_sensors candidates, in the order
    to try them, for every room with a non-empty name and at least one
    configured sensor. A room's entry is a comma-separated list of
    entity_ids - the same syntax heatpump_room_temp_sensors' own
    description already documents for "multiple sensors in one room", and
    the same convention _resolve_room_opening_entity_lists already uses for
    a different field - but read here as an ordered fallback chain (tried
    one at a time, not averaged): useful when one sensor's integration is
    occasionally flaky (e.g. two bridges sharing one heat pump's own bus)
    but another entity for the same room is reachable through an
    independent path (e.g. an MQTT-published one). Read only by
    _resolve_live_room_start_temperatures; the plain dict[str, str] version
    (_resolve_room_temp_entity_map) is unchanged for its other, single-
    entity callers."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_sensors = retrieve_hass_conf.get("heatpump_room_temp_sensors", []) or []
    entity_lists: dict[str, list[str]] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        raw = str(room_sensors[i]).strip() if i < len(room_sensors) else ""
        candidates = [c.strip() for c in raw.split(",") if c.strip()]
        if name and candidates:
            entity_lists[name] = candidates
    return entity_lists


def _parse_dynamic_price_sensor_attrs(
    attrs: dict,
) -> tuple[pd.DatetimeIndex, np.ndarray] | tuple[None, None]:
    """One HA price sensor's own attributes -> (UTC timestamps, raw prices),
    auto-detected from which attributes are present - the three integrations
    dynamic_price_sensor_chain supports today:
      - "prices": [{"time": iso, "price": float}, ...] (entso-e style)
      - "raw_today"/"raw_tomorrow": [{"start": iso, "value": float}, ...]
        (Nord Pool style)
      - "s" + "t": s[0] = start epoch (seconds), t = a flat array at a fixed
        900-second step (epex_price_prediction style)
    (None, None) if the payload matches none of them (sensor not yet ready,
    wrong entity, or an integration this chain does not support)."""
    prices = attrs.get("prices")
    if prices:
        ts = pd.DatetimeIndex(pd.to_datetime([p["time"] for p in prices], utc=True))
        vals = np.array([float(p["price"]) for p in prices])
        return ts, vals
    raw = (attrs.get("raw_today") or []) + (attrs.get("raw_tomorrow") or [])
    if raw:
        ts = pd.DatetimeIndex(pd.to_datetime([p["start"] for p in raw], utc=True))
        vals = np.array([float(p["value"]) for p in raw])
        return ts, vals
    s_list, t_list = attrs.get("s"), attrs.get("t")
    if s_list and t_list:
        start_epoch = pd.Timestamp(int(s_list[0]), unit="s", tz="UTC")
        ts = pd.DatetimeIndex(
            start_epoch + pd.to_timedelta(np.arange(len(t_list)) * 900, unit="s")
        )
        vals = np.array([float(v) for v in t_list])
        return ts, vals
    return None, None


async def _resolve_dynamic_price_sensor_chain(
    rh: RetrieveHass, fcst, optim_conf: dict, logger: logging.Logger
) -> list[float] | None:
    """Combined raw market-price series for dynamic_price_sensor_chain, one
    value per fcst.forecast_dates step - the same waterfall the user's own
    emhass_push_price_forecast/emhass_push_mpc_forecast HA scripts already
    compute and push manually via runtimeparams every day, reimplemented
    here so load_cost_forecast_method/production_price_forecast_method ==
    "sensor_chain" gets the same real dynamic price automatically, including
    from the add-on's own manual-test page (which never goes through those
    scripts). dynamic_price_sensor_chain is a comma-separated, priority-
    ordered list of entity_ids (same convention as
    heatpump_room_temp_sensors/_resolve_room_temp_entity_lists): each is read
    via its live current state+attributes (_parse_dynamic_price_sensor_attrs
    detects its schema), and contributes a contiguous *count* of its own
    points to extend whatever the earlier entities in the chain did not
    already cover - not a per-point timestamp merge. This assumes entso-e/
    Nord Pool points are already one optimization_time_step apart (true for
    both integrations' current 15-minute settlement-period data, and the
    same assumption the existing HA scripts already make).

    :return: Exactly len(fcst.forecast_dates) raw prices (before markup/VAT -
        see _apply_dynamic_price_markup), or None if the chain's combined
        coverage falls short (logged as an error, same posture as any other
        invalid/short forecast input - the cycle fails before the solver).
    """
    entity_chain = [
        e.strip()
        for e in str(optim_conf.get("dynamic_price_sensor_chain") or "").split(",")
        if e.strip()
    ]
    horizon_steps = len(fcst.forecast_dates)
    if not entity_chain:
        logger.error(
            "load_cost_forecast_method/production_price_forecast_method 'sensor_chain' "
            "needs dynamic_price_sensor_chain set to at least one entity_id."
        )
        return None
    step = fcst.freq
    start_ts = fcst.forecast_dates[0]
    values: list[float] = []
    for entity_id in entity_chain:
        if len(values) >= horizon_steps:
            break
        payload = await rh.get_entity_state_and_attributes(entity_id)
        if payload is None:
            logger.warning("dynamic_price_sensor_chain: '%s' is unavailable, skipping", entity_id)
            continue
        tier_ts, tier_vals = _parse_dynamic_price_sensor_attrs(payload.get("attributes") or {})
        if tier_ts is None or len(tier_ts) == 0:
            logger.warning(
                "dynamic_price_sensor_chain: '%s' has none of the supported price "
                "attributes (prices / raw_today+raw_tomorrow / s+t), skipping",
                entity_id,
            )
            continue
        cutoff = (start_ts + len(values) * step).tz_convert("UTC")
        start_idx = int(tier_ts.searchsorted(cutoff))
        needed = horizon_steps - len(values)
        values.extend(float(v) for v in tier_vals[start_idx : start_idx + needed])
    if len(values) < horizon_steps:
        logger.error(
            "dynamic_price_sensor_chain covered only %d of the %d required steps across "
            "%s - add an earlier-coverage sensor or extend the chain.",
            len(values),
            horizon_steps,
            entity_chain,
        )
        return None
    return values[:horizon_steps]


def _apply_dynamic_price_markup(
    raw_prices: list[float], markup: float, vat_factor: float
) -> list[float]:
    """(raw + markup) * vat_factor per step - the buy side's formula with
    markup >= 0 added (import fees/taxes), or the sell side's with markup
    passed negated (a deduction before VAT) - mirrors the exact arithmetic
    the user's own emhass_push_price_forecast/emhass_push_mpc_forecast
    scripts already apply (inkoopvergoeding+energiebelasting added for buy,
    verkoopkosten subtracted for sell, both then multiplied by btw)."""
    return [round((p + markup) * vat_factor, 5) for p in raw_prices]


def _resolve_room_blind_entity_map(optim_conf: dict, retrieve_hass_conf: dict) -> dict[str, str]:
    """room name -> its heatpump_room_blind_sensors entity_id, for every room
    with both a non-empty name and a configured blind sensor. Direct sibling
    of _resolve_room_temp_entity_map."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_blind_sensors = retrieve_hass_conf.get("heatpump_room_blind_sensors", []) or []
    entity_map: dict[str, str] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        entity_id = str(room_blind_sensors[i]).strip() if i < len(room_blind_sensors) else ""
        if name and entity_id:
            entity_map[name] = entity_id
    return entity_map


def _resolve_room_window_entity_map(optim_conf: dict, retrieve_hass_conf: dict) -> dict[str, str]:
    """room name -> its heatpump_room_window_sensors entity_id, for every room
    with both a non-empty name and a configured window sensor."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_window_sensors = retrieve_hass_conf.get("heatpump_room_window_sensors", []) or []
    entity_map: dict[str, str] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        entity_id = str(room_window_sensors[i]).strip() if i < len(room_window_sensors) else ""
        if name and entity_id:
            entity_map[name] = entity_id
    return entity_map


def _resolve_room_door_entity_map(optim_conf: dict, retrieve_hass_conf: dict) -> dict[str, str]:
    """room name -> its heatpump_room_door_sensors entity_id, for every room
    with both a non-empty name and a configured door sensor."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_door_sensors = retrieve_hass_conf.get("heatpump_room_door_sensors", []) or []
    entity_map: dict[str, str] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        entity_id = str(room_door_sensors[i]).strip() if i < len(room_door_sensors) else ""
        if name and entity_id:
            entity_map[name] = entity_id
    return entity_map


def _resolve_room_door_entity_map_2(optim_conf: dict, retrieve_hass_conf: dict) -> dict[str, str]:
    """room name -> its heatpump_room_door_sensors_2 entity_id (a SECOND
    door-like opening slot, e.g. a sliding patio door alongside the room's
    primary door sensor). Direct sibling of _resolve_room_door_entity_map."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_door2_sensors = retrieve_hass_conf.get("heatpump_room_door_sensors_2", []) or []
    entity_map: dict[str, str] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        entity_id = str(room_door2_sensors[i]).strip() if i < len(room_door2_sensors) else ""
        if name and entity_id:
            entity_map[name] = entity_id
    return entity_map


def _resolve_room_opening_entity_lists(optim_conf: dict, retrieve_hass_conf: dict) -> dict[str, list[str]]:
    """room name -> ordered, de-duplicated list of this room's opening
    (door/window/any binary "is this open" sensor) entity_ids, of
    ARBITRARY length - the dynamic replacement for the 3 fixed,
    hand-numbered slots below (heatpump_room_door_sensors/_2/
    heatpump_room_window_sensors). heatpump_room_opening_sensors (one
    comma-separated string per room, same convention
    heatpump_room_coupled_neighbors already uses - see
    _parse_room_neighbor_map) wins outright when non-empty for a room;
    otherwise falls back to concatenating the 3 legacy fields, in that
    order, so a never-migrated room's entities[0] is still its old
    primary door sensor. Physics doesn't distinguish door vs. window -
    each opening gets its own independently-learned coefficient
    regardless (see thermal_mass_physics.OpeningChannel /
    _build_room_opening_channel_schema)."""
    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_opening_sensors = retrieve_hass_conf.get("heatpump_room_opening_sensors", []) or []
    door_map = _resolve_room_door_entity_map(optim_conf, retrieve_hass_conf)
    door2_map = _resolve_room_door_entity_map_2(optim_conf, retrieve_hass_conf)
    window_map = _resolve_room_window_entity_map(optim_conf, retrieve_hass_conf)
    entity_lists: dict[str, list[str]] = {}
    for i, name in enumerate(room_names):
        name = str(name).strip()
        if not name:
            continue
        raw = str(room_opening_sensors[i]).strip() if i < len(room_opening_sensors) else ""
        entities: list[str] = []
        if raw:
            for part in raw.split(","):
                part = part.strip()
                if part and part not in entities:
                    entities.append(part)
        else:
            for legacy_map in (door_map, door2_map, window_map):
                entity_id = legacy_map.get(name)
                if entity_id and entity_id not in entities:
                    entities.append(entity_id)
        if entities:
            entity_lists[name] = entities
    return entity_lists


def _parse_room_neighbor_map(optim_conf: dict) -> dict[str, list[str]]:
    """Translate heatpump_room_coupled_neighbors (per-room, comma-separated
    0-based indices into heatpump_room_names) into a room-NAME-keyed
    neighbor map, since ArxModel/arx_model operate on room names, not
    optimization.py's absolute def_load_config indices."""
    room_names = [str(n).strip() for n in (optim_conf.get("heatpump_room_names", []) or [])]
    raw_neighbors = optim_conf.get("heatpump_room_coupled_neighbors", []) or []
    neighbor_map: dict[str, list[str]] = {}
    for i, name in enumerate(room_names):
        if not name:
            continue
        raw = raw_neighbors[i] if i < len(raw_neighbors) else ""
        neighbors: list[str] = []
        for part in str(raw or "").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                j = int(part)
            except ValueError:
                continue
            if 0 <= j < len(room_names) and j != i and room_names[j]:
                neighbors.append(room_names[j])
        neighbor_map[name] = neighbors
    return neighbor_map


async def _fill_missing_weather_from_open_meteo(
    df_raw: pd.DataFrame,
    retrieve_hass_conf: dict,
    days_list: pd.date_range,
    weather_columns: set[str],
    fcst: Forecast,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Fill outdoor_temp/wind_speed/wind_bearing/ghi/dni/dhi for a refit's
    df_raw from Open-Meteo's Historical Weather API.

    Controlled by heatpump_weather_use_own_sensors (default True): when True,
    only columns missing entirely (sensor unconfigured) or with gaps (partial
    HA/InfluxDB history) are filled - a fully-covered sensor column is left
    untouched. When False, every column in weather_columns is replaced
    wholesale from Open-Meteo regardless of what sensors are configured.

    A failed Open-Meteo fetch is logged and swallowed - the refit continues
    with whatever df_raw already had, never crashes the refit over this.
    """
    use_own = retrieve_hass_conf.get("heatpump_weather_use_own_sensors", True)
    needed = {
        c
        for c in weather_columns
        if not use_own or c not in df_raw.columns or df_raw[c].isna().any()
    }
    if not needed:
        return df_raw
    try:
        om_df = await fcst.get_historical_weather_from_open_meteo(days_list, list(needed))
    except Exception:
        logger.warning(
            "Could not fetch Open-Meteo historical weather to fill %s - continuing "
            "with whatever data is already available for this refit.",
            sorted(needed),
            exc_info=True,
        )
        return df_raw
    om_df = om_df.reindex(df_raw.index, method="nearest", tolerance=fcst.freq)
    for col in needed:
        if col not in om_df.columns:
            continue
        if use_own and col in df_raw.columns:
            # Own-sensors mode: only fill actual gaps, never overwrite a real reading.
            df_raw[col] = df_raw[col].fillna(om_df[col])
        else:
            df_raw[col] = om_df[col]
    return df_raw


_REFIT_SENSOR_COLUMN_MAP = {
    "heatpump_power_sensor": "electric_power",
    "heatpump_gas_meter_sensor": "gas_consumption",
    "heatpump_duty_sensor": "heatpump_duty",
    "heatpump_flow_temp_sensor": "supply_temp",
    "heatpump_outdoor_temp_sensor": "outdoor_temp",
    "heatpump_weather_wind_speed_sensor": "wind_speed",
    "heatpump_weather_wind_direction_sensor": "wind_bearing",
    "heatpump_weather_ghi_sensor": "ghi",
    "heatpump_weather_dni_sensor": "dni",
    "heatpump_weather_dhi_sensor": "dhi",
}
_REFIT_MIN_ROWS = 500  # a handful of days at 15-30min resolution - below this, don't even try
_MIN_COOCCURRENCE_ROWS = 20  # ~10h of real overlap at a 30-min step - enough
# rows for least_squares to identify a genuinely free, weakly-regularized
# coefficient from real signal, not noise.


def _slugify_entity_id(entity_id: str) -> str:
    """A stable, OpeningChannel-param-name-safe slug for an HA entity_id -
    used for both this room's "opening_raw::<slug>" df column names and
    the dynamic channel's own param_name (see
    _build_room_opening_channel_schema). HA entity_ids are otherwise
    already alphanumeric/underscore (domain.object_id) - only "." needs
    handling."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(entity_id)).strip("_") or "unknown"


def _build_room_opening_channel_schema(
    df_room: pd.DataFrame, entity_ids: list[str], slug_by_entity: dict[str, str], logger: logging.Logger
) -> list:
    """This room's dynamically-sized RC-model opening channels (see
    thermal_mass_physics.OpeningChannel) - the piece that lets a room
    gain another opening sensor with zero code changes.

    entity_ids[0] is EXCLUDED from main-effect channels - it keeps using
    the fixed, always-present door_open_extra_loss_per_h core param (see
    _run_rc_model_refit's own "door_open" column assignment).
    entity_ids[1:] each get their own opening_main_channel. EVERY pair
    among ALL of entity_ids (including pairs with entity_ids[0]) gets an
    opening_interaction_channel ONLY if the fit window shows the two raw
    columns simultaneously open in at least _MIN_COOCCURRENCE_ROWS rows -
    a pair that never co-occurs has no real signal to fit an interaction
    coefficient from, so skipping it entirely (rather than fitting a
    permanently near-zero, regularized-toward-0 free parameter) keeps
    the search space from growing needlessly with room size.

    A room with 0 or 1 configured entities always returns [].
    """
    from emhass.thermal.thermal_mass_physics import (
        opening_interaction_channel,
        opening_main_channel,
    )

    if len(entity_ids) < 2:
        return []

    channels = [opening_main_channel(entity_id, slug_by_entity[entity_id]) for entity_id in entity_ids[1:]]

    for idx_a in range(len(entity_ids)):
        for idx_b in range(idx_a + 1, len(entity_ids)):
            entity_a, entity_b = entity_ids[idx_a], entity_ids[idx_b]
            col_a = f"opening_raw::{slug_by_entity[entity_a]}"
            col_b = f"opening_raw::{slug_by_entity[entity_b]}"
            if col_a not in df_room.columns or col_b not in df_room.columns:
                continue
            sig_a = pd.to_numeric(df_room[col_a], errors="coerce").fillna(0.0) >= 0.5
            sig_b = pd.to_numeric(df_room[col_b], errors="coerce").fillna(0.0) >= 0.5
            n_cooccur = int((sig_a & sig_b).sum())
            if n_cooccur < _MIN_COOCCURRENCE_ROWS:
                logger.debug(
                    "rc-model-refit: opening pair %s/%s only co-occurs in %d row(s) "
                    "(need >= %d) - no interaction channel this round.",
                    slug_by_entity[entity_a],
                    slug_by_entity[entity_b],
                    n_cooccur,
                    _MIN_COOCCURRENCE_ROWS,
                )
                continue
            channels.append(
                opening_interaction_channel(entity_a, slug_by_entity[entity_a], entity_b, slug_by_entity[entity_b])
            )
    return channels


def _build_room_coupling_channel_schema(
    df_room: pd.DataFrame, room_neighbor_names: list[str], neighbor_slug_by_name: dict[str, str]
) -> list:
    """This room's dynamically-sized RC-model coupling channels (see
    thermal_mass_physics.coupling_channel) - one per declared neighbor
    (heatpump_room_coupled_neighbors, resolved via
    _parse_room_neighbor_map) that actually got a "coupling_raw::<slug>"
    column assigned in _run_rc_model_refit's per-room loop (i.e. had real
    retrieved temperature data this round - a declared neighbor with no
    data is silently absent here, already logged as a warning at the
    assignment site).

    Unlike _build_room_opening_channel_schema's interaction channels, no
    co-occurrence gating is needed: a neighbor's temperature is a
    continuous signal, always "available" in the sense that matters here
    (never sparse on/off like a door sensor), so every neighbor with a
    resolved column gets its own channel unconditionally.
    """
    from emhass.thermal.thermal_mass_physics import coupling_channel

    return [
        coupling_channel(name, neighbor_slug_by_name[name])
        for name in room_neighbor_names
        if f"coupling_raw::{neighbor_slug_by_name[name]}" in df_room.columns
    ]


def _rc_coupling_kw_per_k(coupling_per_h: float, thermal_mass_kj_per_k: float) -> float:
    """Convert one room's own fitted coupling::<slug> coefficient (1/h -
    see thermal_mass_physics.coupling_channel) into the same kW/K units
    heatpump_room_coupling_conductance/arx_model_coupling.json use.

    First-principles derivation: a real conductance G [kW/K] between two
    well-mixed zones satisfies C_i * dT_i/dt = G*(T_j-T_i) [energy
    balance, C_i in kWh/K], i.e. dT_i/dt = (G/C_i)*(T_j-T_i). This room's
    own fitted coupling::<slug> coefficient IS (G/C_i) directly - it
    already feeds d_air_dt as `coeff * (T_neighbor - T_self)` in exactly
    that form (see _simulate_open_loop's dynamic_coupling_gain) - so
    G = coeff * C_i. C_i uses the exact same density*heat_capacity*volume
    convention (2400 kg/m3 * 0.88 kJ/(kg*K)) ArxModel.coupling_coefficients_kw_per_k
    and optimization.py::_add_thermal_battery_constraints already use,
    converted from kJ/K to kWh/K (/3600) - see _build_rc_model_coupling_blob.

    (An earlier version of this function instead reused
    _add_rc_physics_dispatch_constraints's own emit_gain-based "1/(thermal
    capacitance)" stand-in - that trick is dimensionally approximate
    (emit_gain's real unit is 1/h, not 1/capacitance) and, when inverted,
    produced conductances roughly 1000x too small versus a real-world
    estimate and versus ArxModel's own volume-based result for the same
    real Woonkamer/Keuken pair - caught by this session's own real-data
    validation script. This volume-based derivation is the corrected one.)
    """
    return coupling_per_h * thermal_mass_kj_per_k / 3600.0


def _build_rc_model_coupling_blob(
    rooms_out: dict, neighbor_map: dict[str, list[str]], optim_conf: dict, dt_h: float
) -> dict:
    """{"pairs": [{"room_a","room_b","conductance_kw_per_k"}], "fitted_at_iso",
    "dt_hours"} - same shape arx_model_coupling.json already uses (see
    ArxModel.coupling_coefficients_kw_per_k). Each pair's value averages
    both rooms' own independently-fitted coupling::<slug> coefficients
    when both declared the other as a neighbor and both successfully
    fit a channel for it this round; uses whichever single direction is
    available otherwise. A pair with neither direction fitted this round
    (e.g. one room's fit didn't clear the deploy gate) is simply absent -
    not reported as a false zero.
    """
    room_names = [str(n).strip() for n in (optim_conf.get("heatpump_room_names", []) or [])]
    room_volumes = optim_conf.get("heatpump_room_volume", []) or []
    thermal_mass_kj_per_k_by_room: dict[str, float] = {}
    for i, name in enumerate(room_names):
        if not name:
            continue
        volume = float(room_volumes[i]) if i < len(room_volumes) and room_volumes[i] else 15.0
        # Same density/heat_capacity defaults ArxModel's own
        # coupling_coefficients_kw_per_k call site and
        # optimization.py::_add_thermal_battery_constraints already use.
        thermal_mass_kj_per_k_by_room[name] = 2400.0 * 0.88 * max(0.05, volume)

    pairs_seen: set[tuple[str, str]] = set()
    pairs_out: list[dict] = []
    for room_name, neighbor_names in neighbor_map.items():
        for neighbor_name in neighbor_names:
            pair_key = tuple(sorted((room_name, neighbor_name)))
            if pair_key in pairs_seen:
                continue
            pairs_seen.add(pair_key)
            room_a, room_b = pair_key
            values: list[float] = []
            for this_room, other_room in ((room_a, room_b), (room_b, room_a)):
                room_params = (rooms_out.get(this_room) or {}).get("params") or {}
                coupling_val = room_params.get(f"coupling::{_slugify_entity_id(other_room)}")
                thermal_mass = thermal_mass_kj_per_k_by_room.get(this_room)
                if coupling_val is not None and thermal_mass is not None:
                    values.append(_rc_coupling_kw_per_k(float(coupling_val), thermal_mass))
            if values:
                pairs_out.append({
                    "room_a": room_a,
                    "room_b": room_b,
                    "conductance_kw_per_k": float(np.mean(values)),
                })
    return {
        "pairs": pairs_out,
        "fitted_at_iso": pd.Timestamp.now(tz=UTC).isoformat(),
        "dt_hours": dt_h,
    }


def _build_room_warm_start_array(prev_params: dict[str, float], channel_schema: list) -> np.ndarray:
    """Assemble a full room_param_names-length warm-start array (fixed
    core + this room's own dynamic channel tail, in that order - see
    _fit_temperature_params's own room_param_names) from a persisted
    params dict. Missing keys (a channel not yet in prev_params, or an
    ancient blob missing a core name) fall back to that name's own
    DEFAULT_X0/channel default - used both by tune_rc_model's normal
    warm-starting and _fit_new_channels_only's fast incremental path."""
    from emhass.thermal.thermal_mass_physics import DEFAULT_X0, PARAM_NAMES

    core = [float(prev_params.get(name, DEFAULT_X0[i])) for i, name in enumerate(PARAM_NAMES)]
    tail = [float(prev_params.get(ch.param_name, ch.default)) for ch in channel_schema]
    return np.array(core + tail, dtype=float)


def _fit_new_channels_only(
    df_room: pd.DataFrame,
    n_rows: int,
    prepare_kwargs: dict,
    dt_h: float,
    segment_len: int,
    *,
    prev_params: dict[str, float],
    channel_schema: list,
    new_channels: list,
    regularization_overrides: dict[str, float],
    facade2_weight: float,
    facade3_weight: float,
    phase_offsets: list[int] | None,
    fit_electric_power: bool,
    fit_gas_consumption: bool,
    logger: logging.Logger,
) -> dict | None:
    """The "no full retrain" fast path: freeze every parameter this room
    ALREADY has a previously-persisted value for (core physics + every
    pre-existing opening channel) at that exact value, via
    _fit_temperature_params's own fixed_overrides mechanism, leaving
    ONLY new_channels' own coefficient(s) free. A small-dimensional, fast
    fit that by construction cannot move any already-fitted value.
    Single-restart (via warm_start_from), not the usual 3-restart hedge -
    appropriate since nearly every dimension is frozen anyway.

    Returns None (falls through to the caller's normal full search) when
    prev_params is missing a core PARAM_NAMES entry - an ancient blob
    from before that parameter existed.
    """
    from emhass.thermal.thermal_mass_physics import PARAM_NAMES

    if any(name not in prev_params for name in PARAM_NAMES):
        logger.debug(
            "rc-model-refit: previous params blob is missing a core parameter - "
            "falling back to a full search instead of an incremental fit."
        )
        return None

    new_names = {ch.param_name for ch in new_channels}
    fixed_overrides = {name: float(prev_params[name]) for name in PARAM_NAMES}
    for ch in channel_schema:
        if ch.param_name not in new_names:
            fixed_overrides[ch.param_name] = float(prev_params.get(ch.param_name, ch.default))

    return _fit_score_rc_model(
        df_room,
        n_rows,
        prepare_kwargs,
        dt_h,
        segment_len,
        regularization_overrides,
        facade2_weight=facade2_weight,
        facade3_weight=facade3_weight,
        phase_offsets=phase_offsets,
        warm_start_from=_build_room_warm_start_array(prev_params, channel_schema),
        fit_electric_power=fit_electric_power,
        fit_gas_consumption=fit_gas_consumption,
        channel_schema=channel_schema,
        fixed_overrides=fixed_overrides,
    )


def _fit_score_rc_model(
    df_raw: pd.DataFrame,
    n_rows: int,
    prepare_kwargs: dict,
    dt_h: float,
    segment_len: int,
    regularization_overrides: dict[str, float] | None = None,
    facade2_weight: float = 0.0,
    facade3_weight: float = 0.0,
    phase_offsets: list[int] | None = None,
    warm_start_from: np.ndarray | None = None,
    fit_electric_power: bool = False,
    fit_gas_consumption: bool = False,
    channel_schema: list | None = None,
    fixed_overrides: dict[str, float] | None = None,
) -> dict:
    """Split df_raw 70/15/15 chronologically and fit+score the RC model:
    fit on train, score on held-out val (the only number that gates
    deploy), retrain on train+val for the actually-deployed params, score
    once on test (informational only, never gates anything).

    :param phase_offsets: forwarded to _fit_temperature_params's own
        phase_offsets - when given more than one offset, the fit is a
        SINGLE joint optimization whose residual vector spans every phase
        at once (the "multiple shooting" interval layout). Defaults to
        None, today's exact single-fixed-phase behavior. When more than
        one offset is given, params_train is ALSO scored against df_val at
        every one of those offsets (see "phase_val_maes"/
        "phase_val_mae_mean" below) - a robustness diagnostic, not a
        selection mechanism (there's only one fitted params_final either
        way).
    :param warm_start_from: forwarded to _fit_temperature_params's own
        warm_start_from - see that parameter's own docstring.
    :param fit_electric_power: forwarded to _fit_temperature_params's own
        fit_electric_power - see that parameter's own docstring. Unless
        fixed_overrides already pins carnot_efficiency (the
        _fit_new_channels_only case - every core param, these two
        included, already frozen at its previously-persisted value), this
        is NOT a single joint call: the core temperature-path parameters
        are fit first, alone, then frozen (cop_sensitivity forced to 0.0,
        not just frozen at its own temperature-only value - see
        _fit_core's own comment below for why that distinction matters)
        before carnot_efficiency/emitter_power_scale_w are fit, in a
        second call, against the electric residual alone. A single joint
        fit over every parameter at once let a noisy/stuck power sensor
        drag the shared core parameters off their temperature-optimal
        values to also help explain electricity - confirmed on real data
        (90-day live window: val_mae ~0.5°C decoupled vs. >2°C jointly).
    :param fit_gas_consumption: forwarded to _fit_temperature_params's own
        fit_gas_consumption - see that parameter's own docstring. Requires
        fit_electric_power=True (enforced by the caller, see
        _run_rc_model_refit).
    :param channel_schema: this room's dynamic opening channels (see
        thermal_mass_physics.OpeningChannel /
        _build_room_opening_channel_schema) - forwarded to every
        _prepare_inputs call (so each split's ThermalInputs.opening_channels
        is populated) and to _fit_temperature_params (so its
        room_param_names/bounds include them). None/[] (the common
        0-1-opening room) is byte-identical to today.
    :param fixed_overrides: forwarded to both _fit_temperature_params
        calls below (train-only and trainval) - used by
        _fit_new_channels_only to freeze every already-known parameter
        (core + pre-existing channels) at its previously-persisted value,
        leaving only a brand-new channel's own coefficient(s) free.
    :return: {"val_mae", "test_mae", "params_final", "fit_info", "n_val_rows",
        "trainval_index", "trainval_actual_room", "trainval_actual_electric",
        "trainval_actual_gas", "test_index", "test_actual_room",
        "test_pred_room", "test_actual_electric", "test_pred_electric",
        "test_actual_gas", "test_pred_gas"} - val_mae is float("inf") when
        there aren't enough rows for a meaningful held-out split. The
        trainval_*/test_* entries are a free byproduct of the same
        simulate calls already run for val_mae/test_mae (None when there
        weren't enough test rows). The electric variants are None unless
        fit_electric_power is True; the gas variants are None unless
        fit_gas_consumption is True. When phase_offsets has more than one
        entry, also includes "phase_val_maes" (val_mae at each offset, in
        offset order) and "phase_val_mae_mean".
    """
    from emhass.thermal.thermal_mass_physics import (
        PARAM_NAMES,
        _fit_temperature_params,
        _prepare_inputs,
        _simulate_segmented,
    )

    i_train_end = max(1, int(round(n_rows * 0.70)))
    i_val_end = max(i_train_end + 1, int(round(n_rows * 0.85)))
    split1, split2 = df_raw.index[i_train_end], df_raw.index[min(i_val_end, n_rows - 1)]
    df_train = df_raw[df_raw.index < split1]
    df_val = df_raw[(df_raw.index >= split1) & (df_raw.index < split2)]
    df_test = df_raw[df_raw.index >= split2]
    df_trainval = df_raw[df_raw.index < split2]
    if len(df_val) < 10:
        return {
            "val_mae": float("inf"),
            "test_mae": None,
            "params_final": None,
            "fit_info": {},
            "n_val_rows": len(df_val),
            "trainval_index": None,
            "trainval_actual_room": None,
            "trainval_actual_electric": None,
            "trainval_actual_gas": None,
            "test_index": None,
            "test_actual_room": None,
            "test_pred_room": None,
            "test_actual_electric": None,
            "test_pred_electric": None,
            "test_actual_gas": None,
            "test_pred_gas": None,
        }

    def _score(
        inputs, params, want_electric: bool = False, want_gas: bool = False
    ) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None]:
        sim_out = _simulate_segmented(
            inputs,
            params,
            dt_h=dt_h,
            segment_len=segment_len,
            facade2_weight=facade2_weight,
            facade3_weight=facade3_weight,
            return_electric=want_electric,
            return_gas=want_gas,
        )
        if want_gas:
            pred, pred_electric, pred_gas = sim_out
        elif want_electric:
            pred, pred_electric = sim_out
            pred_gas = None
        else:
            pred, pred_electric, pred_gas = sim_out, None, None
        finite = np.isfinite(inputs.room)
        mae = float(np.mean(np.abs(pred[finite] - inputs.room[finite])))
        return mae, pred, pred_electric, pred_gas

    # See _fit_score_rc_model's own fit_electric_power docstring above for
    # why this decouples into two _fit_temperature_params calls instead of
    # one whenever fit_electric_power is on and the caller hasn't already
    # pinned the energy params itself.
    needs_decoupling = fit_electric_power and not (fixed_overrides and "carnot_efficiency" in fixed_overrides)
    energy_param_names = {"carnot_efficiency", "emitter_power_scale_w"}
    if fit_gas_consumption:
        energy_param_names |= {
            "heatpump_capacity_ref_w",
            "heatpump_capacity_slope_w_per_c",
            "boiler_efficiency",
        }

    def _fit_core(inputs, warm_start):
        if not needs_decoupling:
            return _fit_temperature_params(
                inputs,
                dt_h=dt_h,
                segment_len=segment_len,
                max_nfev=300,
                regularization_overrides=regularization_overrides,
                facade2_weight=facade2_weight,
                facade3_weight=facade3_weight,
                phase_offsets=phase_offsets,
                warm_start_from=warm_start,
                fit_electric_power=fit_electric_power,
                fit_gas_consumption=fit_gas_consumption,
                channel_schema=channel_schema,
                fixed_overrides=fixed_overrides,
            )
        temp_params, _temp_info = _fit_temperature_params(
            inputs,
            dt_h=dt_h,
            segment_len=segment_len,
            max_nfev=300,
            regularization_overrides=regularization_overrides,
            facade2_weight=facade2_weight,
            facade3_weight=facade3_weight,
            phase_offsets=phase_offsets,
            warm_start_from=warm_start,
            fit_electric_power=False,
            fit_gas_consumption=False,
            channel_schema=channel_schema,
            fixed_overrides=fixed_overrides,
        )
        room_param_names = PARAM_NAMES + [ch.param_name for ch in (channel_schema or [])]
        # Freeze every temperature-path param at its just-fitted value,
        # EXCEPT the energy params themselves and cop_sensitivity - forced
        # to exactly 0.0 (not left at whatever the temperature-only fit
        # above found it to be) so cop_scale_arr becomes a constant 1.0,
        # severing carnot_efficiency's only remaining path into T_air.
        # Merely freezing cop_sensitivity at its own fitted value isn't
        # enough: any nonzero value still lets carnot_efficiency reach
        # T_air through cop_scale_arr, re-coupling the two fits through a
        # different path than the obvious (shared-residual-vector) one.
        energy_fixed_overrides = {
            name: float(value)
            for name, value in zip(room_param_names, temp_params, strict=True)
            if name not in energy_param_names and name != "cop_sensitivity"
        }
        energy_fixed_overrides["cop_sensitivity"] = 0.0
        if fixed_overrides:
            energy_fixed_overrides.update(fixed_overrides)
        # No warm_start_from here - the free search space left is tiny (2
        # to 5 params), so the usual 3-restart hedge stays cheap, and
        # explores the known carnot_efficiency/emitter_power_scale_w
        # degenerate ridge (see this function's own fit_electric_power
        # docstring note - the split isn't physically meaningful on its
        # own, only their product is) better than a single restart would.
        return _fit_temperature_params(
            inputs,
            dt_h=dt_h,
            segment_len=segment_len,
            max_nfev=300,
            regularization_overrides=regularization_overrides,
            facade2_weight=facade2_weight,
            facade3_weight=facade3_weight,
            phase_offsets=phase_offsets,
            warm_start_from=None,
            fit_electric_power=True,
            fit_gas_consumption=fit_gas_consumption,
            channel_schema=channel_schema,
            fixed_overrides=energy_fixed_overrides,
        )

    thermal_inputs_train = _prepare_inputs(df_train, channel_schema=channel_schema, **prepare_kwargs)
    params_train, _fit_info_train = _fit_core(thermal_inputs_train, warm_start_from)
    val_mae, _val_pred, _, _ = _score(
        _prepare_inputs(df_val, channel_schema=channel_schema, **prepare_kwargs), params_train
    )

    thermal_inputs_trainval = _prepare_inputs(df_trainval, channel_schema=channel_schema, **prepare_kwargs)
    params_final, fit_info = _fit_core(thermal_inputs_trainval, warm_start_from)
    # Test-split prediction/actual arrays are kept (not just reduced to a
    # scalar MAE) - free byproduct of the same simulate call, used by the
    # caller to build a train/test/pred plot DataFrame for ONLY the winning
    # candidate (see _run_rc_model_refit) without any extra simulation.
    test_mae = None
    test_index = None
    test_actual_room = None
    test_pred_room = None
    test_actual_electric = None
    test_pred_electric = None
    test_actual_gas = None
    test_pred_gas = None
    if len(df_test) >= 10:
        thermal_inputs_test = _prepare_inputs(df_test, channel_schema=channel_schema, **prepare_kwargs)
        test_mae, test_pred_room, test_pred_electric, test_pred_gas = _score(
            thermal_inputs_test, params_final, want_electric=fit_electric_power, want_gas=fit_gas_consumption
        )
        test_index = df_test.index
        test_actual_room = thermal_inputs_test.room
        if fit_electric_power:
            test_actual_electric = thermal_inputs_test.electric
        if fit_gas_consumption:
            test_actual_gas = thermal_inputs_test.gas

    result = {
        "val_mae": val_mae,
        "test_mae": test_mae,
        "params_final": params_final,
        "fit_info": fit_info,
        "n_val_rows": len(df_val),
        "trainval_index": df_trainval.index,
        "trainval_actual_room": thermal_inputs_trainval.room,
        "trainval_actual_electric": thermal_inputs_trainval.electric if fit_electric_power else None,
        "trainval_actual_gas": thermal_inputs_trainval.gas if fit_gas_consumption else None,
        "test_index": test_index,
        "test_actual_room": test_actual_room,
        "test_pred_room": test_pred_room,
        "test_actual_electric": test_actual_electric,
        "test_pred_electric": test_pred_electric,
        "test_actual_gas": test_actual_gas,
        "test_pred_gas": test_pred_gas,
    }
    # Robustness diagnostic only - there's a single params_train/params_final
    # either way (the joint fit above already had to explain every phase at
    # once), this just reports how much a single FIXED phase (today's
    # default) would have distorted the apparent val score.
    if phase_offsets and len(phase_offsets) > 1:
        phase_val_maes = [
            _score(_prepare_inputs(df_val.iloc[off:], channel_schema=channel_schema, **prepare_kwargs), params_train)[0]
            if len(df_val) - off >= 10
            else val_mae
            for off in phase_offsets
        ]
        result["phase_val_maes"] = phase_val_maes
        result["phase_val_mae_mean"] = float(np.mean(phase_val_maes))
    return result


async def _run_rc_model_refit(
    input_data_dict: dict,
    logger: logging.Logger,
    *,
    warm_start_from: dict[str, dict[str, float]] | None = None,
) -> dict | None:
    """Refit the thermal-mass physics model against fresh Home Assistant history
    and deploy it for dispatch (heatpump_dispatch_model=rc_model) to use.

    Intended to be triggered on a schedule (weekly or so) via a Home Assistant
    automation, same "externally triggered, no scheduler inside EMHASS" pattern
    as forecast-model-fit/tune. Pulls a rolling window of history through
    RetrieveHass.get_data() - routed to InfluxDB when use_influxdb is
    configured, since the HA recorder's own retention is far shorter than
    the multi-week window a physics refit needs.

    Multi-room: fits N independent single-zone models, one per configured
    heatpump_room_temp_sensors entry (see _resolve_room_temp_entity_map) -
    each room's own temperature history against the SAME shared weather/
    duty/electric/gas history (one InfluxDB fetch for everything, a
    per-room DataFrame built via df_raw.assign(room_temp=...) - see
    refit_arx_model's own dfs_by_room construction, the precedent this
    mirrors). Facade orientation and building-mass-class stay single,
    global config applied identically to every room's fit for this pass.
    Room-to-room coupling is NOT part of this fit's dispatch effect at
    all - it's real R-based physics applied at dispatch time instead (see
    optimization.py::_add_rc_physics_dispatch_constraints's own
    coupling_flow_vars handling); this refit only estimates each pair's
    conductance (see _build_rc_model_coupling_blob) for optional use there.

    Each room's fit is judged against rc_model_refit_max_mae_c
    independently: a room whose held-out validation MAE clears the gate
    updates ITS OWN entry in the persisted rc_model_params.json; a room
    that doesn't keeps whatever was already persisted for it (or stays
    absent if it's never had a successful fit) - one room's bad fit
    (e.g. a sensor outage during the window) never blocks or rolls back
    another room's successful refit.

    Shared body for both refit_rc_model (warm_start_from=None, every fit
    uses the usual 3-restart hedge) and tune_rc_model (warm_start_from=a
    {room_name: params_array} map built from the currently-deployed
    model, one entry per room that already has one - see tune_rc_model's
    own docstring) - see _fit_temperature_params's own warm_start_from
    docstring for what threading a room's array through changes. A room
    with no entry in the map (never successfully fit before) falls back
    to a full, non-warm-started fit for that room only - other rooms are
    unaffected.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param warm_start_from: room_name -> raw persisted params dict (NOT a
        PARAM_NAMES-ordered array - see _build_room_warm_start_array,
        called below once this room's own channel_schema is known, for
        where that conversion happens). Forwarded per-room to every
        internal _fit_temperature_params call for that room - see that
        parameter's own docstring.
    :return: A summary dict for the web UI, or None when disabled/failed
    :rtype: dict | None
    """
    optim_conf = input_data_dict["optim_conf"]
    retrieve_hass_conf = input_data_dict["retrieve_hass_conf"]
    emhass_conf = input_data_dict["emhass_conf"]
    rh = input_data_dict["rh"]

    if not optim_conf.get("rc_model_refit_enabled", False):
        logger.debug("rc-model-refit: disabled (rc_model_refit_enabled=False)")
        return None
    if not retrieve_hass_conf.get("use_influxdb", False):
        logger.error(
            "rc-model-refit: use_influxdb is not enabled. The refit window "
            "(rc_model_refit_window_days) is normally far longer than Home "
            "Assistant's own recorder retention - configure InfluxDB rather than "
            "risk silently fitting on a truncated REST window."
        )
        return None

    room_entity_map = _resolve_room_temp_entity_map(optim_conf, retrieve_hass_conf)
    if not room_entity_map:
        logger.error("rc-model-refit: no rooms with a configured heatpump_room_temp_sensors entry")
        return None

    # Per-room opening/blind sensors (opt-in per room). opening_entity_lists
    # is a per-room, ARBITRARY-length list (see
    # _resolve_room_opening_entity_lists) - a room with no configured
    # opening simply gets an empty list, same as an unconfigured field
    # always has (_prepare_inputs's own 0.0 default takes over).
    opening_entity_lists = _resolve_room_opening_entity_lists(optim_conf, retrieve_hass_conf)
    blind_entity_map = _resolve_room_blind_entity_map(optim_conf, retrieve_hass_conf)
    # Declared room-to-room neighbors (heatpump_room_coupled_neighbors) -
    # already exists and is already used by refit_arx_model/dispatch;
    # reused here unchanged so the RC model can also fit a real coupling
    # channel per declared neighbor (see _build_room_coupling_channel_schema
    # below). A neighbor's own temperature entity is already covered by
    # room_entity_map.values() below, so no new entry is needed in
    # all_entities - it's already fetched.
    neighbor_map = _parse_room_neighbor_map(optim_conf)

    # Global, shared-across-every-room sensors (weather, duty, electric,
    # gas): unlike room_entity_map, none of these have a per-room concept
    # of their own.
    sensor_map: dict[str, str] = {}
    for conf_key, column in _REFIT_SENSOR_COLUMN_MAP.items():
        entity_id = retrieve_hass_conf.get(conf_key, "")
        if entity_id:
            sensor_map[entity_id] = column
        else:
            logger.warning(
                "rc-model-refit: %s is not configured - '%s' will use its static "
                "default for this refit.",
                conf_key,
                column,
            )

    from emhass.thermal.thermal_mass_physics import (
        PARAM_NAMES,
        _infer_timestep_hours,
        mass_tau_h_anchor_from_building_class,
        tau_emit_h_anchor_from_emitter_type,
    )

    window_days = int(
        optim_conf.get("rc_model_refit_window_days", "") or optim_conf.get("heatpump_refit_window_days", 180)
    )
    days_list = utils.get_days_list(window_days)
    all_entities = list(
        dict.fromkeys(
            [
                *sensor_map.keys(),
                *room_entity_map.values(),
                *(e for entities in opening_entity_lists.values() for e in entities),
                *blind_entity_map.values(),
            ]
        )
    )
    if not await rh.get_data(days_list, all_entities):
        logger.error("rc-model-refit: failed to retrieve history from Home Assistant/InfluxDB")
        return None

    df_raw = rh.df_final.rename(columns=sensor_map)
    df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()]
    df_raw = await _fill_missing_weather_from_open_meteo(
        df_raw,
        retrieve_hass_conf,
        days_list,
        {"outdoor_temp", "wind_speed", "wind_bearing", "ghi", "dni", "dhi"},
        input_data_dict["fcst"],
        logger,
    )

    # Held-out chronological 70/15/15 split, fit, and scoring all live in
    # _fit_score_rc_model (same "test is touched exactly once, never for a
    # decision" discipline as refit_arx_model's own split).
    prepare_kwargs = {
        "latitude": float(retrieve_hass_conf["Latitude"]),
        "longitude": float(retrieve_hass_conf["Longitude"]),
    }
    dt_h = _infer_timestep_hours(df_raw.index)
    segment_len = max(1, round(24.0 / dt_h))  # ~24h segments, matching the original fit

    # Same cumulative-meter auto-detect-and-difference treatment
    # refit_arx_model's own df_raw already gets (utils.resolve_incremental_series
    # - electric_power as a rate since a cumulative electricity meter is
    # conventionally kWh, gas_consumption as a plain per-interval delta) -
    # this path built df_raw by the same rh.df_final.rename(columns=sensor_map)
    # route but never applied it, silently fitting a raw ever-increasing
    # gas-meter reading as if it were already a small per-interval delta
    # whenever heatpump_gas_meter_sensor is configured. A column EMHASS
    # itself resolves to a real rate already (unlikely for gas, common for
    # electric_power) is left unchanged - the auto-detection is a no-op
    # there, not a second conversion.
    if "electric_power" in df_raw.columns:
        df_raw["electric_power"] = utils.resolve_incremental_series(
            df_raw["electric_power"], "electric_power", logger, rate_dt_hours=dt_h
        )
    if "gas_consumption" in df_raw.columns:
        df_raw["gas_consumption"] = utils.resolve_incremental_series(
            df_raw["gas_consumption"], "gas_consumption", logger
        )

    # facade_azimuth_deg/facade_tilt_deg (and facade2/facade3's own pairs -
    # optional extra orientation slots, e.g. a dakraam or a secondary
    # window facing a different way than the primary facade) always stay
    # genuinely fittable - a configured value is never hard-pinned. When
    # configured, it becomes a MUCH stronger regularisation anchor than
    # the mild default pull. Weight (facade2_weight/facade3_weight) is
    # different: always a hard configured constant, never fitted at all -
    # it isn't something a temperature-only fit can identify - defaulting
    # to 0.0 (slot disabled, exactly today's single-orientation behavior)
    # when unconfigured. A room/window orientation is a property of the
    # ROOM, not the heat pump - heatpump_room_facade_azimuth_deg and
    # friends are per-room arrays (Rooms tab, optim_conf), resolved by
    # room index inside the per-room loop below (see room_name_to_index)
    # rather than read once here as a shared global.
    room_names_cfg = [str(n).strip() for n in (optim_conf.get("heatpump_room_names", []) or [])]
    room_name_to_index = {name: i for i, name in enumerate(room_names_cfg) if name}

    def _room_facade_config(room_name: str) -> tuple[dict[str, float], float, float]:
        idx = room_name_to_index.get(room_name)
        overrides: dict[str, float] = {}
        if idx is not None:
            for slot in ("facade", "facade2", "facade3"):
                azimuth_list = optim_conf.get(f"heatpump_room_{slot}_azimuth_deg", []) or []
                tilt_list = optim_conf.get(f"heatpump_room_{slot}_tilt_deg", []) or []
                azimuth_str = azimuth_list[idx] if idx < len(azimuth_list) else ""
                tilt_str = tilt_list[idx] if idx < len(tilt_list) else ""
                if azimuth_str:
                    overrides[f"{slot}_azimuth_deg"] = float(azimuth_str)
                if tilt_str:
                    overrides[f"{slot}_tilt_deg"] = float(tilt_str)
            weight2_list = optim_conf.get("heatpump_room_facade2_weight", []) or []
            weight3_list = optim_conf.get("heatpump_room_facade3_weight", []) or []
            w2 = float(weight2_list[idx] or 0.0) if idx < len(weight2_list) and weight2_list[idx] else 0.0
            w3 = float(weight3_list[idx] or 0.0) if idx < len(weight3_list) and weight3_list[idx] else 0.0
        else:
            w2 = w3 = 0.0
        return overrides, w2, w3

    # Same soft-anchor treatment (never a hard pin) for building thermal
    # mass and heat-emitter response time - see
    # thermal_mass_physics.py's own mass_tau_h_anchor_from_building_class/
    # tau_emit_h_anchor_from_emitter_type for the ISO 13790 table / HVAC
    # rule-of-thumb estimates behind these, and why floor area itself is
    # never needed. Both return None (no override added - fully free,
    # today's exact unconfigured behavior) for an empty or unrecognised
    # config value.
    base_regularization_overrides: dict[str, float] = {}
    mass_class_anchor = mass_tau_h_anchor_from_building_class(
        retrieve_hass_conf.get("heatpump_building_mass_class", "")
    )
    if mass_class_anchor is not None:
        base_regularization_overrides["mass_tau_h"] = mass_class_anchor
    emitter_anchor = tau_emit_h_anchor_from_emitter_type(retrieve_hass_conf.get("heatpump_emitter_type", ""))
    if emitter_anchor is not None:
        base_regularization_overrides["tau_emit_h"] = emitter_anchor

    # Opt-in, off by default: fitting at a single FIXED segment-start phase
    # (today's only behavior) risks the "multiple shooting" segmentation
    # quietly biasing toward whatever time-of-day happens to land on
    # segment boundaries - see _fit_temperature_params's own phase_offsets
    # docstring. Built ONCE here and threaded through every fit below - a
    # single JOINT fit per call, not num_phases independent ones, so the
    # added cost is roughly linear in num_phases (residual-vector length),
    # not a multiplied restart count.
    phase_robust_enabled = bool(optim_conf.get("rc_model_refit_phase_robust_enabled", False))
    num_phases = int(optim_conf.get("rc_model_refit_num_phases", 4))
    phase_offsets = (
        [round(i * segment_len / num_phases) for i in range(num_phases)] if phase_robust_enabled else None
    )

    # Opt-in, off by default: adds a joint electric-power residual block to
    # every fit below (see _fit_temperature_params's own fit_electric_power
    # docstring) - only meaningful (and only gated on) when
    # heatpump_power_sensor is actually configured, same "no sensor, no
    # target" precedence rule real sensors get elsewhere in this file.
    fit_electric_power = bool(
        optim_conf.get("rc_model_refit_fit_electric_power_enabled", False)
    ) and bool(retrieve_hass_conf.get("heatpump_power_sensor", ""))

    # Opt-in, off by default, requires fit_electric_power too (the
    # bivalent-parallel capacity split needs the COP/electric machinery
    # already active) - same "no sensor, no target" precedence rule as
    # fit_electric_power above.
    fit_gas_consumption = fit_electric_power and bool(
        optim_conf.get("rc_model_refit_fit_gas_consumption_enabled", False)
    ) and bool(retrieve_hass_conf.get("heatpump_gas_meter_sensor", ""))

    def _fit_score(
        df: pd.DataFrame,
        rows: int,
        room_warm_start: np.ndarray | None,
        room_regularization_overrides: dict[str, float],
        room_facade2_weight: float,
        room_facade3_weight: float,
        channel_schema: list | None = None,
    ) -> dict:
        return _fit_score_rc_model(
            df,
            rows,
            prepare_kwargs,
            dt_h,
            segment_len,
            room_regularization_overrides,
            facade2_weight=room_facade2_weight,
            facade3_weight=room_facade3_weight,
            phase_offsets=phase_offsets,
            warm_start_from=room_warm_start,
            fit_electric_power=fit_electric_power,
            fit_gas_consumption=fit_gas_consumption,
            channel_schema=channel_schema,
        )

    max_mae = float(optim_conf.get("rc_model_refit_max_mae_c", 1.5))

    # Load the previously-deployed blob once, up front: each room below
    # only ever overwrites ITS OWN entry when it clears its own val-gate
    # this round - a room that fails its gate, or wasn't part of this
    # round's room_entity_map at all, keeps whatever was already
    # persisted for it.
    prev_blob = await load_json_blob(emhass_conf, "rc_model_params.json", logger, default={})
    rooms_out: dict[str, dict] = dict((prev_blob or {}).get("rooms") or {})

    room_temp_test_plot_df: dict[str, pd.DataFrame] = {}
    electric_test_plot_df: dict[str, pd.DataFrame] = {}
    gas_test_plot_df: dict[str, pd.DataFrame] = {}
    room_val_mae: dict[str, float] = {}
    room_test_mae: dict[str, float] = {}
    room_fit_source: dict[str, str] = {}
    room_n_rows: dict[str, int] = {}
    # Standalone electric/gas held-out MAE, per room - report-only (never
    # gates the deploy decision, that stays the combined `mae` above),
    # purely derived from the SAME test_actual_electric/test_pred_electric
    # arrays already captured for electric_test_plot_df below.
    room_electric_mae: dict[str, float] = {}
    room_gas_mae: dict[str, float] = {}
    rooms_deployed: list[str] = []
    any_scored = False

    def _build_test_plot_df(actual_trainval: pd.Series, actual_test: pd.Series, pred_test: pd.Series) -> pd.DataFrame:
        plot_index = actual_trainval.index.union(actual_test.index).union(pred_test.index)
        df_plot_qty = pd.DataFrame(index=plot_index, columns=["train", "test", "pred"], dtype=float)
        df_plot_qty.loc[actual_trainval.index, "train"] = actual_trainval.to_numpy()
        df_plot_qty.loc[actual_test.index, "test"] = actual_test.to_numpy()
        df_plot_qty.loc[pred_test.index, "pred"] = pred_test.to_numpy()
        return df_plot_qty

    for room_name, entity_id in room_entity_map.items():
        logger.debug("rc-model-refit: room %s - starting", room_name)
        _t_room = _time.monotonic()
        if entity_id not in rh.df_final.columns:
            logger.warning(
                "rc-model-refit: no data retrieved for room %s (%s) - skipped.",
                room_name,
                entity_id,
            )
            continue
        df_room = df_raw.assign(room_temp=rh.df_final[entity_id].reindex(df_raw.index))

        # This room's own configured openings (arbitrary count - see
        # _resolve_room_opening_entity_lists). Each configured opening gets
        # its OWN separate raw column - entities[0] as "door_open" (the
        # fixed core param's own signal), and EVERY entity (including
        # entities[0], aliased) also as "opening_raw::<slug>" so a pairwise
        # interaction can uniformly reference either side without special-
        # casing the primary opening (see thermal_mass_physics.py's
        # OpeningChannel/_prepare_inputs handling). Raw values throughout,
        # no >= 0.5 threshold - consistent with _prepare_inputs's own
        # raw-passthrough convention.
        room_opening_entities = opening_entity_lists.get(room_name, [])
        slug_by_entity = {entity_id: _slugify_entity_id(entity_id) for entity_id in room_opening_entities}
        for j, opening_entity_id in enumerate(room_opening_entities):
            if opening_entity_id not in rh.df_final.columns:
                continue
            raw_series = rh.df_final[opening_entity_id].reindex(df_raw.index)
            if j == 0:
                df_room = df_room.assign(door_open=raw_series)
            df_room = df_room.assign(**{f"opening_raw::{slug_by_entity[opening_entity_id]}": raw_series})

        room_blind_id = blind_entity_map.get(room_name)
        if room_blind_id and room_blind_id in rh.df_final.columns:
            df_room = df_room.assign(blind_position=rh.df_final[room_blind_id].reindex(df_raw.index))

        # Declared thermal-coupling neighbors (heatpump_room_coupled_neighbors,
        # already resolved once above via _parse_room_neighbor_map) - each
        # gets its own "coupling_raw::<slug>" column holding the NEIGHBOR's
        # own already-fetched raw temperature (room_entity_map covers every
        # configured room, so this is never a new InfluxDB fetch). A
        # declared neighbor with no configured/retrieved temperature data
        # is skipped with a warning, not an error.
        room_neighbor_names = neighbor_map.get(room_name, [])
        neighbor_slug_by_name = {n: _slugify_entity_id(n) for n in room_neighbor_names}
        for neighbor_name in room_neighbor_names:
            neighbor_entity_id = room_entity_map.get(neighbor_name)
            if not neighbor_entity_id or neighbor_entity_id not in rh.df_final.columns:
                logger.warning(
                    "rc-model-refit: room %s declares neighbor %s with no configured/"
                    "retrieved temperature data - no coupling channel this round.",
                    room_name,
                    neighbor_name,
                )
                continue
            df_room = df_room.assign(**{
                f"coupling_raw::{neighbor_slug_by_name[neighbor_name]}":
                    rh.df_final[neighbor_entity_id].reindex(df_raw.index)
            })

        df_room = df_room.dropna(subset=["room_temp"])
        n_rows = len(df_room)
        if n_rows < _REFIT_MIN_ROWS:
            logger.warning(
                "rc-model-refit: room %s has only %d room_temp data points over %d "
                "days (need at least %d) - skipped.",
                room_name,
                n_rows,
                window_days,
                _REFIT_MIN_ROWS,
            )
            continue

        channel_schema = _build_room_opening_channel_schema(df_room, room_opening_entities, slug_by_entity, logger)
        channel_schema = channel_schema + _build_room_coupling_channel_schema(
            df_room, room_neighbor_names, neighbor_slug_by_name
        )

        room_warm_start_params = (warm_start_from or {}).get(room_name)
        room_warm_start = (
            _build_room_warm_start_array(room_warm_start_params, channel_schema)
            if room_warm_start_params
            else None
        )
        room_facade_overrides, room_facade2_weight, room_facade3_weight = _room_facade_config(room_name)
        room_regularization_overrides = {**base_regularization_overrides, **room_facade_overrides}

        # "No full retrain" fast path: when this room's CURRENT channel
        # schema contains a channel the LAST persisted blob doesn't know
        # about yet (a newly-configured 2nd+ opening, or a pair that only
        # now shows real co-occurrence), fit ONLY that new channel's own
        # coefficient(s), with every already-known parameter (core +
        # pre-existing channels) hard-frozen at its previous value - see
        # _fit_new_channels_only. Self-gated on max_mae below: a fast fit
        # that doesn't clear the bar simply falls through to a full fit.
        prev_room_blob = rooms_out.get(room_name)
        known_channel_names = {
            m["param_name"]
            for m in (prev_room_blob or {}).get("opening_channels", [])
            + (prev_room_blob or {}).get("opening_interactions", [])
            + (prev_room_blob or {}).get("coupling_channels", [])
        }
        new_channels = [ch for ch in channel_schema if ch.param_name not in known_channel_names]
        incremental = None
        if new_channels and prev_room_blob and prev_room_blob.get("params"):
            logger.debug(
                "rc-model-refit: room %s - %d new opening channel(s) detected (%s) - "
                "trying incremental fit before a full search.",
                room_name,
                len(new_channels),
                ", ".join(ch.param_name for ch in new_channels),
            )
            incremental = _fit_new_channels_only(
                df_room, n_rows, prepare_kwargs, dt_h, segment_len,
                prev_params=prev_room_blob["params"],
                channel_schema=channel_schema,
                new_channels=new_channels,
                regularization_overrides=room_regularization_overrides,
                facade2_weight=room_facade2_weight,
                facade3_weight=room_facade3_weight,
                phase_offsets=phase_offsets,
                fit_electric_power=fit_electric_power,
                fit_gas_consumption=fit_gas_consumption,
                logger=logger,
            )

        if incremental is not None and incremental["val_mae"] <= max_mae:
            logger.info(
                "rc-model-refit: room %s - incremental fit for %d new channel(s) "
                "cleared the deploy gate (val_mae=%.3f) - skipping the full "
                "search this round.",
                room_name,
                len(new_channels),
                incremental["val_mae"],
            )
            any_scored = True
            fit_source, chosen = "incremental", incremental
        else:
            logger.debug("rc-model-refit: room %s - starting baseline fit (n_rows=%d)", room_name, n_rows)
            _t_baseline = _time.monotonic()
            baseline = _fit_score(
                df_room, n_rows, room_warm_start,
                room_regularization_overrides, room_facade2_weight, room_facade3_weight,
                channel_schema=channel_schema,
            )
            any_scored = True
            logger.debug(
                "rc-model-refit: room %s - baseline fit done in %.1fs (val_mae=%.3f)",
                room_name,
                _time.monotonic() - _t_baseline,
                baseline["val_mae"],
            )
            if phase_robust_enabled and "phase_val_maes" in baseline:
                logger.info(
                    "rc-model-refit: room %s phase-robustness - val_mae per phase %s (mean %.3f)",
                    room_name,
                    [round(v, 3) for v in baseline["phase_val_maes"]],
                    baseline["phase_val_mae_mean"],
                )
            if baseline["val_mae"] == float("inf"):
                logger.error(
                    "rc-model-refit: room %s - too few validation rows (%d) after a "
                    "70/15/15 chronological split of %d rows - skipped, keeping "
                    "this room's previously deployed model.",
                    room_name,
                    baseline["n_val_rows"],
                    n_rows,
                )
                continue
            fit_source, chosen = "baseline", baseline

        # Recorded for every scored room regardless of the gate below (same
        # "report the rejected MAE too" visibility a failed refit should
        # give) - only rooms_out/rooms_deployed/the plot dicts stay gated
        # on actually clearing it.
        val_mae = chosen["val_mae"]
        test_mae = chosen["test_mae"]
        room_val_mae[room_name] = val_mae
        room_test_mae[room_name] = test_mae
        room_fit_source[room_name] = fit_source
        room_n_rows[room_name] = n_rows
        if val_mae > max_mae:
            logger.error(
                "rc-model-refit: room %s held-out validation MAE %.3f°C exceeds "
                "rc_model_refit_max_mae_c (%.3f°C) - keeping this room's "
                "previously deployed model, not overwriting.",
                room_name,
                val_mae,
                max_mae,
            )
            continue

        params_final = chosen["params_final"]
        fit_info = chosen["fit_info"]

        # Train/test/predicted plot data - same "train"/"test"/"pred" column
        # shape refit_arx_model's own honest-test-report already builds
        # (see utils.get_room_temp_test_plot_html), keyed by this room's
        # real name. Free byproduct of the same simulate calls
        # _fit_score_rc_model already ran for val_mae/test_mae - None when
        # there weren't enough test rows for an honest report.
        if chosen.get("test_index") is not None:
            room_temp_test_plot_df[room_name] = _build_test_plot_df(
                pd.Series(chosen["trainval_actual_room"], index=chosen["trainval_index"]),
                pd.Series(chosen["test_actual_room"], index=chosen["test_index"]),
                pd.Series(chosen["test_pred_room"], index=chosen["test_index"]),
            )
            if fit_electric_power and chosen.get("test_pred_electric") is not None:
                electric_test_plot_df[room_name] = _build_test_plot_df(
                    pd.Series(chosen["trainval_actual_electric"], index=chosen["trainval_index"]),
                    pd.Series(chosen["test_actual_electric"], index=chosen["test_index"]),
                    pd.Series(chosen["test_pred_electric"], index=chosen["test_index"]),
                )
                room_electric_mae[room_name] = float(np.mean(np.abs(
                    np.asarray(chosen["test_pred_electric"]) - np.asarray(chosen["test_actual_electric"])
                )))
            if fit_gas_consumption and chosen.get("test_pred_gas") is not None:
                gas_test_plot_df[room_name] = _build_test_plot_df(
                    pd.Series(chosen["trainval_actual_gas"], index=chosen["trainval_index"]),
                    pd.Series(chosen["test_actual_gas"], index=chosen["test_index"]),
                    pd.Series(chosen["test_pred_gas"], index=chosen["test_index"]),
                )
                room_gas_mae[room_name] = float(np.mean(np.abs(
                    np.asarray(chosen["test_pred_gas"]) - np.asarray(chosen["test_actual_gas"])
                )))

        room_param_names = PARAM_NAMES + [ch.param_name for ch in channel_schema]
        params_dict = {name: float(value) for name, value in zip(room_param_names, params_final, strict=True)}
        rooms_out[room_name] = {
            "params": params_dict,
            # This room's dynamic opening-channel metadata (see
            # thermal_mass_physics.OpeningChannel) - needed because
            # params_dict's channel keys are now data/config-derived, not
            # enumerable from any global constant. Every reader of a
            # persisted room's params (tune_rc_model's warm-start,
            # optimization.py's dispatch) uses this to know exactly which
            # dynamic channels this params blob corresponds to, independent
            # of what's currently configured.
            "opening_channels": [
                {"entity_id": ch.entity_ids[0], "param_name": ch.param_name}
                for ch in channel_schema
                if ch.kind == "main"
            ],
            "opening_interactions": [
                {"pair": list(ch.entity_ids), "param_name": ch.param_name}
                for ch in channel_schema
                if ch.kind == "interaction"
            ],
            "coupling_channels": [
                {"neighbor_room": ch.entity_ids[0], "param_name": ch.param_name}
                for ch in channel_schema
                if ch.kind == "coupling"
            ],
            "fit_info": fit_info,
            "val_mae_c": val_mae,
            "test_mae_c": test_mae,
            "fit_source": fit_source,
            "n_rows": n_rows,
        }
        rooms_deployed.append(room_name)
        logger.info(
            "rc-model-refit: room %s honest held-out test MAE (retrained on "
            "train+val, NEVER used for any deploy decision) - val_mae_c=%.3f "
            "test_mae_c=%s source=%s (n_rows=%d, window_days=%d)",
            room_name,
            val_mae,
            f"{test_mae:.3f}" if test_mae is not None else "n/a",
            fit_source,
            n_rows,
            window_days,
        )
        logger.debug(
            "rc-model-refit: room %s - done in %.1fs total",
            room_name,
            _time.monotonic() - _t_room,
        )

    if not any_scored:
        logger.error("rc-model-refit: no room produced a usable held-out validation split")
        return None

    deployed = bool(rooms_deployed)
    if deployed:
        deployed = await save_json_blob(
            emhass_conf,
            "rc_model_params.json",
            {
                "rooms": rooms_out,
                "room_temp_mae_c": {name: r["val_mae_c"] for name, r in rooms_out.items()},
                "source": "auto-tune" if warm_start_from is not None else "auto-refit",
                "refit_at_iso": pd.Timestamp.now(tz=UTC).isoformat(),
                "window_days": window_days,
            },
            logger,
            keep_previous=True,
        )
        # Informational (and, when rc_model_coupling_source=auto_dispatch,
        # dispatch-consumed - see utils.py::_append_room_thermal_loads)
        # physically-scaled conductance for every declared coupled pair
        # this round actually fitted a coupling channel for - see
        # _build_rc_model_coupling_blob's own docstring for the unit
        # derivation.
        coupling_blob = _build_rc_model_coupling_blob(rooms_out, neighbor_map, optim_conf, dt_h)
        if coupling_blob["pairs"]:
            await save_json_blob(
                emhass_conf, "rc_model_coupling.json", coupling_blob, logger, keep_previous=True
            )

    result = {
        "deployed": deployed,
        "max_mae_c": max_mae,
        "window_days": window_days,
        "n_rooms": len(room_entity_map),
        "rooms_deployed": rooms_deployed,
        "room_temp_mae_c": room_val_mae,
        "room_temp_test_mae_c": room_test_mae,
        "room_electric_mae_w": room_electric_mae,
        "room_gas_mae_m3": room_gas_mae,
        "fit_source": room_fit_source,
        "n_rows": room_n_rows,
        "room_temp_test_plot_df": room_temp_test_plot_df,
        "electric_test_plot_df": electric_test_plot_df,
        "gas_test_plot_df": gas_test_plot_df,
    }
    logger.info(
        "rc-model-refit: refit round complete - %d/%d room(s) deployed this round "
        "(window_days=%d)",
        len(rooms_deployed),
        len(room_entity_map),
        window_days,
    )
    return result


async def refit_rc_model(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Refit the thermal-mass physics model against fresh Home Assistant
    history and deploy it for dispatch (heatpump_dispatch_model=rc_model)
    to use.

    Thin wrapper around _run_rc_model_refit's own shared body -
    warm_start_from=None: every fit in the chain uses the usual 3-restart
    hedge. See tune_rc_model for the cheaper, warm-started sibling.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :return: A summary dict for the web UI, or None when disabled/failed
    :rtype: dict | None
    """
    return await _run_rc_model_refit(input_data_dict, logger, warm_start_from=None)


async def tune_rc_model(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Cheaper sibling of refit_rc_model: warm-starts every fit in the
    chain from the currently-deployed rc_model_params.json instead of the
    usual 3-restart (default/fast/slow) hedge, collapsing each fit down to
    a single restart seeded at the current parameters.

    Same optim_conf prerequisites as refit_rc_model (rc_model_refit_enabled,
    use_influxdb, a configured heatpump_room_temp_sensors entry) and the
    same rc_model_refit_max_mae_c deploy gate - tuning has identical
    prerequisites to refitting, no separate enable flag, matching
    tune_arx_model's own precedent. Forwards a per-room {room_name: raw
    persisted params dict} map from whatever's currently deployed - a room
    with no entry yet (never successfully fit before) falls back to a
    full, non-warm-started fit for that room only, other rooms are
    unaffected (see _run_rc_model_refit's own warm_start_from docstring).

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :return: A summary dict for the web UI, or None when disabled/failed
    :rtype: dict | None
    """
    emhass_conf = input_data_dict["emhass_conf"]
    fitted = await load_json_blob(emhass_conf, "rc_model_params.json", logger, default=None)
    rooms_prev = (fitted or {}).get("rooms") or {}
    warm_start_from: dict[str, dict[str, float]] = {
        room_name: room_blob["params"]
        for room_name, room_blob in rooms_prev.items()
        if (room_blob or {}).get("params")
    }
    if not rooms_prev:
        logger.info(
            "rc-model-tune: no currently-deployed model found - falling back to a full refit "
            "(nothing to warm-start from on any room's very first fit)."
        )
    return await _run_rc_model_refit(input_data_dict, logger, warm_start_from=warm_start_from or None)


async def refit_enabled_thermal_models(
    input_data_dict: dict,
    logger: logging.Logger,
    on_model_done: Callable[[str, dict | None], Awaitable[None]] | None = None,
) -> dict | None:
    """Refit whichever of the heat pump thermal models are actually
    enabled - rc-model-refit (rc_model_refit_enabled) and arx-model-refit
    (arx_model_refit_enabled) - in one call.

    A convenience action for the common case of using exactly one of these
    models (or wanting all configured ones refit together on the same
    schedule): a single button/automation works regardless of which model(s)
    are turned on, instead of needing to know and wire up one automation per
    model. Each individual action above still exists standalone for anyone
    who wants independent refit schedules per model.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param on_model_done: optional callback awaited right after each
        ENABLED model's own refit call returns (with that model's key and
        its result, which may be None on a clean failure) - lets a caller
        (web_server.py) persist/render progress incrementally, so a model
        that already finished isn't lost if a LATER model's refit crashes
        the whole process before this function ever returns. Never called
        for a model that isn't enabled, or for one the round never reached
        because an earlier step crashed first.
    :type on_model_done: Callable[[str, dict | None], Awaitable[None]] | None
    :return: {model_key: result_dict_or_None} for every model whose own
        _enabled flag is set, or None if none are enabled.
    :rtype: dict | None
    """
    optim_conf = input_data_dict["optim_conf"]
    results: dict[str, dict | None] = {}

    if optim_conf.get("rc_model_refit_enabled", False):
        results["rc_model"] = await refit_rc_model(input_data_dict, logger)
        if on_model_done is not None:
            await on_model_done("rc_model", results["rc_model"])
    if optim_conf.get("arx_model_refit_enabled", False):
        results["arx_model"] = await refit_arx_model(input_data_dict, logger)
        if on_model_done is not None:
            await on_model_done("arx_model", results["arx_model"])

    if not results:
        logger.warning(
            "thermal-models-refit: neither rc_model_refit_enabled nor "
            "arx_model_refit_enabled is turned on - nothing to refit."
        )
        return None
    return results


async def tune_enabled_thermal_models(
    input_data_dict: dict,
    logger: logging.Logger,
    on_model_done: Callable[[str, dict | None], Awaitable[None]] | None = None,
) -> dict | None:
    """Tune whichever thermal model(s) actually have a tunable-hyperparameter
    or warm-startable surface AND are enabled - the ARX model (a
    forgetting_factor x ridge grid search) and rc-model (a warm-started,
    cheaper-than-refit re-fit - see tune_rc_model). Both gated on the SAME
    flag tuning shares with their own refit (tuning has identical
    prerequisites to refitting, no separate config flag). Structured as a
    fan-out (not a direct call), mirroring refit_enabled_thermal_models, so
    a future tunable model slots in the same way.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param on_model_done: optional callback awaited right after each
        ENABLED model's own tune call returns - see
        refit_enabled_thermal_models's own on_model_done docstring for why.
    :type on_model_done: Callable[[str, dict | None], Awaitable[None]] | None
    :return: {model_key: result_dict_or_None} for every tunable model whose
        own _enabled flag is set, or None if none are enabled.
    :rtype: dict | None
    """
    optim_conf = input_data_dict["optim_conf"]
    results: dict[str, dict | None] = {}

    if optim_conf.get("rc_model_refit_enabled", False):
        results["rc_model"] = await tune_rc_model(input_data_dict, logger)
        if on_model_done is not None:
            await on_model_done("rc_model", results["rc_model"])
    if optim_conf.get("arx_model_refit_enabled", False):
        results["arx_model"] = await tune_arx_model(input_data_dict, logger)
        if on_model_done is not None:
            await on_model_done("arx_model", results["arx_model"])

    if not results:
        logger.warning("thermal-models-tune called but no tunable thermal model is enabled")
        return None
    return results


def _split_rooms_by_time(
    dfs: dict[str, pd.DataFrame], split1, split2
) -> tuple[dict, dict, dict]:
    """Chronological train/val/test split of a {room_name: df} mapping on
    shared timestamp boundaries - shared by refit_arx_model's own main val
    split and any future hyperparameter search reusing the same data."""
    return (
        {n: d[d.index < split1] for n, d in dfs.items()},
        {n: d[(d.index >= split1) & (d.index < split2)] for n, d in dfs.items()},
        {n: d[d.index >= split2] for n, d in dfs.items()},
    )


def _open_loop_windows(n_total: int, horizon_steps: int) -> list[tuple[int, int]]:
    """Non-overlapping [start, end) row ranges of length horizon_steps
    spanning a holdout series of n_total rows - shared by _make_arx_model_scorer
    and the physics-baseline comparison in refit_arx_model so all ARX-model
    scoring uses an identical, consistent windowing. Drops a short trailing
    remainder (< half a horizon) rather than scoring it as its own tiny,
    noisy window. Degrades to a single [0, n_total) window when
    n_total <= horizon_steps.
    """
    windows = [
        (start, min(start + horizon_steps, n_total)) for start in range(0, n_total, horizon_steps)
    ]
    if len(windows) > 1 and (windows[-1][1] - windows[-1][0]) < horizon_steps / 2:
        windows.pop()
    return windows


def _make_arx_model_scorer(electric_only: bool, neighbor_map, horizon_steps: int):
    """Returns a _fit_and_score(model, df_house_fit, rooms_fit, df_house_eval,
    rooms_eval, collect_series=False) -> dict closure bound to this call's
    electric_only/neighbor_map/horizon_steps - fits model on the fit split,
    then scores it open-loop (via _open_loop_windows) on the eval split.
    This is the correctness-sensitive core (open-loop windowing, per-room
    MAE, residual-std) that must not be duplicated elsewhere.
    """
    from emhass.thermal.arx_model import ArxModel

    def _fit_and_score(
        model: ArxModel,
        df_house_fit: pd.DataFrame,
        rooms_fit: dict[str, pd.DataFrame],
        df_house_eval: pd.DataFrame,
        rooms_eval: dict[str, pd.DataFrame],
        collect_series: bool = False,
    ) -> dict:
        model.fit(
            df_house_fit,
            rooms_fit,
            df_house_fit["electric_power"].to_numpy(),
            None if electric_only else df_house_fit["gas_consumption"].to_numpy(),
            neighbor_map,
        )
        elec_residual_chunks = []
        gas_residual_chunks = []
        room_residual_chunks: dict[str, list] = {name: [] for name in rooms_eval}
        room_pred_chunks: dict[str, list] = (
            {name: [] for name in rooms_eval} if collect_series else {}
        )
        room_actual_chunks: dict[str, list] = (
            {name: [] for name in rooms_eval} if collect_series else {}
        )
        elec_pred_chunks: list = []
        elec_actual_chunks: list = []
        gas_pred_chunks: list = []
        gas_actual_chunks: list = []
        for start, end in _open_loop_windows(len(df_house_eval), horizon_steps):
            chunk_house = df_house_eval.iloc[start:end]
            chunk_rooms = {name: df.iloc[start:end] for name, df in rooms_eval.items()}
            initial_states = {
                name: float(df["room_temp"].iloc[0]) for name, df in chunk_rooms.items() if len(df)
            }
            pred = model.predict_recursive(chunk_house, chunk_rooms, initial_states)
            elec_residual_chunks.append(
                pred["electric_power"] - chunk_house["electric_power"].to_numpy()
            )
            if not electric_only:
                gas_residual_chunks.append(
                    pred["gas_consumption"] - chunk_house["gas_consumption"].to_numpy()
                )
            if collect_series:
                elec_pred_chunks.append(pd.Series(pred["electric_power"], index=chunk_house.index))
                elec_actual_chunks.append(chunk_house["electric_power"])
                if not electric_only:
                    gas_pred_chunks.append(pd.Series(pred["gas_consumption"], index=chunk_house.index))
                    gas_actual_chunks.append(chunk_house["gas_consumption"])
            for name, df_h in chunk_rooms.items():
                if not len(df_h) or name not in pred["room_temp"]:
                    continue
                room_residual_chunks[name].append(pred["room_temp"][name] - df_h["room_temp"].to_numpy())
                if collect_series:
                    room_pred_chunks[name].append(
                        pd.Series(pred["room_temp"][name], index=df_h.index)
                    )
                    room_actual_chunks[name].append(df_h["room_temp"])

        scores = {
            "electric_mae_w": float(np.mean(np.abs(np.concatenate(elec_residual_chunks)))),
        }
        if not electric_only:
            scores["gas_mae_m3"] = float(np.mean(np.abs(np.concatenate(gas_residual_chunks))))
        room_maes = {}
        room_residual_stds = {}
        for name, chunks in room_residual_chunks.items():
            if not chunks:
                continue
            residuals = np.concatenate(chunks)
            room_maes[name] = float(np.mean(np.abs(residuals)))
            room_residual_stds[name] = float(np.std(residuals))
        scores["room_temp_mae_c"] = room_maes
        scores["room_temp_residual_std_c"] = room_residual_stds
        if collect_series:
            scores["room_temp_pred_series"] = {
                name: pd.concat(chunks).sort_index()
                for name, chunks in room_pred_chunks.items()
                if chunks
            }
            scores["room_temp_actual_test_series"] = {
                name: pd.concat(chunks).sort_index()
                for name, chunks in room_actual_chunks.items()
                if chunks
            }
            scores["electric_pred_series"] = pd.concat(elec_pred_chunks).sort_index()
            scores["electric_actual_test_series"] = pd.concat(elec_actual_chunks).sort_index()
            if not electric_only:
                scores["gas_pred_series"] = pd.concat(gas_pred_chunks).sort_index()
                scores["gas_actual_test_series"] = pd.concat(gas_actual_chunks).sort_index()
        return scores

    return _fit_and_score


async def _prepare_arx_model_fit_data(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Data-preparation preamble for refit_arx_model: config/sensor
    validation, historical data retrieval, per-room dataframe construction,
    and the 70/15/15 chronological train/val/test split.

    Scoped-down from the fork's own version in this port: does not attempt
    opening/blind retroactive EM-relabeling or the HA opening-confirmation
    loop (both not ported yet) - window_entity_map/door_entity_map/
    infer_additional_opening/infer_additional_blind are still resolved and
    returned (so the shape matches, and a room's real window/door/blind
    history still flows into opening_open/door_open/blind_position columns
    below when configured), but nothing here attempts to INFER those
    signals for a room with no sensor at all.

    :return: None on disabled/misconfigured/insufficient data (already
        logged), else a dict with electric_only, df_raw, dfs_by_room,
        neighbor_map, forgetting_factor, ridge, dt_hours, n_rows,
        window_days, horizon_steps, split1, split2, df_house_train,
        df_house_val, df_house_test, window_entity_map, door_entity_map,
        blind_entity_map, infer_additional_opening, infer_additional_blind.
    :rtype: dict | None
    """
    optim_conf = input_data_dict["optim_conf"]
    retrieve_hass_conf = input_data_dict["retrieve_hass_conf"]
    rh = input_data_dict["rh"]

    if not optim_conf.get("arx_model_refit_enabled", False):
        logger.debug("arx-model-refit: disabled (arx_model_refit_enabled=False)")
        return None
    if not retrieve_hass_conf.get("use_influxdb", False):
        logger.error(
            "arx-model-refit: use_influxdb is not enabled. The refit window "
            "(arx_model_refit_window_days) is normally far longer than Home "
            "Assistant's own recorder retention - configure InfluxDB rather than risk "
            "silently fitting on a truncated REST window."
        )
        return None

    electric_only = not str(retrieve_hass_conf.get("heatpump_gas_meter_sensor", "") or "").strip()

    sensor_map: dict[str, str] = {}
    for conf_key in _ARX_MODEL_REQUIRED_SENSORS:
        entity_id = retrieve_hass_conf.get(conf_key, "")
        if not entity_id:
            logger.error("arx-model-refit: %s is not configured", conf_key)
            return None
        sensor_map[entity_id] = _ARX_MODEL_SENSOR_COLUMN_MAP[conf_key]
    for conf_key, column in _ARX_MODEL_SENSOR_COLUMN_MAP.items():
        if conf_key in _ARX_MODEL_REQUIRED_SENSORS:
            continue
        entity_id = retrieve_hass_conf.get(conf_key, "")
        if entity_id:
            sensor_map[entity_id] = column
        else:
            logger.warning(
                "arx-model-refit: %s is not configured - '%s' will use its "
                "static default for this refit.",
                conf_key,
                column,
            )
    if not electric_only:
        gas_entity = retrieve_hass_conf.get("heatpump_gas_meter_sensor", "")
        sensor_map[gas_entity] = "gas_consumption"

    room_entity_map = _resolve_room_temp_entity_map(optim_conf, retrieve_hass_conf)
    if not room_entity_map:
        logger.error(
            "arx-model-refit: no rooms with a configured heatpump_room_temp_sensors entry"
        )
        return None

    blind_entity_map = _resolve_room_blind_entity_map(optim_conf, retrieve_hass_conf)
    window_entity_map = _resolve_room_window_entity_map(optim_conf, retrieve_hass_conf)
    door_entity_map = _resolve_room_door_entity_map(optim_conf, retrieve_hass_conf)

    _infer_additional_room_names = [
        str(n).strip() for n in (optim_conf.get("heatpump_room_names", []) or [])
    ]
    _opening_infer_additional_list = optim_conf.get("heatpump_room_opening_infer_additional", []) or []
    _blind_infer_additional_list = optim_conf.get("heatpump_room_blind_infer_additional", []) or []
    infer_additional_opening = {
        name: bool(_opening_infer_additional_list[i])
        for i, name in enumerate(_infer_additional_room_names)
        if name and i < len(_opening_infer_additional_list)
    }
    infer_additional_blind = {
        name: bool(_blind_infer_additional_list[i])
        for i, name in enumerate(_infer_additional_room_names)
        if name and i < len(_blind_infer_additional_list)
    }

    window_days = int(
        optim_conf.get("arx_model_refit_window_days", "") or optim_conf.get("heatpump_refit_window_days", 180)
    )
    days_list = utils.get_days_list(window_days)
    all_entities = list(
        dict.fromkeys(
            [
                *sensor_map.keys(),
                *room_entity_map.values(),
                *blind_entity_map.values(),
                *window_entity_map.values(),
                *door_entity_map.values(),
            ]
        )
    )
    if not await rh.get_data(days_list, all_entities):
        logger.error("arx-model-refit: failed to retrieve history from Home Assistant/InfluxDB")
        return None

    df_raw = rh.df_final.rename(columns=sensor_map)
    df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()]
    df_raw = await _fill_missing_weather_from_open_meteo(
        df_raw,
        retrieve_hass_conf,
        days_list,
        {"outdoor_temp", "wind_speed", "dni", "dhi"},
        input_data_dict["fcst"],
        logger,
    )
    required_cols = ["electric_power", "heatpump_duty"]
    if not electric_only:
        required_cols.append("gas_consumption")
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        logger.error(
            "arx-model-refit: no data retrieved for required column(s): %s",
            ", ".join(missing),
        )
        return None
    df_raw = df_raw.dropna(subset=required_cols)
    n_rows = len(df_raw)
    if n_rows < _ARX_MODEL_MIN_ROWS:
        logger.error(
            "arx-model-refit: only %d complete data points retrieved over %d "
            "days (need at least %d) - aborting rather than fitting on too little data.",
            n_rows,
            window_days,
            _ARX_MODEL_MIN_ROWS,
        )
        return None

    from emhass.thermal.thermal_mass_physics import _infer_timestep_hours

    dt_hours = _infer_timestep_hours(df_raw.index)
    df_raw["electric_power"] = utils.resolve_incremental_series(
        df_raw["electric_power"], "electric_power", logger, rate_dt_hours=dt_hours
    )
    if not electric_only:
        df_raw["gas_consumption"] = utils.resolve_incremental_series(
            df_raw["gas_consumption"], "gas_consumption", logger
        )

    # No P_deferrable dispatch history exists to compute a real per-room/
    # aggregate duty for training - fall back to the single whole-house
    # heatpump_duty column for both each room's own duty and the shared
    # group_duty confound-control feature. An explicit, accepted v1 limitation.
    df_raw = df_raw.assign(group_duty=df_raw["heatpump_duty"])

    solar_angles = Forecast.compute_solar_angles(
        df_raw,
        latitude=float(retrieve_hass_conf["Latitude"]),
        longitude=float(retrieve_hass_conf["Longitude"]),
    )
    alt_rad = np.radians(solar_angles["solar_elevation"].to_numpy(dtype=float))
    az_rad = np.radians(solar_angles["solar_azimuth"].to_numpy(dtype=float))
    df_raw["sun_alt_sin"] = np.sin(alt_rad)
    df_raw["sun_az_sin"] = np.sin(az_rad)
    df_raw["sun_az_cos"] = np.cos(az_rad)

    dfs_by_room: dict[str, pd.DataFrame] = {}
    for name, entity_id in room_entity_map.items():
        if entity_id not in rh.df_final.columns:
            logger.warning(
                "arx-model-refit: no data retrieved for room %s (%s) - skipped.",
                name,
                entity_id,
            )
            continue
        df_room = df_raw.assign(room_temp=rh.df_final[entity_id].reindex(df_raw.index))
        blind_entity_id = blind_entity_map.get(name)
        if blind_entity_id and blind_entity_id in rh.df_final.columns:
            df_room = df_room.assign(
                blind_position=rh.df_final[blind_entity_id].reindex(df_raw.index)
            )

        window_entity_id = window_entity_map.get(name)
        door_entity_id = door_entity_map.get(name)
        opening_series = None
        if window_entity_id and window_entity_id in rh.df_final.columns:
            opening_series = (
                rh.df_final[window_entity_id].reindex(df_raw.index) >= 0.5
            ).astype(float)
        if door_entity_id and door_entity_id in rh.df_final.columns:
            door_series = (rh.df_final[door_entity_id].reindex(df_raw.index) >= 0.5).astype(float)
            opening_series = (
                door_series if opening_series is None else np.maximum(opening_series, door_series)
            )
            df_room = df_room.assign(door_open=door_series)
        if opening_series is not None:
            df_room = df_room.assign(opening_open=opening_series)

        df_room = df_room.dropna(subset=["room_temp"])
        if len(df_room) < _ARX_MODEL_MIN_ROWS:
            logger.warning(
                "arx-model-refit: room %s has only %d complete temperature "
                "data points (need at least %d) - skipped.",
                name,
                len(df_room),
                _ARX_MODEL_MIN_ROWS,
            )
            continue
        dfs_by_room[name] = df_room

    if not dfs_by_room:
        logger.error("arx-model-refit: no room has enough temperature history to fit")
        return None

    if optim_conf.get("arx_model_coupling_enabled", True):
        neighbor_map = {
            name: [n for n in neighbors if n in dfs_by_room]
            for name, neighbors in _parse_room_neighbor_map(optim_conf).items()
            if name in dfs_by_room
        }
    else:
        neighbor_map = dict.fromkeys(dfs_by_room, [])

    forgetting_factor = float(optim_conf.get("arx_model_forgetting_factor", 0.995))
    ridge = float(optim_conf.get("arx_model_ridge", 10.0))

    i_train_end = max(1, int(round(n_rows * 0.70)))
    i_val_end = max(i_train_end + 1, int(round(n_rows * 0.85)))
    split1, split2 = df_raw.index[i_train_end], df_raw.index[min(i_val_end, n_rows - 1)]
    df_house_train = df_raw[df_raw.index < split1]
    df_house_val = df_raw[(df_raw.index >= split1) & (df_raw.index < split2)]
    df_house_test = df_raw[df_raw.index >= split2]
    if len(df_house_val) < 10:
        logger.error(
            "arx-model-refit: too few validation rows (%d) after a 70/15/15 "
            "chronological split of %d rows - aborting.",
            len(df_house_val),
            n_rows,
        )
        return None

    delta_forecast = optim_conf.get("delta_forecast_daily", pd.Timedelta(days=1))
    if isinstance(delta_forecast, (int, float)):
        delta_forecast = pd.Timedelta(days=delta_forecast)
    horizon_steps = max(1, int(round(delta_forecast / pd.Timedelta(hours=dt_hours))))

    return {
        "electric_only": electric_only,
        "df_raw": df_raw,
        "dfs_by_room": dfs_by_room,
        "neighbor_map": neighbor_map,
        "forgetting_factor": forgetting_factor,
        "ridge": ridge,
        "dt_hours": dt_hours,
        "n_rows": n_rows,
        "window_days": window_days,
        "horizon_steps": horizon_steps,
        "split1": split1,
        "split2": split2,
        "df_house_train": df_house_train,
        "df_house_val": df_house_val,
        "df_house_test": df_house_test,
        "window_entity_map": window_entity_map,
        "door_entity_map": door_entity_map,
        "blind_entity_map": blind_entity_map,
        "infer_additional_opening": infer_additional_opening,
        "infer_additional_blind": infer_additional_blind,
    }


def _timestep_index_from_timestamp(
    ts: pd.Timestamp, horizon_start: pd.Timestamp, time_step: pd.Timedelta
) -> int:
    """Convert an absolute timestamp into a timestep index relative to
    horizon_start (the first timestamp of this solve's forecast horizon),
    clamped at 0. Used to re-express a persisted manual-load commitment
    (an absolute committed_start_iso) in the relative indexing that
    start_timesteps_of_each_deferrable_load/end_timesteps_of_each_deferrable_load
    expect - necessary on every re-solve since the horizon rolls forward.
    """
    if ts.tzinfo is None:
        ts = ts.tz_localize(UTC)
    else:
        ts = ts.tz_convert(UTC)
    hs = horizon_start
    if hs.tzinfo is None:
        hs = hs.tz_localize(UTC)
    else:
        hs = hs.tz_convert(UTC)
    return max(0, int(round((ts - hs) / time_step)))


def _next_deadline_timestamp(deadline_hour: str, horizon_start: pd.Timestamp) -> pd.Timestamp | None:
    """Resolve a "HH:MM" deadline into the next absolute occurrence at/after
    horizon_start (today's date at that time, or tomorrow's if today's has
    already passed). Returns None for an unset/unparseable deadline.
    """
    try:
        hour_str, minute_str = str(deadline_hour).split(":")[:2]
        hour, minute = int(hour_str), int(minute_str)
    except (ValueError, AttributeError):
        return None
    candidate = horizon_start.normalize() + pd.Timedelta(hours=hour, minutes=minute)
    if candidate <= horizon_start:
        candidate += pd.Timedelta(days=1)
    return candidate


async def _apply_manual_load_runtime_overrides(input_data_dict: dict, logger: logging.Logger) -> None:
    """Live per-cycle handling for manually-committed loads (washer/dishwasher
    with only a physical delay-start timer, see manual_load_enabled): reads
    each load's "ready" input_boolean and optional confirmation power sensor
    via a direct RetrieveHass.get_current_state() REST call (deliberately not
    routed through use_influxdb - a current-value lookup is the wrong fit for
    a historical-data backend, and depends on the user's InfluxDB integration
    actually recording that entity's domain, which many setups don't for
    input_boolean/switch helpers), manages the persisted commitment
    (data/manual_load_commitments.json) lifecycle, and mutates optim_conf's
    runtime-only deferrable-load keys (operating_hours_of_each_deferrable_load /
    start_timesteps_of_each_deferrable_load / end_timesteps_of_each_deferrable_load)
    in place.

    A load with an existing future commitment is pinned to the exact window
    already shown to the user - a re-optimization must never move it. A load
    that's ready but not yet committed gets a flexible window (optionally
    bounded by manual_load_deadline_hour) so the solver can find one; the
    actual chosen start is persisted as a new commitment after the solve (see
    _maybe_record_manual_load_commitments in publish_data).
    """
    params = input_data_dict["params"]
    optim_conf = params.get("optim_conf", {})
    passed_data = params.get("passed_data", {})
    manual_load_indices = passed_data.get("manual_load_indices", {})
    if not manual_load_indices:
        return

    fcst = input_data_dict.get("fcst")
    forecast_dates = getattr(fcst, "forecast_dates", None) if fcst is not None else None
    if forecast_dates is None or len(forecast_dates) == 0:
        return
    horizon_start = forecast_dates[0]
    horizon_len = len(forecast_dates)

    time_step = params.get("retrieve_hass_conf", {}).get(
        "optimization_time_step", pd.to_timedelta(30, "min")
    )
    if isinstance(time_step, int | float):
        time_step = pd.to_timedelta(time_step, "minutes")
    step_hours = time_step / pd.Timedelta(hours=1)
    if step_hours <= 0:
        return

    rh = input_data_dict["rh"]

    emhass_conf = input_data_dict["emhass_conf"]
    commitments = await load_json_blob(
        emhass_conf, "manual_load_commitments.json", logger, default={}
    )
    if not isinstance(commitments, dict):
        commitments = {}
    commitments_changed = False

    num_def_loads = optim_conf.get("number_of_deferrable_loads", 0)
    op_hours = optim_conf.setdefault(
        "operating_hours_of_each_deferrable_load", [0] * num_def_loads
    )
    start_ts_list = optim_conf.setdefault(
        "start_timesteps_of_each_deferrable_load", [0] * num_def_loads
    )
    end_ts_list = optim_conf.setdefault(
        "end_timesteps_of_each_deferrable_load", [0] * num_def_loads
    )

    now = pd.Timestamp.now(tz=UTC)
    for name, load_info in manual_load_indices.items():
        k = load_info["k"]
        if k >= len(op_hours):
            continue

        commitment = commitments.get(name)
        committed_start = None
        if isinstance(commitment, dict) and commitment.get("committed_start_iso"):
            try:
                committed_start = pd.Timestamp(commitment["committed_start_iso"])
                committed_start = (
                    committed_start.tz_localize(UTC)
                    if committed_start.tzinfo is None
                    else committed_start.tz_convert(UTC)
                )
            except (ValueError, TypeError):
                committed_start = None

        # --- Clear a commitment once it's actually satisfied ---
        if committed_start is not None:
            duration_h = float(load_info.get("duration_hours", 0.0) or 0.0)
            confirm_sensor = load_info.get("confirm_power_sensor", "")
            cleared = False
            if confirm_sensor:
                confirm_value = await rh.get_current_state(confirm_sensor)
                nominal_power = float(load_info.get("nominal_power", 0.0) or 0.0)
                threshold = max(0.1 * nominal_power, 20.0)
                if confirm_value is not None and confirm_value >= threshold:
                    cleared = True
                    logger.info(
                        "Manual load '%s' confirmed running via %s, clearing commitment",
                        name,
                        confirm_sensor,
                    )
            else:
                # No confirmation sensor available: fall back to a best-effort
                # clear once the committed window plus its duration has fully
                # elapsed (a small grace period absorbs clock/round-trip skew).
                elapsed_deadline = (
                    committed_start + pd.Timedelta(hours=duration_h) + pd.Timedelta(minutes=15)
                )
                if now >= elapsed_deadline:
                    cleared = True
                    logger.info(
                        "Manual load '%s' commitment window elapsed with no confirmation sensor, "
                        "clearing (best-effort)",
                        name,
                    )
            if cleared:
                del commitments[name]
                commitments_changed = True
                committed_start = None

        # --- Apply this cycle's runtime overrides ---
        ready = await rh.get_current_state(load_info.get("ready_sensor", "")) == 1.0
        commitment_idx = None
        if committed_start is not None:
            commitment_idx = _timestep_index_from_timestamp(committed_start, horizon_start, time_step)
            if commitment_idx >= horizon_len:
                commitment_idx = None  # commitment is beyond this solve's horizon

        if not ready and commitment_idx is None:
            op_hours[k] = 0
            start_ts_list[k] = 0
            end_ts_list[k] = 0
            continue

        nominal_power_field = optim_conf.get("nominal_power_of_deferrable_loads", [])
        is_sequence = k < len(nominal_power_field) and isinstance(nominal_power_field[k], list)
        if is_sequence:
            # A learned power profile (e.g. WashData) was resolved for this
            # load this cycle - see _resolve_load_profiles, which runs
            # before this function and already mutated
            # optim_conf["nominal_power_of_deferrable_loads"][k] into a list.
            # The exact-pin mechanism requires end - start == sequence_length
            # exactly for only one candidate start offset to stay feasible,
            # so duration_steps must come from the resolved sequence's own
            # length, not the load's flat operating-hours fallback below.
            sequence_length = len(nominal_power_field[k])
            duration_steps = max(1, sequence_length)
            op_hours[k] = sequence_length  # a step count, not hours - matches the
            # convention _normalize_deferrable_load_categories already uses
            # for program_based loads.
        else:
            duration_h = float(load_info.get("duration_hours", 0.0) or 0.0)
            op_hours[k] = duration_h
            duration_steps = max(1, ceil(duration_h / step_hours))

        if commitment_idx is not None:
            start_ts_list[k] = commitment_idx
            end_ts_list[k] = commitment_idx + duration_steps
        else:
            start_ts_list[k] = 0
            deadline_hour = load_info.get("deadline_hour", "")
            deadline_ts = _next_deadline_timestamp(deadline_hour, horizon_start) if deadline_hour else None
            end_ts_list[k] = (
                _timestep_index_from_timestamp(deadline_ts, horizon_start, time_step)
                if deadline_ts is not None
                else 0
            )

    optim_conf["operating_hours_of_each_deferrable_load"] = op_hours
    optim_conf["start_timesteps_of_each_deferrable_load"] = start_ts_list
    optim_conf["end_timesteps_of_each_deferrable_load"] = end_ts_list

    # input_data_dict["params"]["optim_conf"] (this function's `optim_conf`) is a
    # separate object from input_data_dict["optim_conf"] (what Optimization.optim_conf
    # actually is). The MILP path is unaffected - naive_mpc_optim re-reads these same
    # three keys from the params copy and passes them as explicit def_total_hours/
    # def_start_timestep/def_end_timestep kwargs - but optimization_minlp.py has no such
    # passthrough and reads self.optim_conf directly, so without this mirroring it never
    # sees a "not ready" load's hours clamped to 0 and force-schedules it anyway.
    top_optim_conf = input_data_dict.get("optim_conf")
    if isinstance(top_optim_conf, dict):
        top_optim_conf["operating_hours_of_each_deferrable_load"] = list(op_hours)
        top_optim_conf["start_timesteps_of_each_deferrable_load"] = list(start_ts_list)
        top_optim_conf["end_timesteps_of_each_deferrable_load"] = list(end_ts_list)

    if commitments_changed:
        await save_json_blob(emhass_conf, "manual_load_commitments.json", commitments, logger)


def _build_room_blind_positions(input_data_dict: dict, logger: logging.Logger) -> list | None:
    """Build the per-load room_blind_positions override list from live HA
    sensor data (heatpump_room_blind_sensors). Returns None if no rooms are
    in use, otherwise a list of length number_of_deferrable_loads with None
    everywhere except room indices, where it holds the latest real sensor
    value (clipped to [0,1] - a raw HA cover.* entity's native position is
    often 0-100 and/or the opposite polarity, see heatpump_room_blind_sensors's
    own param_definitions.json description; this is a defensive safety net,
    not a fix).

    Only room loads get a value - the whole-house heat pump dispatch load
    has no window/blind concept of its own.
    """
    params = input_data_dict["params"]
    optim_conf = params["optim_conf"]
    retrieve_hass_conf = params.get("retrieve_hass_conf", {})
    passed_data = params.get("passed_data", {})
    room_load_indices = passed_data.get("room_load_indices", {})
    if not room_load_indices:
        return None

    num_def_loads = optim_conf.get("number_of_deferrable_loads", 0)
    room_blind_positions: list = [None] * num_def_loads
    rh = input_data_dict["rh"]
    df_final = getattr(rh, "df_final", None)
    if df_final is None:
        return room_blind_positions

    def _latest_sensor_value(entity_id: str) -> float | None:
        if not entity_id or entity_id not in df_final.columns:
            return None
        series = df_final[entity_id].dropna()
        if series.empty:
            return None
        try:
            return float(series.iloc[-1])
        except (TypeError, ValueError):
            return None

    room_names = optim_conf.get("heatpump_room_names", []) or []
    room_blind_sensors = retrieve_hass_conf.get("heatpump_room_blind_sensors", []) or []
    for name, k in room_load_indices.items():
        if k >= len(room_blind_positions):
            continue
        if name not in room_names:
            continue
        i = room_names.index(name)
        entity_id = room_blind_sensors[i] if i < len(room_blind_sensors) else None
        value = _latest_sensor_value(entity_id)
        if value is None:
            continue
        if value < 0.0 or value > 1.0:
            logger.warning(
                "Room %s: blind position sensor value %.3f is outside [0, 1] - clipping. "
                "See heatpump_room_blind_sensors's description for the expected 0(open)-1(closed) "
                "convention; a raw Home Assistant cover entity likely needs normalizing first.",
                name,
                value,
            )
        room_blind_positions[k] = min(1.0, max(0.0, value))

    return room_blind_positions


async def refit_arx_model(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Refit the multi-room self-learning physics model (RLS, online-adaptive
    linear regression predicting electric power, gas consumption, and every
    configured room's own temperature) against fresh Home Assistant history,
    and deploy it for live arx_model dispatch (heatpump_dispatch_model=arx_model)
    to use.

    Scoped-down from the fork's own version in this port: does not run the
    opt-in retroactive opening/blind EM-relabeling passes or the HA
    opening-confirmation loop (none ported yet) - a room with no real
    window/door/blind sensor simply fits without those features, same as
    today. The declared-neighbor coupling fit and the undeclared-neighbor
    candidate-coupling probe are both ported and functional.

    See emhass.thermal.arx_model.ArxModel for the model itself.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :return: A summary dict for the web UI, or None when disabled/failed
    :rtype: dict | None
    """
    optim_conf = input_data_dict["optim_conf"]
    emhass_conf = input_data_dict["emhass_conf"]

    prep = await _prepare_arx_model_fit_data(input_data_dict, logger)
    if prep is None:
        return None
    electric_only = prep["electric_only"]
    df_raw = prep["df_raw"]
    dfs_by_room = prep["dfs_by_room"]
    neighbor_map = prep["neighbor_map"]
    forgetting_factor = prep["forgetting_factor"]
    ridge = prep["ridge"]
    dt_hours = prep["dt_hours"]
    n_rows = prep["n_rows"]
    window_days = prep["window_days"]
    horizon_steps = prep["horizon_steps"]
    split1 = prep["split1"]
    split2 = prep["split2"]
    df_house_train = prep["df_house_train"]
    df_house_val = prep["df_house_val"]
    df_house_test = prep["df_house_test"]

    from emhass.thermal.arx_model import ArxModel

    rooms_train, rooms_val, rooms_test = _split_rooms_by_time(dfs_by_room, split1, split2)

    _fit_and_score = _make_arx_model_scorer(electric_only, neighbor_map, horizon_steps)

    def _score_physics_baseline_room_maes(rooms_eval: dict[str, pd.DataFrame]) -> dict[str, float]:
        """What the physics/simple thermal_battery model (the fallback a
        room takes when self-learning dispatch isn't attached) would have
        predicted for each room's own temperature, over the SAME window/
        starting point and the SAME open-loop windowing the self-learning
        model is scored on above - used so a room's fitted dispatch
        coefficients only ever get deployed where they're a genuine
        improvement over the fallback, not just individually "good enough".
        """
        room_names_list = [str(n).strip() for n in (optim_conf.get("heatpump_room_names", []) or [])]
        room_volumes_list = optim_conf.get("heatpump_room_volume", []) or []
        room_supply_list = optim_conf.get("heatpump_room_supply_temperature", []) or []
        room_carnot_list = optim_conf.get("heatpump_room_carnot_efficiency", []) or []
        room_power_list = optim_conf.get("heatpump_room_nominal_power", []) or []

        physics_maes: dict[str, float] = {}
        for name, df_h in rooms_eval.items():
            if not len(df_h) or name not in room_names_list:
                continue
            i = room_names_list.index(name)
            nominal_power_w = float(room_power_list[i]) if i < len(room_power_list) else 1500.0
            volume = float(room_volumes_list[i]) if i < len(room_volumes_list) else 15.0
            supply_temperature = float(room_supply_list[i]) if i < len(room_supply_list) else 35.0
            carnot_efficiency = float(room_carnot_list[i]) if i < len(room_carnot_list) else 0.4
            residual_chunks = []
            for start, end in _open_loop_windows(len(df_h), horizon_steps):
                chunk = df_h.iloc[start:end]
                try:
                    trajectory = utils.simulate_physics_room_temperature_trajectory(
                        initial_temp=float(chunk["room_temp"].iloc[0]),
                        duty=chunk["heatpump_duty"].to_numpy(),
                        outdoor_temp=chunk["outdoor_temp"].to_numpy(),
                        nominal_power_w=nominal_power_w,
                        dt_hours=dt_hours,
                        volume=volume,
                        supply_temperature=supply_temperature,
                        carnot_efficiency=carnot_efficiency,
                    )
                except (ValueError, KeyError) as e:
                    logger.warning(
                        "arx-model-refit: could not simulate a physics baseline "
                        "for room %s (%s) - skipping the comparison for this room.", name, e,
                    )
                    residual_chunks = []
                    break
                residual_chunks.append(trajectory - chunk["room_temp"].to_numpy())
            if not residual_chunks:
                continue
            physics_maes[name] = float(np.mean(np.abs(np.concatenate(residual_chunks))))
        return physics_maes

    probe_model = ArxModel(
        forgetting_factor=forgetting_factor, ridge=ridge, electric_only=electric_only
    )
    val_scores = _fit_and_score(probe_model, df_house_train, rooms_train, df_house_val, rooms_val)
    physics_baseline_val_maes = _score_physics_baseline_room_maes(rooms_val)

    max_electric_mae = float(
        optim_conf.get("arx_model_refit_max_electric_mae_w", "")
        or optim_conf.get("heatpump_refit_max_electric_mae_w", 150.0)
    )
    max_gas_mae = float(
        optim_conf.get("arx_model_refit_max_gas_mae_m3", "")
        or optim_conf.get("heatpump_refit_max_gas_mae_m3", 0.02)
    )

    fit_too_bad = val_scores["electric_mae_w"] > max_electric_mae
    if not electric_only:
        fit_too_bad = fit_too_bad or val_scores["gas_mae_m3"] > max_gas_mae
    # Room temperature has no absolute threshold - a room's own fitted
    # dispatch coefficients are only ever deployed (see dispatch_blob below)
    # when they beat the physics baseline specifically, a per-room decision
    # distinct from whether the whole refit deploys at all.

    result = {
        "electric_only": electric_only,
        "electric_mae_w": val_scores["electric_mae_w"],
        "max_electric_mae_w": max_electric_mae,
        "gas_mae_m3": None if electric_only else val_scores.get("gas_mae_m3"),
        "max_gas_mae_m3": None if electric_only else max_gas_mae,
        "room_temp_mae_c": val_scores["room_temp_mae_c"],
        "room_temp_residual_std_c": val_scores["room_temp_residual_std_c"],
        "room_temp_physics_baseline_mae_c": physics_baseline_val_maes,
        # Honest, held-out test-set report - populated below, only once the
        # val-based gate has already decided to deploy. NEVER used to gate
        # anything.
        "electric_test_mae_w": None,
        "gas_test_mae_m3": None,
        "room_temp_test_mae_c": {},
        "room_temp_physics_baseline_test_mae_c": {},
        "room_temp_test_plot_df": {},
        "electric_test_plot_df": {},
        "gas_test_plot_df": {},
        "rooms_using_self_learning_dispatch": [],
        "n_rows": n_rows,
        "n_rooms": len(dfs_by_room),
        "window_days": window_days,
        "candidate_couplings": [],
    }
    if fit_too_bad:
        logger.error(
            "arx-model-refit: whole-house fit quality below threshold "
            "(electric_mae_w=%.2f, gas_mae_m3=%s) - keeping the previously deployed "
            "model, not overwriting. Per-room temperature MAEs (self-learning vs. "
            "physics baseline): %s vs. %s.",
            val_scores["electric_mae_w"],
            "n/a" if electric_only else f"{val_scores.get('gas_mae_m3'):.5f}",
            val_scores["room_temp_mae_c"],
            physics_baseline_val_maes,
        )
        result["deployed"] = False
        return result

    # Honest held-out test MAE: refit on train+val (never on test itself)
    # and score once on the test split - reported purely for visibility,
    # never fed back into the deploy gate or the per-room dispatch decision
    # above (both already used val).
    if len(df_house_test) >= 10:
        df_house_trainval = df_raw[df_raw.index < split2]
        rooms_trainval = {n: d[d.index < split2] for n, d in dfs_by_room.items()}
        trainval_model = ArxModel(
            forgetting_factor=forgetting_factor, ridge=ridge, electric_only=electric_only
        )
        test_scores = _fit_and_score(
            trainval_model, df_house_trainval, rooms_trainval, df_house_test, rooms_test,
            collect_series=True,
        )
        physics_baseline_test_maes = _score_physics_baseline_room_maes(rooms_test)
        result["electric_test_mae_w"] = test_scores["electric_mae_w"]
        if not electric_only:
            result["gas_test_mae_m3"] = test_scores.get("gas_mae_m3")
        result["room_temp_test_mae_c"] = test_scores["room_temp_mae_c"]
        result["room_temp_physics_baseline_test_mae_c"] = physics_baseline_test_maes

        for room_name, pred_series in test_scores.get("room_temp_pred_series", {}).items():
            actual_train = rooms_trainval[room_name]["room_temp"]
            actual_test = test_scores["room_temp_actual_test_series"][room_name]
            plot_index = actual_train.index.union(actual_test.index).union(pred_series.index)
            df_plot = pd.DataFrame(index=plot_index, columns=["train", "test", "pred"], dtype=float)
            df_plot.loc[actual_train.index, "train"] = actual_train.to_numpy()
            df_plot.loc[actual_test.index, "test"] = actual_test.to_numpy()
            df_plot.loc[pred_series.index, "pred"] = pred_series.to_numpy()
            result["room_temp_test_plot_df"][room_name] = df_plot

        def _build_test_plot_df(actual_train: pd.Series, actual_test: pd.Series, pred_test: pd.Series) -> pd.DataFrame:
            plot_index = actual_train.index.union(actual_test.index).union(pred_test.index)
            df_plot_qty = pd.DataFrame(index=plot_index, columns=["train", "test", "pred"], dtype=float)
            df_plot_qty.loc[actual_train.index, "train"] = actual_train.to_numpy()
            df_plot_qty.loc[actual_test.index, "test"] = actual_test.to_numpy()
            df_plot_qty.loc[pred_test.index, "pred"] = pred_test.to_numpy()
            return df_plot_qty

        result["electric_test_plot_df"]["house"] = _build_test_plot_df(
            df_house_trainval["electric_power"],
            test_scores["electric_actual_test_series"],
            test_scores["electric_pred_series"],
        )
        if not electric_only:
            result["gas_test_plot_df"]["house"] = _build_test_plot_df(
                df_house_trainval["gas_consumption"],
                test_scores["gas_actual_test_series"],
                test_scores["gas_pred_series"],
            )
        logger.info(
            "arx-model-refit: honest held-out test MAE (retrained on "
            "train+val, NEVER used for any deploy decision) - electric=%.2fW "
            "room_temp=%s vs physics %s",
            test_scores["electric_mae_w"],
            test_scores["room_temp_mae_c"],
            physics_baseline_test_maes,
        )
    else:
        logger.warning(
            "arx-model-refit: too few test rows (%d) for an honest test "
            "report - skipping (the deploy decision above is unaffected).",
            len(df_house_test),
        )

    final_model = ArxModel(
        forgetting_factor=forgetting_factor, ridge=ridge, electric_only=electric_only
    )
    final_model.fit(
        df_raw,
        dfs_by_room,
        df_raw["electric_power"].to_numpy(),
        None if electric_only else df_raw["gas_consumption"].to_numpy(),
        neighbor_map,
    )
    deployed = await save_pickle_blob(
        emhass_conf, "arx_model.pkl", final_model, logger, keep_previous=True
    )
    result["deployed"] = deployed

    if deployed:
        # Save the learned coupling coefficients as their own small,
        # human-readable blob (independent of the pickled model itself) so
        # _append_room_thermal_loads can load just this at config-build time
        # without unpickling the whole model - only consulted at all when
        # arx_model_coupling_source == "auto_dispatch" (default
        # "informational" never reads this file).
        room_names = optim_conf.get("heatpump_room_names", []) or []
        room_volumes = optim_conf.get("heatpump_room_volume", []) or []
        room_thermal_mass_kj_per_k = {}
        for i, name in enumerate(room_names):
            name = str(name).strip()
            if not name or name not in dfs_by_room:
                continue
            volume = float(room_volumes[i]) if i < len(room_volumes) else 15.0
            room_thermal_mass_kj_per_k[name] = 2400.0 * 0.88 * max(0.05, volume)
        coupling_coefficients = final_model.coupling_coefficients_kw_per_k(
            room_thermal_mass_kj_per_k, dt_hours
        )
        coupling_blob = {
            "pairs": [
                {"room_a": pair[0], "room_b": pair[1], "conductance_kw_per_k": g}
                for pair, g in coupling_coefficients.items()
            ],
            "fitted_at_iso": pd.Timestamp.now(tz=UTC).isoformat(),
            "dt_hours": dt_hours,
        }
        await save_json_blob(emhass_conf, "arx_model_coupling.json", coupling_blob, logger)

        # Per-room dispatch coefficients (opt-in globally, see
        # heatpump_dispatch_model=arx_model): a small, human-readable
        # serialization of every room's OWN fitted temperature-recurrence
        # coefficients - utils.py::_append_room_thermal_loads loads this and
        # attaches it to a flagged room's thermal_battery config, and
        # optimization.py uses it as that room's actual dispatch equation.
        #
        # Per-room hard requirement: a room's own fitted equation is only
        # included here when it actually beats the physics/simple model's
        # own MAE for that same room over the same holdout window - a room
        # that doesn't clear this bar is simply left out of "rooms" below,
        # so utils.py::_append_room_thermal_loads treats it exactly like "no
        # fitted model yet" and falls back to the physics/simple model.
        dispatch_rooms = {}
        for room_name, room_model in final_model.room_models_.items():
            self_mae = val_scores["room_temp_mae_c"].get(room_name)
            physics_mae = physics_baseline_val_maes.get(room_name)
            if self_mae is None or physics_mae is None:
                logger.warning(
                    "arx-model-refit: room %s has no comparable holdout score "
                    "(self-learning or physics-baseline MAE missing) - not deploying "
                    "dispatch coefficients for this room this refit.",
                    room_name,
                )
                continue
            if self_mae >= physics_mae:
                logger.info(
                    "arx-model-refit: room %s's fitted model (MAE=%.3f°C) does not "
                    "beat the physics/simple baseline (MAE=%.3f°C) for this room - dispatch stays "
                    "on the physics/simple model, not deployed as self-learning dispatch.",
                    room_name, self_mae, physics_mae,
                )
                continue
            dispatch_rooms[room_name] = {
                "feature_names": list(room_model.feature_names),
                "theta": [float(c) for c in room_model.theta_temp],
                "neighbors": list(room_model.neighbors),
                "residual_std_c": val_scores["room_temp_residual_std_c"].get(room_name),
            }
        result["rooms_using_self_learning_dispatch"] = list(dispatch_rooms.keys())
        house_elec_blob = (
            {
                "feature_names": list(final_model.house_feature_names_),
                "theta": [float(c) for c in final_model.theta_elec_],
            }
            if final_model.theta_elec_ is not None
            else None
        )
        dispatch_blob = {
            "rooms": dispatch_rooms,
            "house_elec": house_elec_blob,
            "fitted_at_iso": pd.Timestamp.now(tz=UTC).isoformat(),
            "dt_hours": dt_hours,
            "room_temp_mae_c": val_scores["room_temp_mae_c"],
        }
        await save_json_blob(
            emhass_conf,
            "arx_model_room_dispatch_coefficients.json",
            dispatch_blob,
            logger,
            keep_previous=True,
        )

        # Candidate-neighbor suggestions (informational only, never applied
        # automatically): probe every OTHER configured room as a candidate
        # neighbor - not just the ones already declared via
        # heatpump_room_coupled_neighbors - so a real-looking but undeclared
        # relationship can at least be surfaced for a human to consider.
        candidate_couplings: list[dict] = []
        if optim_conf.get("arx_model_coupling_enabled", True) and len(dfs_by_room) > 1:
            declared_pairs = {
                tuple(sorted((name, neighbor)))
                for name, neighbors in neighbor_map.items()
                for neighbor in neighbors
            }
            probe_neighbor_map = {
                name: [other for other in dfs_by_room if other != name] for name in dfs_by_room
            }
            candidate_probe_model = ArxModel(
                forgetting_factor=forgetting_factor, ridge=ridge, electric_only=electric_only
            )
            candidate_probe_model.fit(
                df_raw,
                dfs_by_room,
                df_raw["electric_power"].to_numpy(),
                None if electric_only else df_raw["gas_consumption"].to_numpy(),
                probe_neighbor_map,
            )
            probe_coupling = candidate_probe_model.coupling_coefficients_kw_per_k(
                room_thermal_mass_kj_per_k, dt_hours
            )
            for pair, g in probe_coupling.items():
                if pair in declared_pairs or g <= _CANDIDATE_COUPLING_MIN_KW_PER_K:
                    continue
                candidate_couplings.append(
                    {"room_a": pair[0], "room_b": pair[1], "suggested_conductance_kw_per_k": g}
                )
                logger.info(
                    "arx-model-refit: possible undeclared coupling between "
                    "%s and %s (~%.3f kW/K) - informational only, never applied "
                    "automatically. Add both rooms to each other's "
                    "heatpump_room_coupled_neighbors (with a manual "
                    "heatpump_room_coupling_conductance placeholder) yourself if you "
                    "want to test this pairing.",
                    pair[0],
                    pair[1],
                    g,
                )
            if candidate_couplings:
                await save_json_blob(
                    emhass_conf,
                    "arx_model_coupling_candidates.json",
                    {
                        "candidates": candidate_couplings,
                        "fitted_at_iso": pd.Timestamp.now(tz=UTC).isoformat(),
                        "dt_hours": dt_hours,
                    },
                    logger,
                )
        result["candidate_couplings"] = candidate_couplings

    logger.info(
        "arx-model-refit: deployed=%s electric_only=%s electric_mae_w=%.2f "
        "n_rooms=%d (n_rows=%d, window_days=%d)",
        deployed,
        electric_only,
        val_scores["electric_mae_w"],
        len(dfs_by_room),
        n_rows,
        window_days,
    )
    return result


_ARX_MODEL_TUNE_FF_GRID = [0.95, 0.98, 0.99, 0.995, 0.999]
_ARX_MODEL_TUNE_RIDGE_GRID = [1.0, 3.0, 10.0, 30.0, 100.0]


async def tune_arx_model(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Grid-search forgetting_factor x ridge for the ARX model (25
    candidates - 5x5 - each a cheap RLS fit+open-loop-score via the same
    _fit_and_score scorer refit's own val-scoring probe uses) - picks
    whichever combination minimizes mean per-room room_temp_mae_c on val
    (room-temperature accuracy is what actually matters for dispatch;
    electric/gas MAE are secondary and deliberately not part of the
    objective). Deploys the winner fit on the full data (train+val+test),
    overwriting arx_model.pkl.

    Same optim_conf prerequisites as refit_arx_model (arx_model_refit_enabled,
    use_influxdb, configured sensors) - tuning has identical prerequisites
    to refitting, no separate enable flag.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :return: A summary dict for the web UI, or None when disabled/failed
    :rtype: dict | None
    """
    emhass_conf = input_data_dict["emhass_conf"]

    prep = await _prepare_arx_model_fit_data(input_data_dict, logger)
    if prep is None:
        return None
    electric_only = prep["electric_only"]
    df_raw = prep["df_raw"]
    dfs_by_room = prep["dfs_by_room"]
    neighbor_map = prep["neighbor_map"]
    horizon_steps = prep["horizon_steps"]
    split1 = prep["split1"]
    split2 = prep["split2"]

    from emhass.thermal.arx_model import ArxModel

    rooms_train, rooms_val, _rooms_test = _split_rooms_by_time(dfs_by_room, split1, split2)
    df_house_train = df_raw[df_raw.index < split1]
    df_house_val = df_raw[(df_raw.index >= split1) & (df_raw.index < split2)]
    fit_and_score = _make_arx_model_scorer(electric_only, neighbor_map, horizon_steps)

    def _mean_room_temp_mae(ff: float, ridge: float) -> float:
        candidate = ArxModel(forgetting_factor=ff, ridge=ridge, electric_only=electric_only)
        scores = fit_and_score(candidate, df_house_train, rooms_train, df_house_val, rooms_val)
        return float(np.mean(list(scores["room_temp_mae_c"].values())))

    best: tuple[float, float, float] | None = None  # (mean_val_mae, forgetting_factor, ridge)
    for ff in _ARX_MODEL_TUNE_FF_GRID:
        for ridge in _ARX_MODEL_TUNE_RIDGE_GRID:
            mean_mae = _mean_room_temp_mae(ff, ridge)
            if best is None or mean_mae < best[0]:
                best = (mean_mae, ff, ridge)

    default_mae = _mean_room_temp_mae(0.995, 10.0)
    best_mae, best_ff, best_ridge = best

    final_model = ArxModel(
        forgetting_factor=best_ff, ridge=best_ridge, electric_only=electric_only
    )
    final_model.fit(
        df_raw,
        dfs_by_room,
        df_raw["electric_power"].to_numpy(),
        None if electric_only else df_raw["gas_consumption"].to_numpy(),
        neighbor_map,
    )
    deployed = await save_pickle_blob(emhass_conf, "arx_model.pkl", final_model, logger)

    logger.info(
        "arx-model-tune: best forgetting_factor=%.3f, ridge=%.1f "
        "(val room_temp_mae_c=%.4f, vs. %.4f for the config default) over %d candidates.",
        best_ff,
        best_ridge,
        best_mae,
        default_mae,
        len(_ARX_MODEL_TUNE_FF_GRID) * len(_ARX_MODEL_TUNE_RIDGE_GRID),
    )

    result = {
        "deployed": deployed,
        "best_forgetting_factor": best_ff,
        "best_ridge": best_ridge,
        "best_val_room_temp_mae_c": round(best_mae, 4),
        "default_val_room_temp_mae_c": round(default_mae, 4),
        "n_candidates_tried": len(_ARX_MODEL_TUNE_FF_GRID) * len(_ARX_MODEL_TUNE_RIDGE_GRID),
        "room_temp_test_plot_df": {},
        "electric_test_plot_df": {},
        "gas_test_plot_df": {},
    }

    # Honest held-out test chart: refit on train+val (never on test itself)
    # with the winning hyperparameters, score once on the test split -
    # tuning always deploys its winner, so there's no deploy gate to
    # compute here, just the chart.
    df_house_test = prep["df_house_test"]
    if len(df_house_test) >= 10:
        _, _, rooms_test = _split_rooms_by_time(dfs_by_room, split1, split2)
        df_house_trainval = df_raw[df_raw.index < split2]
        rooms_trainval = {n: d[d.index < split2] for n, d in dfs_by_room.items()}
        trainval_model = ArxModel(
            forgetting_factor=best_ff, ridge=best_ridge, electric_only=electric_only
        )
        test_scores = fit_and_score(
            trainval_model,
            df_house_trainval,
            rooms_trainval,
            df_house_test,
            rooms_test,
            collect_series=True,
        )
        for room_name, pred_series in test_scores.get("room_temp_pred_series", {}).items():
            actual_train = rooms_trainval[room_name]["room_temp"]
            actual_test = test_scores["room_temp_actual_test_series"][room_name]
            plot_index = actual_train.index.union(actual_test.index).union(pred_series.index)
            df_plot = pd.DataFrame(index=plot_index, columns=["train", "test", "pred"], dtype=float)
            df_plot.loc[actual_train.index, "train"] = actual_train.to_numpy()
            df_plot.loc[actual_test.index, "test"] = actual_test.to_numpy()
            df_plot.loc[pred_series.index, "pred"] = pred_series.to_numpy()
            result["room_temp_test_plot_df"][room_name] = df_plot

        def _build_test_plot_df(
            actual_train: pd.Series, actual_test: pd.Series, pred_test: pd.Series
        ) -> pd.DataFrame:
            plot_index = actual_train.index.union(actual_test.index).union(pred_test.index)
            df_plot_qty = pd.DataFrame(
                index=plot_index, columns=["train", "test", "pred"], dtype=float
            )
            df_plot_qty.loc[actual_train.index, "train"] = actual_train.to_numpy()
            df_plot_qty.loc[actual_test.index, "test"] = actual_test.to_numpy()
            df_plot_qty.loc[pred_test.index, "pred"] = pred_test.to_numpy()
            return df_plot_qty

        result["electric_test_plot_df"]["house"] = _build_test_plot_df(
            df_house_trainval["electric_power"],
            test_scores["electric_actual_test_series"],
            test_scores["electric_pred_series"],
        )
        if not electric_only:
            result["gas_test_plot_df"]["house"] = _build_test_plot_df(
                df_house_trainval["gas_consumption"],
                test_scores["gas_actual_test_series"],
                test_scores["gas_pred_series"],
            )

    return result


async def dayahead_forecast_optim(
    input_data_dict: dict,
    logger: logging.Logger,
    save_data_to_file: bool | None = False,
    debug: bool | None = False,
) -> pd.DataFrame:
    """
    Perform a call to the day-ahead optimization routine.

    :param input_data_dict:  A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging object
    :param save_data_to_file: Save optimization results to CSV file
    :type save_data_to_file: bool, optional
    :param debug: A debug option useful for unittests
    :type debug: bool, optional
    :return: The output data of the optimization
    :rtype: pd.DataFrame

    """
    _t0 = _time.monotonic()
    await _apply_manual_load_runtime_overrides(input_data_dict, logger)
    await _resolve_live_room_start_temperatures(input_data_dict, logger)
    await _resolve_live_soc_init(input_data_dict, logger, caller="dayahead-optim")
    soc_init = input_data_dict["params"]["passed_data"].get("soc_init")
    soc_final = input_data_dict["params"]["passed_data"].get("soc_final")
    # Honour the already-incurred billing-period peak under a capacity tariff,
    # same as the MPC path. Without this the dayahead solver treats the peak as 0
    # and minimises the absolute import peak (flat grid), ignoring price arbitrage.
    current_period_peak = input_data_dict["params"]["passed_data"].get("current_period_peak", None)
    logger.info(
        f"Performing day-ahead forecast optimization with soc_init: {soc_init}, soc_final: {soc_final}"
        + (
            f", current_period_peak: {current_period_peak!r}"
            if current_period_peak is not None
            else ""
        )
    )
    # Prepare forecast data with costs, prices, outdoor temp, and GHI
    with stage_timer(input_data_dict["stage_times"], "price_prep", logger):
        df_input_data_dayahead = prepare_forecast_and_weather_data(
            input_data_dict, logger, warn_on_resolution=False
        )
    if isinstance(df_input_data_dayahead, bool) and not df_input_data_dayahead:
        return False
    room_blind_positions = _build_room_blind_positions(input_data_dict, logger)
    # Read-only reuse of whatever naive-mpc-optim most recently persisted for
    # an RC-physics room's own T_mass/T_wall (see _resolve_rc_hidden_state_init's
    # own docstring) - dayahead-optim never persists its own result back (see
    # perform_dayahead_forecast_optim's rc_hidden_state_init docstring), so this
    # is purely a consumer of the rolling MPC loop's own warm-start state.
    rc_hidden_state_init = await _resolve_rc_hidden_state_init(input_data_dict, logger)
    with stage_timer(input_data_dict["stage_times"], "optim_solve", logger):
        opt = input_data_dict["opt"]
        lock = getattr(opt, "_solve_lock", None)
        if lock is not None:
            with lock:
                _apply_cached_opt_runtime_updates(opt, input_data_dict, logger)
                opt_res_dayahead = opt.perform_dayahead_forecast_optim(
                    df_input_data_dayahead,
                    input_data_dict["p_pv_forecast"],
                    input_data_dict["p_load_forecast"],
                    soc_init=soc_init,
                    soc_final=soc_final,
                    current_period_peak=current_period_peak,
                    stage_times=input_data_dict["stage_times"],
                    p_pv_plants=input_data_dict.get("p_pv_plants"),
                    pv_plant_inverters=input_data_dict.get("pv_plant_inverters"),
                    room_blind_positions=room_blind_positions,
                    rc_hidden_state_init=rc_hidden_state_init,
                )
        else:
            opt_res_dayahead = opt.perform_dayahead_forecast_optim(
                df_input_data_dayahead,
                input_data_dict["p_pv_forecast"],
                input_data_dict["p_load_forecast"],
                soc_init=soc_init,
                soc_final=soc_final,
                current_period_peak=current_period_peak,
                stage_times=input_data_dict["stage_times"],
                p_pv_plants=input_data_dict.get("p_pv_plants"),
                pv_plant_inverters=input_data_dict.get("pv_plant_inverters"),
                room_blind_positions=room_blind_positions,
                rc_hidden_state_init=rc_hidden_state_init,
            )
    # Save CSV file for publish_data
    if save_data_to_file:
        today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        filename = "opt_res_dayahead_" + today.strftime("%Y_%m_%d") + ".csv"
    else:  # Just save the latest optimization results
        filename = default_csv_filename
    if not debug:
        _write_results(input_data_dict, opt_res_dayahead, filename)

    # Record last_run/plan BEFORE the (slower, network-dependent) HA publish
    # step below - a caller whose own HTTP timeout is tighter than a long
    # solve + publish can drop the connection and cancel this coroutine
    # partway through; recording first means last_run/the plan are never
    # lost to that, whatever happens to the publish afterward.
    _log_optimization_summary(input_data_dict, logger)
    _record_optim_snapshot(
        input_data_dict, last_run.ACTION_DAYAHEAD_OPTIM, opt_res_dayahead, _t0, logger
    )
    await _record_ui_snapshot(
        opt_res_dayahead, input_data_dict, last_run.ACTION_DAYAHEAD_OPTIM, logger
    )

    if not isinstance(input_data_dict["params"], dict):
        params = orjson.loads(input_data_dict["params"])
    else:
        params = input_data_dict["params"]

    # if continual_publish, save day_ahead results to data_path/entities json
    if _saves_entities(input_data_dict, params):
        with stage_timer(input_data_dict["stage_times"], "publish", logger):
            # Trigger the publish function, save entity data and not post to HA
            await publish_data(input_data_dict, logger, entity_save=True, dont_post=True)

    return opt_res_dayahead


async def _resolve_live_soc_init(
    input_data_dict: dict, logger: logging.Logger, caller: str = "naive-mpc-optim"
) -> None:
    """Fill in soc_init from the configured sensor_battery_state_of_charge
    read live, for any battery the caller did not pass soc_init for
    explicitly (left as the None marker by treat_runtimeparams) - mirrors
    how PV/load forecasts (and, via _resolve_live_room_start_temperatures,
    room temperatures) are already fetched live for both naive-mpc-optim
    and dayahead-optim, instead of silently defaulting to
    battery_target_state_of_charge as if it were the real current level.

    Falls back to battery_target_state_of_charge (today's behaviour) for a
    battery whose sensor is unset, unreadable, unavailable, or not numeric.
    Never raises.

    Home Assistant typically reports SOC as a 0-100 percentage while
    soc_init is a 0-1 fraction; a read already <= 1.0 is kept as-is (a
    sensor that already reports a fraction).

    :param caller: the action name, used only in log messages, so a
        dayahead-optim call logs that instead of naive-mpc-optim's own text.
    """
    passed_data = input_data_dict["params"]["passed_data"]
    soc_init = passed_data.get("soc_init")
    if soc_init is None:
        pending = [0]
    elif isinstance(soc_init, list):
        pending = [k for k, v in enumerate(soc_init) if v is None]
    else:
        pending = []
    if not pending:
        return
    plant_conf = input_data_dict["params"]["plant_conf"]
    retrieve_hass_conf = input_data_dict["params"]["retrieve_hass_conf"]
    rh = input_data_dict["rh"]
    sensors = retrieve_hass_conf.get("sensor_battery_state_of_charge")
    sensor_list = sensors if isinstance(sensors, list) else [sensors]
    target = plant_conf["battery_target_state_of_charge"]
    target_list = target if isinstance(target, list) else [target]

    async def _read_one(k: int) -> float:
        target_k = target_list[k] if k < len(target_list) else target_list[0]
        sensor = sensor_list[k] if k < len(sensor_list) else None
        if not sensor:
            logger.info(
                "%s: soc_init not provided and sensor_battery_state_of_charge "
                "is not configured for battery %d; using battery_target_state_of_charge=%s",
                caller,
                k,
                target_k,
            )
            return target_k
        value = await rh.get_current_state(sensor)
        if value is None:
            logger.warning(
                "%s: soc_init not provided and live sensor '%s' is unavailable; "
                "using battery_target_state_of_charge=%s instead",
                caller,
                sensor,
                target_k,
            )
            return target_k
        if value > 1.0:
            value = value / 100.0
        logger.info(
            "%s: soc_init not provided; using live sensor '%s' = %.3f",
            caller,
            sensor,
            value,
        )
        return value

    if isinstance(soc_init, list):
        resolved = list(soc_init)
        for k in pending:
            resolved[k] = await _read_one(k)
        passed_data["soc_init"] = resolved
    else:
        passed_data["soc_init"] = await _read_one(0)


ROOM_LAST_KNOWN_TEMP_MAX_GAP_HOURS = 6.0


async def _resolve_live_room_start_temperatures(
    input_data_dict: dict, logger: logging.Logger
) -> None:
    """Fill in start_temperature for every room-auto thermal_battery load the
    caller did not pass heater_start_temperatures for explicitly (marked by
    treat_runtimeparams in _mpc_live_start_temp_indices for both
    naive-mpc-optim and dayahead-optim), reading the room's live
    heatpump_room_temp_sensors entry instead of silently keeping the
    room_auto/indoor_target_temperature placeholder as if it were the real
    current temperature.

    A successful read is persisted to room_last_known_temp.json, keyed by
    room name. heatpump_room_temp_sensors accepts a comma-separated list of
    entity_ids per room (see _resolve_room_temp_entity_lists); candidates
    beyond the first are an automatic fallback chain, tried in order (not
    averaged) only when an earlier one is unavailable - useful when one
    sensor's integration is occasionally flaky (e.g. two bridges sharing
    one heat pump's own bus) but another entity for the same room is
    reachable through an independent path (e.g. an MQTT-published one).
    Only once every configured candidate's live read fails does the last
    known reading (from whichever one last succeeded) get used instead of
    the room_auto/indoor_target_temperature placeholder, as long as it is
    not older than ROOM_LAST_KNOWN_TEMP_MAX_GAP_HOURS: a few-hours-old real
    temperature is a far better start point for a multi-hour thermal
    trajectory than the target the room happens to be configured for. Only
    a room with no configured sensor, or no live reading from any
    candidate and no recent persisted one, falls back to that static
    placeholder. Never raises.
    """
    passed_data = input_data_dict["params"]["passed_data"]
    indices = passed_data.pop("_mpc_live_start_temp_indices", None)
    if not indices:
        return
    # input_data_dict["optim_conf"] - NOT input_data_dict["params"]["optim_conf"],
    # a separate object left over from the params-parsing stage (confirmed via
    # object identity: opt.optim_conf is input_data_dict["optim_conf"], never
    # input_data_dict["params"]["optim_conf"]) - mutating the latter here was a
    # silent no-op: the live/last-known temperature never reached the solver.
    optim_conf = input_data_dict["optim_conf"]
    retrieve_hass_conf = input_data_dict["params"]["retrieve_hass_conf"]
    rh = input_data_dict["rh"]
    emhass_conf = input_data_dict["emhass_conf"]
    def_load_config = optim_conf.get("def_load_config") or []
    room_sensor_lists_by_name = _resolve_room_temp_entity_lists(optim_conf, retrieve_hass_conf)
    last_known_file = "room_last_known_temp.json"
    last_known = await load_json_blob(emhass_conf, last_known_file, logger, default={})
    last_known_changed = False
    now = datetime.now(UTC)
    for k in indices:
        if k >= len(def_load_config) or not isinstance(def_load_config[k], dict):
            continue
        thermal_battery = def_load_config[k].get("thermal_battery")
        if not isinstance(thermal_battery, dict):
            continue
        name = str(thermal_battery.get("name", "")).strip()
        candidates = room_sensor_lists_by_name.get(name, [])
        sensor = candidates[0] if candidates else None
        placeholder = thermal_battery.get("start_temperature")
        if not sensor:
            logger.info(
                "heater_start_temperatures[%d] not provided and room '%s' "
                "has no configured heatpump_room_temp_sensors entry; keeping "
                "start_temperature=%s",
                k,
                name or k,
                placeholder,
            )
            continue
        value = await rh.get_current_state(sensor)
        used_sensor = sensor
        if value is None:
            for fallback_sensor in candidates[1:]:
                value = await rh.get_current_state(fallback_sensor)
                if value is not None:
                    used_sensor = fallback_sensor
                    logger.warning(
                        "heater_start_temperatures[%d] not provided and sensor "
                        "'%s' is unavailable; using next configured sensor '%s' = %.2f "
                        "for room '%s'",
                        k,
                        sensor,
                        fallback_sensor,
                        value,
                        name or k,
                    )
                    break
        if value is None:
            entry = last_known.get(name) if name else None
            last_known_value, age_hours = None, None
            if entry:
                try:
                    last_known_value = float(entry["value"])
                    age_hours = (now - datetime.fromisoformat(entry["timestamp"])).total_seconds() / 3600.0
                except (KeyError, TypeError, ValueError):
                    last_known_value, age_hours = None, None
            if last_known_value is not None and age_hours <= ROOM_LAST_KNOWN_TEMP_MAX_GAP_HOURS:
                thermal_battery["start_temperature"] = last_known_value
                logger.warning(
                    "heater_start_temperatures[%d] not provided and none of the configured "
                    "sensors %s for room '%s' is available; using last known reading %.2f "
                    "(%.1fh old) instead of start_temperature=%s",
                    k,
                    candidates,
                    name or k,
                    last_known_value,
                    age_hours,
                    placeholder,
                )
            else:
                logger.warning(
                    "heater_start_temperatures[%d] not provided and none of the configured "
                    "sensors %s for room '%s' is available, with no recent last-known reading "
                    "either; keeping start_temperature=%s",
                    k,
                    candidates,
                    name or k,
                    placeholder,
                )
            continue
        thermal_battery["start_temperature"] = value
        if used_sensor == sensor:
            logger.info(
                "heater_start_temperatures[%d] not provided; using live sensor "
                "'%s' = %.2f for room '%s'",
                k,
                sensor,
                value,
                name or k,
            )
        if name:
            last_known[name] = {"value": float(value), "timestamp": now.isoformat()}
            last_known_changed = True
    if last_known_changed:
        await save_json_blob(emhass_conf, last_known_file, last_known, logger)


RC_HIDDEN_STATE_MAX_GAP_HOURS = 2.0


async def _resolve_rc_hidden_state_init(
    input_data_dict: dict, logger: logging.Logger
) -> dict | None:
    """Warm-start for every RC-physics room's own T_mass/T_wall, read from the
    previous naive-mpc-optim solve's own _persist_rc_hidden_state - see
    Optimization._capture_rc_hidden_state and perform_optimization's own
    rc_hidden_state_init docstring for why these two states need it: unlike
    T_air there is no sensor for them, and their own time constants run to
    days, so resetting them to start_temperature every call (today's
    behaviour before this existed) throws away real information a
    warm-started value would carry forward.

    A room with no persisted entry, or one older than
    RC_HIDDEN_STATE_MAX_GAP_HOURS (EMHASS restart, a missed cycle, first-ever
    run), is left out of the returned dict entirely - the dispatch
    functions' own fallback (reset to start_temperature) applies exactly as
    before this existed. Never raises.
    """
    optim_conf = input_data_dict["params"]["optim_conf"]
    def_load_config = optim_conf.get("def_load_config") or []
    rc_room_names = {
        k: str(entry["thermal_battery"].get("name", "")).strip()
        for k, entry in enumerate(def_load_config)
        if isinstance(entry, dict)
        and isinstance(entry.get("thermal_battery"), dict)
        and entry["thermal_battery"].get("rc_physics_dispatch")
    }
    if not rc_room_names:
        return None
    emhass_conf = input_data_dict["emhass_conf"]
    persisted = await load_json_blob(emhass_conf, "rc_hidden_state.json", logger, default={})
    if not persisted:
        return None
    now = datetime.now(UTC)
    result: dict = {}
    for k, name in rc_room_names.items():
        entry = persisted.get(name)
        if not entry:
            continue
        try:
            mass, wall = float(entry["mass"]), float(entry["wall"])
            age_hours = (now - datetime.fromisoformat(entry["timestamp"])).total_seconds() / 3600.0
        except (KeyError, TypeError, ValueError):
            logger.warning(
                "naive-mpc-optim: rc_hidden_state.json entry for room '%s' is malformed; "
                "resetting T_mass/T_wall to start_temperature",
                name,
            )
            continue
        if age_hours > RC_HIDDEN_STATE_MAX_GAP_HOURS:
            logger.info(
                "naive-mpc-optim: persisted T_mass/T_wall for room '%s' is %.1fh old "
                "(> %.1fh); resetting to start_temperature instead",
                name,
                age_hours,
                RC_HIDDEN_STATE_MAX_GAP_HOURS,
            )
            continue
        result[k] = {"mass": mass, "wall": wall}
        logger.info(
            "naive-mpc-optim: warm-starting room '%s' T_mass=%.2f T_wall=%.2f "
            "from the previous solve",
            name,
            mass,
            wall,
        )
    return result or None


async def _persist_rc_hidden_state(input_data_dict: dict, opt, logger: logging.Logger) -> None:
    """Write this solve's _capture_rc_hidden_state result
    (opt.rc_hidden_state_result) out to rc_hidden_state.json, keyed by room
    name, for the next naive-mpc-optim tick's _resolve_rc_hidden_state_init
    to warm-start from. A room this solve didn't produce a value for
    (infeasible, or not dispatched as RC-physics this call) simply keeps
    whatever was already persisted for it rather than being overwritten with
    nothing. Never raises - a save failure only costs the next tick's
    warm-start, not this one's result.
    """
    result = getattr(opt, "rc_hidden_state_result", None)
    if not result:
        return
    optim_conf = input_data_dict["params"]["optim_conf"]
    def_load_config = optim_conf.get("def_load_config") or []
    emhass_conf = input_data_dict["emhass_conf"]
    persisted = await load_json_blob(emhass_conf, "rc_hidden_state.json", logger, default={})
    now_iso = datetime.now(UTC).isoformat()
    changed = False
    for k, state in result.items():
        if k >= len(def_load_config) or not isinstance(def_load_config[k], dict):
            continue
        thermal_battery = def_load_config[k].get("thermal_battery")
        if not isinstance(thermal_battery, dict):
            continue
        name = str(thermal_battery.get("name", "")).strip()
        if not name:
            continue
        persisted[name] = {"mass": state["mass"], "wall": state["wall"], "timestamp": now_iso}
        changed = True
    if changed:
        await save_json_blob(emhass_conf, "rc_hidden_state.json", persisted, logger)


async def naive_mpc_optim(
    input_data_dict: dict,
    logger: logging.Logger,
    save_data_to_file: bool | None = False,
    debug: bool | None = False,
) -> pd.DataFrame:
    """
    Perform a call to the naive Model Predictive Controller optimization routine.

    :param input_data_dict:  A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging object
    :param save_data_to_file: Save optimization results to CSV file
    :type save_data_to_file: bool, optional
    :param debug: A debug option useful for unittests
    :type debug: bool, optional
    :return: The output data of the optimization
    :rtype: pd.DataFrame

    """
    _t0 = _time.monotonic()
    await _apply_manual_load_runtime_overrides(input_data_dict, logger)
    await _resolve_live_soc_init(input_data_dict, logger)
    await _resolve_live_room_start_temperatures(input_data_dict, logger)
    rc_hidden_state_init = await _resolve_rc_hidden_state_init(input_data_dict, logger)
    logger.info("Performing naive MPC optimization")
    # Prepare forecast data with costs, prices, outdoor temp, and GHI (with resolution warning)
    with stage_timer(input_data_dict["stage_times"], "price_prep", logger):
        df_input_data_dayahead = prepare_forecast_and_weather_data(
            input_data_dict, logger, warn_on_resolution=True
        )
    if isinstance(df_input_data_dayahead, bool) and not df_input_data_dayahead:
        return False
    # The specifics params for the MPC at runtime
    prediction_horizon = min(
        input_data_dict["params"]["passed_data"]["prediction_horizon"],
        len(df_input_data_dayahead),
    )
    soc_init = input_data_dict["params"]["passed_data"]["soc_init"]
    soc_final = input_data_dict["params"]["passed_data"]["soc_final"]
    soc_target = input_data_dict["params"]["passed_data"].get("soc_target", None)
    soc_target_timestep = input_data_dict["params"]["passed_data"].get("soc_target_timestep", None)
    battery_availability = input_data_dict["params"]["passed_data"].get(
        "battery_availability", None
    )
    battery_discharge_energy_max = input_data_dict["params"]["passed_data"].get(
        "battery_discharge_energy_max", None
    )
    def_availability = input_data_dict["params"]["passed_data"].get("def_availability", None)
    battery_discharge_availability = input_data_dict["params"]["passed_data"].get(
        "battery_discharge_availability", None
    )
    soc_floor = input_data_dict["params"]["passed_data"].get("soc_floor", None)
    current_period_peak = input_data_dict["params"]["passed_data"].get("current_period_peak", None)
    capacity_charge_window = input_data_dict["params"]["passed_data"].get(
        "capacity_charge_window", None
    )
    capacity_charge_consideration = input_data_dict["params"]["passed_data"].get(
        "capacity_charge_consideration", None
    )
    capacity_charge_current_interval_history = input_data_dict["params"]["passed_data"].get(
        "capacity_charge_current_interval_history", None
    )
    def_total_hours = input_data_dict["params"]["optim_conf"].get(
        "operating_hours_of_each_deferrable_load", None
    )
    def_total_timestep = input_data_dict["params"]["optim_conf"].get(
        "operating_timesteps_of_each_deferrable_load", None
    )
    def_start_timestep = input_data_dict["params"]["optim_conf"].get(
        "start_timesteps_of_each_deferrable_load"
    )
    def_end_timestep = input_data_dict["params"]["optim_conf"].get(
        "end_timesteps_of_each_deferrable_load"
    )
    room_blind_positions = _build_room_blind_positions(input_data_dict, logger)
    first_time_step_effective_time = input_data_dict["params"]["passed_data"].get(
        "first_time_step_effective_time"
    )
    first_step_kwargs = {}
    if first_time_step_effective_time is not None:
        first_step_kwargs = {
            "first_time_step_effective_time": first_time_step_effective_time,
            "first_time_step_elapsed_import": input_data_dict["params"]["passed_data"].get(
                "first_time_step_elapsed_import"
            ),
        }
    with stage_timer(input_data_dict["stage_times"], "optim_solve", logger):
        opt = input_data_dict["opt"]
        lock = getattr(opt, "_solve_lock", None)
        if lock is not None:
            with lock:
                _apply_cached_opt_runtime_updates(opt, input_data_dict, logger)
                opt_res_naive_mpc = opt.perform_naive_mpc_optim(
                    df_input_data_dayahead,
                    input_data_dict["p_pv_forecast"],
                    input_data_dict["p_load_forecast"],
                    prediction_horizon,
                    soc_init,
                    soc_final,
                    soc_target=soc_target,
                    soc_target_timestep=soc_target_timestep,
                    battery_availability=battery_availability,
                    battery_discharge_energy_max=battery_discharge_energy_max,
                    def_availability=def_availability,
                    current_period_peak=current_period_peak,
                    capacity_charge_window=capacity_charge_window,
                    capacity_charge_consideration=capacity_charge_consideration,
                    capacity_charge_current_interval_history=capacity_charge_current_interval_history,
                    def_total_hours=def_total_hours,
                    def_total_timestep=def_total_timestep,
                    def_start_timestep=def_start_timestep,
                    def_end_timestep=def_end_timestep,
                    stage_times=input_data_dict["stage_times"],
                    p_pv_plants=input_data_dict.get("p_pv_plants"),
                    pv_plant_inverters=input_data_dict.get("pv_plant_inverters"),
                    battery_discharge_availability=battery_discharge_availability,
                    soc_floor=soc_floor,
                    room_blind_positions=room_blind_positions,
                    rc_hidden_state_init=rc_hidden_state_init,
                    **first_step_kwargs,
                )
        else:
            opt_res_naive_mpc = opt.perform_naive_mpc_optim(
                df_input_data_dayahead,
                input_data_dict["p_pv_forecast"],
                input_data_dict["p_load_forecast"],
                prediction_horizon,
                soc_init,
                soc_final,
                soc_target=soc_target,
                soc_target_timestep=soc_target_timestep,
                battery_availability=battery_availability,
                battery_discharge_energy_max=battery_discharge_energy_max,
                def_availability=def_availability,
                current_period_peak=current_period_peak,
                capacity_charge_window=capacity_charge_window,
                capacity_charge_consideration=capacity_charge_consideration,
                capacity_charge_current_interval_history=capacity_charge_current_interval_history,
                def_total_hours=def_total_hours,
                def_total_timestep=def_total_timestep,
                def_start_timestep=def_start_timestep,
                def_end_timestep=def_end_timestep,
                stage_times=input_data_dict["stage_times"],
                p_pv_plants=input_data_dict.get("p_pv_plants"),
                pv_plant_inverters=input_data_dict.get("pv_plant_inverters"),
                battery_discharge_availability=battery_discharge_availability,
                soc_floor=soc_floor,
                room_blind_positions=room_blind_positions,
                rc_hidden_state_init=rc_hidden_state_init,
                **first_step_kwargs,
            )
    await _persist_rc_hidden_state(input_data_dict, opt, logger)
    _check_first_step_not_expired(first_time_step_effective_time)
    # Save CSV file for publish_data
    if save_data_to_file:
        today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        filename = "opt_res_naive_mpc_" + today.strftime("%Y_%m_%d") + ".csv"
    else:  # Just save the latest optimization results
        filename = default_csv_filename
    if not debug:
        _write_results(input_data_dict, opt_res_naive_mpc, filename, first_time_step_effective_time)

    # Record last_run/plan BEFORE the (slower, network-dependent) HA publish
    # step below - a caller whose own HTTP timeout is tighter than a long
    # solve + publish can drop the connection and cancel this coroutine
    # partway through; recording first means last_run/the plan are never
    # lost to that, whatever happens to the publish afterward.
    _log_optimization_summary(input_data_dict, logger)
    _record_optim_snapshot(
        input_data_dict, last_run.ACTION_NAIVE_MPC_OPTIM, opt_res_naive_mpc, _t0, logger
    )
    await _record_ui_snapshot(
        opt_res_naive_mpc, input_data_dict, last_run.ACTION_NAIVE_MPC_OPTIM, logger
    )

    if not isinstance(input_data_dict["params"], dict):
        params = orjson.loads(input_data_dict["params"])
    else:
        params = input_data_dict["params"]

    # if continual_publish, save mpc results to data_path/entities json
    if _saves_entities(input_data_dict, params):
        with stage_timer(input_data_dict["stage_times"], "publish", logger):
            # Trigger the publish function, save entity data and not post to HA
            await publish_data(input_data_dict, logger, entity_save=True, dont_post=True)

    return opt_res_naive_mpc


def _get_weather_features(input_data_dict: dict) -> list[str]:
    """Read the configured mlforecaster weather covariate columns (empty when unset)."""
    return list(input_data_dict["params"]["passed_data"].get("mlforecaster_weather_features") or [])


async def _attach_weather_covariates(
    input_data_dict: dict, data: pd.DataFrame, weather_features: list[str], logger: logging.Logger
) -> pd.DataFrame:
    """Attach the configured weather covariate columns onto a load DataFrame (in place, returned).

    Used for the training data (fit/tune) so the columns are aligned to the load history. A no-op
    that returns ``data`` unchanged when no ``weather_features`` are configured.
    """
    if not weather_features:
        return data
    covariates = await input_data_dict["fcst"].get_weather_covariates(data.index, weather_features)
    for column in weather_features:
        data[column] = covariates[column].to_numpy()
    logger.info("Attached %s weather covariate(s) to the load data", len(weather_features))
    return data


async def forecast_model_fit(
    input_data_dict: dict, logger: logging.Logger, debug: bool | None = False
) -> tuple[pd.DataFrame, pd.DataFrame, MLForecaster]:
    """Perform a forecast model fit from training data retrieved from Home Assistant.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param debug: True to debug, useful for unit testing, defaults to False
    :type debug: Optional[bool], optional
    :return: The DataFrame containing the forecast data results without and with backtest and the `mlforecaster` object
    :rtype: Tuple[pd.DataFrame, pd.DataFrame, mlforecaster]
    """
    data = copy.deepcopy(input_data_dict["df_input_data"])
    model_type = input_data_dict["params"]["passed_data"]["model_type"]
    var_model = input_data_dict["params"]["passed_data"]["var_model"]
    sklearn_model = input_data_dict["params"]["passed_data"]["sklearn_model"]
    num_lags = input_data_dict["params"]["passed_data"]["num_lags"]
    split_date_delta = input_data_dict["params"]["passed_data"]["split_date_delta"]
    perform_backtest = input_data_dict["params"]["passed_data"]["perform_backtest"]
    # Optionally attach weather covariates (aligned to the load history) for the model to use.
    weather_features = _get_weather_features(input_data_dict)
    data = await _attach_weather_covariates(input_data_dict, data, weather_features, logger)
    # The ML forecaster object
    mlf = MLForecaster(
        data,
        model_type,
        var_model,
        sklearn_model,
        num_lags,
        input_data_dict["emhass_conf"],
        logger,
        weather_features=weather_features,
    )
    # Fit the ML model
    df_pred, df_pred_backtest = await mlf.fit(
        split_date_delta=split_date_delta, perform_backtest=perform_backtest
    )
    # Save model
    if not debug:
        filename = model_type + default_pkl_suffix
        filename_path = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)
        # Whole, so a run loading the model at the same moment never reads half of it.
        await state_files.save_signed(
            mlf,
            state_files.KIND_MLFORECASTER,
            input_data_dict["emhass_conf"],
            filename_path,
            logger,
        )
        logger.debug("saved model to " + str(filename_path))
    return df_pred, df_pred_backtest, mlf


async def forecast_calibration(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Compute an on-demand load forecast calibration report from HA history.

    Retrieves the load history, then compares the built-in load forecast methods
    (naive, typical, mlforecaster) against the realised load over held-out
    test/val windows. Reporting only: no model or artifact is saved and no
    optimization is affected.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :return: The calibration result dict, or None when there is not enough history
    :rtype: dict | None
    """
    passed_data = input_data_dict["params"]["passed_data"]
    retrieve_hass_conf = input_data_dict["retrieve_hass_conf"]
    rh = input_data_dict["rh"]
    var_model = passed_data.get("var_model") or retrieve_hass_conf.get(
        "sensor_power_load_no_var_loads", "sensor.power_load_no_var_loads"
    )

    # The calibration day windows are runtime-overridable, report-only knobs (never
    # read from the config GUI). Each falls back to its module default, so an empty
    # request reproduces the standard 90 / 14 / 14 day report. A non-positive value
    # is treated as "not set" and falls back to the default; an over-short retrieval
    # window is caught by compute_forecast_calibration's minimum-history gate, which
    # returns a clean error rather than crashing.
    def _positive_or_default(key: str, default: int) -> int:
        value = int(passed_data.get(key) or 0)
        return value if value > 0 else default

    days_to_retrieve = _positive_or_default(
        "calibration_days_to_retrieve", CALIBRATION_DEFAULT_DAYS
    )
    test_days = _positive_or_default("calibration_test_days", CALIBRATION_TEST_DAYS)
    val_days = _positive_or_default("calibration_val_days", CALIBRATION_VAL_DAYS)

    days_list = utils.get_days_list(days_to_retrieve)
    if not await rh.get_data(days_list, [var_model]):
        logger.error("Forecast calibration: failed to retrieve load history from Home Assistant")
        return None
    history = trim_to_first_observation(rh.df_final, var_model)
    if history is None:
        logger.error(
            f"Forecast calibration: no observation of {var_model} in the retrieved history"
        )
        return None
    rh.df_final = history
    rh.prepare_data(
        var_model,
        load_negative=retrieve_hass_conf.get("load_negative", False),
        set_zero_min=retrieve_hass_conf.get("set_zero_min", True),
        var_replace_zero=retrieve_hass_conf.get("sensor_replace_zero", []),
        var_interp=retrieve_hass_conf.get("sensor_linear_interp", []),
        skip_renaming=True,
    )
    load = rh.df_final[var_model].copy()
    # The mlforecaster row is fit fresh in memory with a fast, stable
    # LinearRegression (not the user's configured/saved model), so the report is
    # quick and reproducible and never depends on a slow estimator (e.g. SVR/MLP).
    result = await compute_forecast_calibration(
        load,
        rh.freq,
        input_data_dict["emhass_conf"],
        logger,
        sklearn_model="LinearRegression",
        test_days=test_days,
        val_days=val_days,
        var_model=var_model,
    )
    if result.get("error"):
        return None
    return result


async def pv_bias_calibration(runtimeparams: str | dict | None, logger: logging.Logger) -> dict:
    """Return the caller-fed PV P10/P50 bias calibration report (#1128).

    This is intentionally only an action/reporting adapter around
    ``compute_pv_bias_calibration``. It does not retrieve HA history, build a
    Forecast/Optimization object, persist anything, or apply the recommendation.
    """
    if runtimeparams is None:
        payload = {}
    elif isinstance(runtimeparams, str):
        payload = orjson.loads(runtimeparams)
    elif isinstance(runtimeparams, dict):
        payload = runtimeparams
    else:
        raise ValueError("pv-bias-calibration payload must be a JSON object")

    if not isinstance(payload, dict):
        raise ValueError("pv-bias-calibration payload must be a JSON object")
    # This action does not go through treat_runtimeparams: its own bounds are here.
    faults = utils.bounded_value_faults(payload)
    if faults:
        raise utils.RuntimeParamError(faults[0])
    payload = {**payload, **utils.bounded_value_forms(payload)}
    for key in ("p10", "p50", "actual", "curtailed"):
        if isinstance(payload.get(key), list) and len(payload[key]) > utils.MAX_PV_BIAS_ROWS:
            raise utils.RuntimeParamError(
                f"{key} must have at most {utils.MAX_PV_BIAS_ROWS} entries"
            )
        # A list of lists would pass the row count with any number of values
        if isinstance(payload.get(key), list) and any(
            isinstance(entry, list | dict) for entry in payload[key]
        ):
            raise utils.RuntimeParamError(f"{key} must be a list of numbers, not of lists")

    missing = [key for key in ("p10", "p50", "actual") if key not in payload]
    if missing:
        raise ValueError(
            "pv-bias-calibration requires caller-supplied p10, p50, actual; missing "
            + ", ".join(missing)
        )

    optional_keys = (
        "curtailed",
        "curtailment_margin",
        "target_shortfall_rate",
        "gamma",
        "bias0",
    )
    kwargs = {key: payload[key] for key in optional_keys if key in payload}
    return compute_pv_bias_calibration(
        payload["p10"],
        payload["p50"],
        payload["actual"],
        logger=logger,
        **kwargs,
    )


async def forecast_model_predict(
    input_data_dict: dict,
    logger: logging.Logger,
    use_last_window: bool | None = True,
    debug: bool | None = False,
    mlf: MLForecaster | None = None,
) -> pd.DataFrame:
    r"""Perform a forecast model predict using a previously trained skforecast model.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param use_last_window: True if the 'last_window' option should be used for the \
        custom machine learning forecast model. The 'last_window=True' means that the data \
        that will be used to generate the new forecast will be freshly retrieved from \
        Home Assistant. This data is needed because the forecast model is an auto-regressive \
        model with lags. If 'False' then the data using during the model train is used. Defaults to True
    :type use_last_window: Optional[bool], optional
    :param debug: True to debug, useful for unit testing, defaults to False
    :type debug: Optional[bool], optional
    :param mlf: The 'mlforecaster' object previously trained. This is mainly used for debug \
        and unit testing. In production the actual model will be read from a saved pickle file. Defaults to None
    :type mlf: Optional[mlforecaster], optional
    :return: The DataFrame containing the forecast prediction data
    :rtype: pd.DataFrame
    """
    # Load model
    model_type = input_data_dict["params"]["passed_data"]["model_type"]
    filename = model_type + default_pkl_suffix
    filename_path = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)
    if not debug:
        if filename_path.is_file():
            try:
                mlf = await state_files.load_trusted_file(
                    filename_path, state_files.KIND_MLFORECASTER, input_data_dict["emhass_conf"]
                )
            except state_files.UntrustedPickle as exc:
                logger.error("%s. Run forecast-model-fit to fit it again", exc)
                return
            except (ImportError, AttributeError) as exc:
                logger.error(MLForecaster.OTHER_VERSION_TEXT, filename, exc)
                return
            logger.debug("loaded saved model from " + str(filename_path))
        else:
            logger.error(
                "The ML forecaster file ("
                + str(filename_path)
                + ") was not found, please run a model fit method before this predict method",
            )
            return
    # Make predictions
    if use_last_window:
        data_last_window = copy.deepcopy(input_data_dict["df_input_data"])
        # A model saved before var_model followed the configured load sensor may have been
        # trained on another sensor than the one retrieved for this call (#1208).
        var_model = input_data_dict["params"]["passed_data"]["var_model"]
        if mlf.var_model not in data_last_window.columns and var_model in data_last_window.columns:
            logger.warning(
                f"The saved model was trained on {mlf.var_model} but {var_model} was retrieved, "
                f"using it as the last window. Run forecast-model-fit to retrain on {var_model}."
            )
            data_last_window = data_last_window.rename(columns={var_model: mlf.var_model})
    else:
        data_last_window = None
    # When the model was trained with weather covariates, supply the future weather over the
    # forecast horizon so the recursive predict has the exog columns it expects.
    weather_future = await input_data_dict["fcst"]._build_weather_future(data_last_window, mlf)
    predictions = await mlf.predict(data_last_window, weather_future=weather_future)
    # Publish data to a Home Assistant sensor
    model_predict_publish = input_data_dict["params"]["passed_data"]["model_predict_publish"]
    model_predict_entity_id = input_data_dict["params"]["passed_data"]["model_predict_entity_id"]
    model_predict_device_class = input_data_dict["params"]["passed_data"][
        "model_predict_device_class"
    ]
    model_predict_unit_of_measurement = input_data_dict["params"]["passed_data"][
        "model_predict_unit_of_measurement"
    ]
    model_predict_friendly_name = input_data_dict["params"]["passed_data"][
        "model_predict_friendly_name"
    ]
    publish_prefix = input_data_dict["params"]["passed_data"]["publish_prefix"]
    if model_predict_publish is True:
        # Estimate the current index
        now_precise = datetime.now(input_data_dict["retrieve_hass_conf"]["time_zone"]).replace(
            second=0, microsecond=0
        )
        if input_data_dict["retrieve_hass_conf"]["method_ts_round"] == "nearest":
            idx_closest = predictions.index.get_indexer([now_precise], method="nearest")[0]
        elif input_data_dict["retrieve_hass_conf"]["method_ts_round"] == "first":
            idx_closest = predictions.index.get_indexer([now_precise], method="ffill")[0]
        elif input_data_dict["retrieve_hass_conf"]["method_ts_round"] == "last":
            idx_closest = predictions.index.get_indexer([now_precise], method="bfill")[0]
        if idx_closest == -1:
            idx_closest = predictions.index.get_indexer([now_precise], method="nearest")[0]
        # Publish Load forecast
        await input_data_dict["rh"].post_data(
            predictions,
            idx_closest,
            model_predict_entity_id,
            model_predict_device_class,
            model_predict_unit_of_measurement,
            model_predict_friendly_name,
            type_var="mlforecaster",
            publish_prefix=publish_prefix,
        )
    return predictions


async def forecast_model_tune(
    input_data_dict: dict,
    logger: logging.Logger,
    debug: bool | None = False,
    mlf: MLForecaster | None = None,
) -> tuple[pd.DataFrame, MLForecaster]:
    """Tune a forecast model hyperparameters using bayesian optimization.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param debug: True to debug, useful for unit testing, defaults to False
    :type debug: Optional[bool], optional
    :param mlf: The 'mlforecaster' object previously trained. This is mainly used for debug \
        and unit testing. In production the actual model will be read from a saved pickle file. Defaults to None
    :type mlf: Optional[mlforecaster], optional
    :return: The DataFrame containing the forecast data results using the optimized model
    :rtype: pd.DataFrame
    """
    # Load model
    model_type = input_data_dict["params"]["passed_data"]["model_type"]
    filename = model_type + default_pkl_suffix
    filename_path = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)
    if not debug:
        if filename_path.is_file():
            try:
                mlf = await state_files.load_trusted_file(
                    filename_path, state_files.KIND_MLFORECASTER, input_data_dict["emhass_conf"]
                )
            except state_files.UntrustedPickle as exc:
                logger.error("%s. Run forecast-model-fit to fit it again", exc)
                return None, None
            except (ImportError, AttributeError) as exc:
                logger.error(MLForecaster.OTHER_VERSION_TEXT, filename, exc)
                return None, None
            logger.debug("loaded saved model from " + str(filename_path))
        else:
            logger.error(
                "The ML forecaster file ("
                + str(filename_path)
                + ") was not found, please run a model fit method before this tune method",
            )
            return None, None
    # Tune the model
    split_date_delta = input_data_dict["params"]["passed_data"]["split_date_delta"]
    if debug:
        n_trials = 5
    else:
        n_trials = input_data_dict["params"]["passed_data"]["n_trials"]
    df_pred_optim = await mlf.tune(
        split_date_delta=split_date_delta, n_trials=n_trials, debug=debug
    )
    # Save model
    if not debug:
        filename = model_type + default_pkl_suffix
        filename_path = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)
        # Whole, so a run loading the model at the same moment never reads half of it.
        await state_files.save_signed(
            mlf,
            state_files.KIND_MLFORECASTER,
            input_data_dict["emhass_conf"],
            filename_path,
            logger,
        )
        logger.debug("Saved model to " + str(filename_path))
    return df_pred_optim, mlf


async def regressor_model_fit(
    input_data_dict: dict, logger: logging.Logger, debug: bool | None = False
) -> MLRegressor:
    """Perform a forecast model fit from training data retrieved from Home Assistant.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param debug: True to debug, useful for unit testing, defaults to False
    :type debug: Optional[bool], optional
    """
    data = copy.deepcopy(input_data_dict["df_input_data"])
    if "model_type" in input_data_dict["params"]["passed_data"]:
        model_type = input_data_dict["params"]["passed_data"]["model_type"]
    else:
        logger.error("parameter: 'model_type' not passed")
        return False
    if "regression_model" in input_data_dict["params"]["passed_data"]:
        regression_model = input_data_dict["params"]["passed_data"]["regression_model"]
    else:
        logger.error("parameter: 'regression_model' not passed")
        return False
    if "features" in input_data_dict["params"]["passed_data"]:
        features = input_data_dict["params"]["passed_data"]["features"]
    else:
        logger.error("parameter: 'features' not passed")
        return False
    if "target" in input_data_dict["params"]["passed_data"]:
        target = input_data_dict["params"]["passed_data"]["target"]
    else:
        logger.error("parameter: 'target' not passed")
        return False
    if "timestamp" in input_data_dict["params"]["passed_data"]:
        timestamp = input_data_dict["params"]["passed_data"]["timestamp"]
    else:
        logger.error("parameter: 'timestamp' not passed")
        return False
    if "date_features" in input_data_dict["params"]["passed_data"]:
        date_features = input_data_dict["params"]["passed_data"]["date_features"]
    else:
        logger.error("parameter: 'date_features' not passed")
        return False
    # The MLRegressor object
    mlr = MLRegressor(data, model_type, regression_model, features, target, timestamp, logger)
    # Fit the ML model
    fit = await mlr.fit(date_features=date_features)
    if not fit:
        return False
    # Save model
    if not debug:
        filename = model_type + "_mlr.pkl"
        filename_path = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)
        await state_files.save_signed(
            mlr,
            state_files.KIND_MLREGRESSOR,
            input_data_dict["emhass_conf"],
            filename_path,
            logger,
        )
    return mlr


async def regressor_model_predict(
    input_data_dict: dict,
    logger: logging.Logger,
    debug: bool | None = False,
    mlr: MLRegressor | None = None,
) -> np.ndarray:
    """Perform a prediction from csv file.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param debug: True to debug, useful for unit testing, defaults to False
    :type debug: Optional[bool], optional
    """
    if "model_type" in input_data_dict["params"]["passed_data"]:
        model_type = input_data_dict["params"]["passed_data"]["model_type"]
    else:
        logger.error("parameter: 'model_type' not passed")
        return False
    filename = model_type + "_mlr.pkl"
    filename_path = utils.data_file_path(input_data_dict["emhass_conf"]["data_path"], filename)
    if not debug:
        if filename_path.is_file():
            try:
                mlr = await state_files.load_trusted_file(
                    filename_path, state_files.KIND_MLREGRESSOR, input_data_dict["emhass_conf"]
                )
            except state_files.UntrustedPickle as exc:
                logger.error("%s. Run regressor-model-fit to fit it again", exc)
                return False
        else:
            logger.error(
                "The ML forecaster file was not found, please run a model fit method before this predict method",
            )
            return False
    if "new_values" in input_data_dict["params"]["passed_data"]:
        new_values = input_data_dict["params"]["passed_data"]["new_values"]
    else:
        logger.error("parameter: 'new_values' not passed")
        return False
    # Predict from csv file
    prediction = await mlr.predict(new_values)
    mlr_predict_entity_id = input_data_dict["params"]["passed_data"].get(
        "mlr_predict_entity_id", "sensor.mlr_predict"
    )
    mlr_predict_device_class = input_data_dict["params"]["passed_data"].get(
        "mlr_predict_device_class", "power"
    )
    mlr_predict_unit_of_measurement = input_data_dict["params"]["passed_data"].get(
        "mlr_predict_unit_of_measurement", "W"
    )
    mlr_predict_friendly_name = input_data_dict["params"]["passed_data"].get(
        "mlr_predict_friendly_name", "mlr predictor"
    )
    # Publish prediction
    idx = 0
    if not debug:
        await input_data_dict["rh"].post_data(
            prediction,
            idx,
            mlr_predict_entity_id,
            mlr_predict_device_class,
            mlr_predict_unit_of_measurement,
            mlr_predict_friendly_name,
            type_var="mlregressor",
        )
    return prediction


async def export_influxdb_to_csv(
    input_data_dict: dict | None,
    logger: logging.Logger,
    emhass_conf: dict | None = None,
    params: str | None = None,
    runtimeparams: str | None = None,
) -> bool:
    """Export data from InfluxDB to CSV file.

    This function can be called in two ways:
    1. With input_data_dict (from web_server via set_input_data_dict)
    2. Without input_data_dict (direct call from command line or web_server before set_input_data_dict)

    :param input_data_dict: Dictionary containing configuration and parameters (optional)
    :type input_data_dict: dict | None
    :param logger: Logger object
    :type logger: logging.Logger
    :param emhass_conf: Dictionary containing EMHASS configuration paths (used when input_data_dict is None)
    :type emhass_conf: dict | None
    :param params: JSON string of params (used when input_data_dict is None)
    :type params: str | None
    :param runtimeparams: JSON string of runtime parameters (used when input_data_dict is None)
    :type runtimeparams: str | None
    :return: Success status
    :rtype: bool
    """
    # Handle two calling modes
    if input_data_dict is None:
        # Direct mode: parse params and create RetrieveHass
        if emhass_conf is None or params is None:
            logger.error("emhass_conf and params are required when input_data_dict is None")
            return False
        # Parse params
        if isinstance(params, str):
            params = orjson.loads(params)
        if isinstance(runtimeparams, str):
            runtimeparams = orjson.loads(runtimeparams)
        # Get configuration
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params, logger)
        if isinstance(retrieve_hass_conf, bool):
            return False
        # Treat runtime params
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            orjson.dumps(runtimeparams).decode("utf-8") if runtimeparams else "{}",
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "export-influxdb-to-csv",
            logger,
            emhass_conf,
        )
        # Parse params again if it's a string
        if isinstance(params, str):
            params = orjson.loads(params)
        # Create RetrieveHass object
        rh = RetrieveHass(
            retrieve_hass_conf["hass_url"],
            retrieve_hass_conf["long_lived_token"],
            retrieve_hass_conf["optimization_time_step"],
            retrieve_hass_conf["time_zone"],
            params,
            emhass_conf,
            logger,
        )
        time_zone = rh.time_zone
        data_path = emhass_conf["data_path"]
    else:
        # Standard mode: use input_data_dict
        params = input_data_dict["params"]
        if isinstance(params, str):
            params = orjson.loads(params)
        rh = input_data_dict["rh"]
        time_zone = rh.time_zone
        data_path = input_data_dict["emhass_conf"]["data_path"]
    # Extract parameters from passed_data
    if "sensor_list" not in params.get("passed_data", {}):
        logger.error("parameter: 'sensor_list' not passed")
        return False
    sensor_list = params["passed_data"]["sensor_list"]
    if "csv_filename" not in params.get("passed_data", {}):
        logger.error("parameter: 'csv_filename' not passed")
        return False
    csv_filename = params["passed_data"]["csv_filename"]
    if "start_time" not in params.get("passed_data", {}):
        logger.error("parameter: 'start_time' not passed")
        return False
    start_time = params["passed_data"]["start_time"]
    # Optional parameters with defaults
    end_time = params["passed_data"].get("end_time", None)
    resample_freq = params["passed_data"].get("resample_freq", "1h")
    timestamp_col = params["passed_data"].get("timestamp_col_name", "timestamp")
    decimal_places = params["passed_data"].get("decimal_places", 2)
    handle_nan = params["passed_data"].get("handle_nan", "keep")
    # Check if InfluxDB is enabled
    if not rh.use_influxdb:
        logger.error(
            "InfluxDB is not enabled in configuration. Set use_influxdb: true in config.json"
        )
        return False
    # Parse time range
    start_dt, end_dt = utils.parse_export_time_range(start_time, end_time, time_zone, logger)
    if start_dt is False:
        return False
    # Create days list for data retrieval
    days_list = pd.date_range(start=start_dt.date(), end=end_dt.date(), freq="D", tz=time_zone)
    if len(days_list) == 0:
        logger.error("No days to retrieve. Check start_time and end_time.")
        return False
    logger.info(
        f"Retrieving {len(sensor_list)} sensors from {start_dt} to {end_dt} ({len(days_list)} days)"
    )
    logger.info(f"Sensors: {sensor_list}")
    # Retrieve data from InfluxDB
    success = await rh.get_data(days_list, sensor_list)
    if not success or rh.df_final is None or rh.df_final.empty:
        logger.error("Failed to retrieve data from InfluxDB")
        return False
    # Filter and resample data
    df_export = utils.resample_and_filter_data(rh.df_final, start_dt, end_dt, resample_freq, logger)
    if df_export is False:
        return False
    # Reset index to make timestamp a column
    # Handle custom index names by renaming the index first
    df_export = df_export.rename_axis(timestamp_col).reset_index()
    # Clean column names
    df_export = utils.clean_sensor_column_names(df_export, timestamp_col)
    # Handle NaN values
    df_export = utils.handle_nan_values(df_export, handle_nan, timestamp_col, logger)
    # Round numeric columns to specified decimal places
    numeric_cols = df_export.select_dtypes(include=[np.number]).columns
    df_export[numeric_cols] = df_export[numeric_cols].round(decimal_places)
    # Save to CSV
    csv_path = utils.data_file_path(data_path, csv_filename)
    conf = emhass_conf if input_data_dict is None else input_data_dict["emhass_conf"]
    if state_files.shared_layout(conf):
        # a shared layout: replaced whole, never through a link
        try:
            await state_files.write_data_file(
                conf, csv_path, df_export.to_csv(index=False).encode("utf-8")
            )
        except OSError as exc:
            logger.error("%s could not be written (%s)", csv_filename, type(exc).__name__)
            return False
    else:
        df_export.to_csv(csv_path, index=False)
    logger.info(f"✓ Successfully exported to {csv_filename}")
    logger.info(f"  Rows: {df_export.shape[0]}")
    logger.info(f"  Columns: {list(df_export.columns)}")
    logger.info(
        f"  Time range: {df_export[timestamp_col].min()} to {df_export[timestamp_col].max()}"
    )
    logger.info(f"  File location: {csv_path}")
    return True


def _get_params(input_data_dict: dict) -> dict:
    """Helper to extract params from input_data_dict."""
    if input_data_dict:
        if not isinstance(input_data_dict.get("params", {}), dict):
            return orjson.loads(input_data_dict["params"])
        return input_data_dict.get("params", {})
    return {}


async def _publish_from_saved_entities(
    input_data_dict: dict, logger: logging.Logger, params: dict
) -> pd.DataFrame | None:
    """
    Helper to publish data from saved entity JSON files if publish_prefix is set.
    Returns DataFrame if successful, None if fallback to CSV is needed.
    """
    publish_prefix = params["passed_data"].get("publish_prefix", "")
    entity_path = input_data_dict["emhass_conf"]["data_path"] / "entities"
    if not entity_path.exists() or not os.listdir(entity_path):
        logger.warning(f"No saved entity json files in path: {entity_path}")
        logger.warning("Falling back to opt_res_latest")
        return None
    # Skip the metadata file and any in-flight atomic-write temp file
    # ("<name>.json.<pid>.<uuid>.tmp") left by retrieve_hass.post_data -
    # publishing one derives a bogus entity_id and KeyErrors on the metadata
    # lookup, aborting the whole publish.
    entity_path_contents = [
        entity
        for entity in os.listdir(entity_path)
        if entity != default_metadata_json and not entity.endswith(".tmp")
    ]
    matches_prefix = any(publish_prefix in entity for entity in entity_path_contents)
    if not entity_path_contents or not (matches_prefix or publish_prefix == "all"):
        logger.warning(f"No saved entity json files that match prefix: {publish_prefix}")
        logger.warning("Falling back to opt_res_latest")
        return None
    # Posted control entities first; the frame keeps the folder's order
    posted = {}
    for entity in await _in_publish_order(entity_path_contents, entity_path):
        if publish_prefix == "all" or publish_prefix in entity:
            entity_data = await publish_json(entity, input_data_dict, entity_path, logger)
            if isinstance(entity_data, bool):
                return None  # Error occurred
            posted[entity] = entity_data
    opt_res_list = [posted[entity] for entity in entity_path_contents if entity in posted]
    opt_res_list_names = [
        entity.replace(".json", "") for entity in entity_path_contents if entity in posted
    ]
    opt_res = pd.concat(opt_res_list, axis=1)
    opt_res.columns = opt_res_list_names
    return opt_res


def _load_opt_res_latest(
    input_data_dict: dict, logger: logging.Logger, save_data_to_file: bool
) -> pd.DataFrame | None:
    """Helper to load the optimization results DataFrame from CSV."""
    if save_data_to_file:
        today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        filename = "opt_res_dayahead_" + today.strftime("%Y_%m_%d") + ".csv"
    else:
        filename = default_csv_filename
    file_path = input_data_dict["emhass_conf"]["data_path"] / filename
    if not file_path.exists():
        logger.error(NO_RESULTS_TEXT)
        return None
    with open(file_path, "rb") as f:
        raw = f.read()
    if state_files.is_shipped_results(raw):
        # The example the image copies into the DATA_PATH folder when it has none: its
        # numbers are no plan for this installation
        if state_files.shared_layout(input_data_dict["emhass_conf"]):
            # A shared layout: earlier versions read the results from the configured data folder, so
            # with none there (a new install, or a file the take-over refused) it answered
            # this; the example in the private folder changes nothing
            logger.error(NO_RESULTS_TEXT)
            return None
        # The default layout: earlier versions published the example from this folder, and the
        # repository's own checks exercise publish-data that way, so a warning only
        logger.warning(SHIPPED_RESULTS_TEXT)
    opt_res_latest = pd.read_csv(io.BytesIO(raw), index_col="timestamp")
    opt_res_latest.index = pd.to_datetime(opt_res_latest.index, utc=True).tz_convert(
        input_data_dict["retrieve_hass_conf"]["time_zone"]
    )
    # Infer the index frequency from the saved data itself rather than asserting
    # the current request's optimization_time_step onto it (#976): the CSV may
    # have been written by a run with a different runtime optimization_time_step,
    # and pandas raises on the mismatch. The publish path only needs the
    # timestamps for nearest-index matching. Frames with fewer than 2 rows carry
    # no inferable spacing, so leave their freq unset.
    if len(opt_res_latest.index) > 1:
        opt_res_latest = utils.set_df_index_freq(opt_res_latest)
    return opt_res_latest


def _get_closest_index(retrieve_hass_conf: dict, index: pd.DatetimeIndex) -> int:
    """Helper to find the closest index in the DataFrame to the current time."""
    now_precise = datetime.now(retrieve_hass_conf["time_zone"]).replace(second=0, microsecond=0)
    now_ts = pd.Timestamp(now_precise)
    if index.tz is None and now_ts.tz is not None:
        now_ts = now_ts.tz_localize(None)
    elif index.tz is not None and now_ts.tz is None:
        now_ts = now_ts.tz_localize(index.tz)
    method = retrieve_hass_conf.get("method_ts_round", "nearest")
    if method == "first":
        idx_closest = index.get_indexer([now_ts], method="ffill")[0]
    elif method == "last":
        idx_closest = index.get_indexer([now_ts], method="bfill")[0]
    else:
        idx_closest = index.get_indexer([now_ts], method="nearest")[0]
    if idx_closest == -1:
        idx_closest = index.get_indexer([now_ts], method="nearest")[0]
    return idx_closest


def _plan_column_present(ctx: PublishContext, opt_res_latest: pd.DataFrame, column: str) -> bool:
    """Whether the saved plan has the column, with a warning when it does not (#1150)."""
    if column in opt_res_latest.columns:
        return True
    ctx.logger.warning(
        f"{column} is not in the saved plan, so it is not published; run a new optimization"
    )
    return False


# Per-inverter sensors above one inverter (#1150). Like the per-battery sensors these are
# fixed templates, not configurable: (plan column prefix, entity id, friendly name).
_INVERTER_PV_SENSOR = (
    "P_PV",
    "sensor.p_pv_forecast_inverter{i}",
    "PV Power Forecast Inverter {i}",
)
_INVERTER_CURTAILMENT_SENSOR = (
    "P_PV_curtailment",
    "sensor.p_pv_curtailment_inverter{i}",
    "PV Power Curtailment Inverter {i}",
)
_INVERTER_SPILL_SENSOR = (
    "P_PV_spill",
    "sensor.p_pv_spill_inverter{i}",
    "PV Power Spill Inverter {i}",
)
_INVERTER_HYBRID_SENSOR = (
    "P_hybrid_inverter",
    "sensor.p_hybrid_inverter_inverter{i}",
    "PV Hybrid Inverter Inverter {i}",
)


def _publish_num_inverters(ctx: PublishContext) -> int:
    """The configured inverter count; one when it cannot be read (#1150)."""
    try:
        return utils.validate_num_inverters(ctx.plant_conf)
    except utils.InverterConfigError:
        # The count was validated when the configuration was loaded; an action never
        # gets here with a bad one. Fall back to the one-inverter path.
        return 1


def _publish_pv_inverters(ctx: PublishContext) -> set[int]:
    """The inverters that carry a PV plant; none when the index cannot be read (#1150)."""
    try:
        return set(utils.pv_carrying_inverters(ctx.plant_conf))
    except utils.InverterConfigError:
        # Validated when the configuration was loaded, like the inverter count.
        return set()


def _curtailing_inverters(ctx: PublishContext, pv_inverters: set[int]) -> set[int]:
    """The PV inverters with their own curtailment on (#1150).

    These are the inverters the per-inverter optimizer (#1314) gives a ``P_PV_curtailment_{i}`` column, and
    the site total ``P_PV_curtailment`` exists when there is at least one. A single flag
    (a configuration not yet normalised to one flag per inverter) applies to every inverter.
    """
    flags = utils.inverter_curtailment_flags(ctx.plant_conf)
    if len(flags) == 1:
        return pv_inverters if flags[0] else set()
    return {i for i in pv_inverters if i < len(flags) and flags[i]}


@dataclass(frozen=True)
class _PowerPost:
    """One power sensor of the forecasts and inverter setpoints: its plan column, entity,
    unit and name, and whether it is a setpoint (curtailment, hybrid inverter), which a
    publish posts with the control entities, or a forecast (load, PV, spill)."""

    column: str
    entity_id: str
    unit_of_measurement: str
    friendly_name: str
    setpoint: bool


def _per_inverter_posts(
    ctx: PublishContext,
    opt_res_latest: pd.DataFrame,
    num_inverters: int,
    pv_inverters: set[int],
    curtailing: set[int],
) -> list[_PowerPost]:
    """One sensor per inverter for the per-inverter plan columns (#1150).

    Only inverters 0 to num_inverters - 1 are read, so columns of a stale plan from a
    larger fleet are ignored. A column the topology expects but the plan lacks is
    skipped with a warning; the spill column is optional and never warns. Curtailment
    is published only for an inverter in ``curtailing``.
    """
    posts: list[_PowerPost] = []
    for i in range(num_inverters):
        # (sensor, whether the topology expects the column for this inverter, setpoint)
        sensors = [(_INVERTER_PV_SENSOR, i in pv_inverters, False)]
        if i in curtailing:
            sensors.append((_INVERTER_CURTAILMENT_SENSOR, True, True))
        sensors += [(_INVERTER_SPILL_SENSOR, False, False), (_INVERTER_HYBRID_SENSOR, True, True)]
        for (prefix, entity_template, name_template), expected, setpoint in sensors:
            column = f"{prefix}_{i}"
            # An expected column that is missing warns; an optional one is just skipped.
            present = (
                _plan_column_present(ctx, opt_res_latest, column)
                if expected
                else column in opt_res_latest.columns
            )
            if not present:
                continue
            posts.append(
                _PowerPost(
                    column,
                    entity_template.format(i=i),
                    "W",
                    name_template.format(i=i),
                    setpoint,
                )
            )
    return posts


def _custom_power_post(ctx: PublishContext, column: str, key: str, setpoint: bool) -> _PowerPost:
    """The sensor of ``column`` named by the passed_data entry ``key``."""
    custom = ctx.params["passed_data"][key]
    return _PowerPost(
        column,
        custom["entity_id"],
        custom["unit_of_measurement"],
        custom["friendly_name"],
        setpoint,
    )


def _forecast_and_setpoint_posts(
    ctx: PublishContext, opt_res_latest: pd.DataFrame
) -> list[_PowerPost]:
    """The PV, load, curtailment and hybrid inverter sensors to publish, in the summary's
    column order: load, PV, curtailment, hybrid inverter, then per inverter."""
    posts = [_custom_power_post(ctx, "P_Load", "custom_load_forecast_id", False)]
    if "P_PV" in opt_res_latest.columns:
        posts.append(_custom_power_post(ctx, "P_PV", "custom_pv_forecast_id", False))
    num_inverters = _publish_num_inverters(ctx)
    pv_inverters: set[int] = set()
    curtailing: set[int] = set()
    if num_inverters > 1:
        # Site totals first (#1150), the per-inverter sensors after them. inverter_is_hybrid
        # is not read above one inverter. A column missing from a stale plan is skipped.
        # The curtailment total exists only when an inverter that carries PV curtails.
        pv_inverters = _publish_pv_inverters(ctx)
        curtailing = _curtailing_inverters(ctx, pv_inverters)
        publish_curtailment = bool(curtailing) and _plan_column_present(
            ctx, opt_res_latest, "P_PV_curtailment"
        )
        publish_hybrid = _plan_column_present(ctx, opt_res_latest, "P_hybrid_inverter")
    else:
        # Checked before the first post: a plan made before the option was switched on
        # lacks the column, and the rest is still published.
        publish_curtailment = ctx.plant_conf["compute_curtailment"] and _plan_column_present(
            ctx, opt_res_latest, "P_PV_curtailment"
        )
        publish_hybrid = ctx.plant_conf["inverter_is_hybrid"] and _plan_column_present(
            ctx, opt_res_latest, "P_hybrid_inverter"
        )
    if publish_curtailment:
        posts.append(_custom_power_post(ctx, "P_PV_curtailment", "custom_pv_curtailment_id", True))
    if publish_hybrid:
        posts.append(
            _custom_power_post(ctx, "P_hybrid_inverter", "custom_hybrid_inverter_id", True)
        )
    if num_inverters > 1:
        posts += _per_inverter_posts(ctx, opt_res_latest, num_inverters, pv_inverters, curtailing)
    return posts


async def _publish_power_posts(
    ctx: PublishContext, opt_res_latest: pd.DataFrame, posts: list[_PowerPost]
) -> None:
    """Post the power sensors ``posts`` in their order."""
    for post in posts:
        await ctx.rh.post_data(
            opt_res_latest[post.column],
            ctx.idx,
            post.entity_id,
            "power",
            post.unit_of_measurement,
            post.friendly_name,
            type_var="power",
            **ctx.common_kwargs,
        )


async def _publish_deferrable_loads(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> list[str]:
    """Publish data for all deferrable loads."""
    cols = []
    custom_def = ctx.params["passed_data"]["custom_deferrable_forecast_id"]
    for k in range(ctx.optim_conf["number_of_deferrable_loads"]):
        col_name = f"P_deferrable{k}"
        if col_name not in opt_res_latest.columns:
            ctx.logger.error(f"{col_name} was not found in results DataFrame.")
            continue
        await ctx.rh.post_data(
            opt_res_latest[col_name],
            ctx.idx,
            custom_def[k]["entity_id"],
            "power",
            custom_def[k]["unit_of_measurement"],
            custom_def[k]["friendly_name"],
            type_var="deferrable",
            **ctx.common_kwargs,
        )
        cols.append(col_name)
    return cols


# Fraction of nominal power below which a deferrable load is treated as idle
# ('off') and at/above which it is treated as fully on. Scaling the bands with
# nominal_power keeps the labels meaningful for both small and large loads.
_DEFERRABLE_OFF_FRACTION = 0.01
_DEFERRABLE_ON_FRACTION = 0.99
# Floor for the 'off' band (in W) used when nominal_power is unknown/non-positive,
# so a tiny solver residual still reads as 'off'.
_DEFERRABLE_OFF_FLOOR_W = 1.0


def _deferrable_power_to_state(power: float, nominal_power: float) -> str:
    """Map a scheduled deferrable power to an interpretable command label.

    Generic and convention-free: 'off' when the load is essentially idle, 'on'
    when it runs at (near) its nominal power, and 'variable' for any modulated
    level in between. Users layer their own logic (e.g. mapping 'on' to a switch)
    on top of this label rather than re-deriving it from the raw power forecast.

    The 'off' and 'on' bands are derived from ``nominal_power`` so they scale with
    the load; when ``nominal_power`` is unknown the 'off' band falls back to a
    small fixed floor and only 'off'/'variable' can be distinguished.
    """
    if not np.isfinite(power):
        return "off"
    if nominal_power and nominal_power > 0:
        off_threshold = max(_DEFERRABLE_OFF_FRACTION * nominal_power, _DEFERRABLE_OFF_FLOOR_W)
        if power <= off_threshold:
            return "off"
        if power >= _DEFERRABLE_ON_FRACTION * nominal_power:
            return "on"
        return "variable"
    # Nominal power unknown: only the idle floor is meaningful.
    if power <= _DEFERRABLE_OFF_FLOOR_W:
        return "off"
    return "variable"


async def _publish_deferrable_states(
    ctx: PublishContext, opt_res_latest: pd.DataFrame
) -> list[str]:
    """Publish one interpretable command sensor per deferrable load (opt-in).

    Gated by the ``publish_deferrable_load_states`` option (default off, so the
    zero-config behaviour is unchanged). For each deferrable load this posts a
    string-state sensor ('on'/'off'/'variable') for the current timestep plus the
    full optimized plan as a 'schedule' attribute — a generic, glue-agnostic
    command surface that automations can act on directly.
    """
    cols = []
    if not ctx.optim_conf.get("publish_deferrable_load_states", False):
        return cols
    custom_state = ctx.params["passed_data"].get("custom_deferrable_state_id")
    if not custom_state:
        return cols
    number_of_deferrable_loads = ctx.optim_conf["number_of_deferrable_loads"]
    if len(custom_state) < number_of_deferrable_loads:
        # A short custom_deferrable_state_id means some loads get no command
        # sensor. Warn once rather than silently dropping them, so a mis-sized
        # runtime override is visible instead of failing quietly.
        ctx.logger.warning(
            "custom_deferrable_state_id has %d entries but there are %d deferrable "
            "loads; command sensors will only be published for the first %d load(s).",
            len(custom_state),
            number_of_deferrable_loads,
            len(custom_state),
        )
    nominal = ctx.optim_conf.get("nominal_power_of_deferrable_loads", [])
    for k in range(number_of_deferrable_loads):
        col_name = f"P_deferrable{k}"
        if col_name not in opt_res_latest.columns or k >= len(custom_state):
            continue
        # A sequence load gives its power profile as a list: use its peak power.
        nominal_power = float(np.max(np.atleast_1d(nominal[k]))) if k < len(nominal) else 0.0
        states = opt_res_latest[col_name].apply(
            lambda power, npow=nominal_power: _deferrable_power_to_state(power, npow)
        )
        await ctx.rh.post_data(
            states,
            ctx.idx,
            custom_state[k]["entity_id"],
            custom_state[k]["device_class"],
            custom_state[k]["unit_of_measurement"],
            custom_state[k]["friendly_name"],
            type_var="categorical",
            **ctx.common_kwargs,
        )
    # The command states are derived (not opt_res columns), so they are
    # published as a side-effect without being added to the returned column set.
    return cols


async def _publish_thermal_variable(
    rh, opt_res_latest, idx, k, custom_ids, col_prefix, type_var, unit_type, kwargs
) -> str | None:
    """Helper to publish a single thermal variable if valid."""
    if custom_ids and k < len(custom_ids):
        col_name = f"{col_prefix}{k}"
        if col_name in opt_res_latest.columns:
            entity_conf = custom_ids[k]
            await rh.post_data(
                opt_res_latest[col_name],
                idx,
                entity_conf["entity_id"],
                unit_type,
                entity_conf["unit_of_measurement"],
                entity_conf["friendly_name"],
                type_var=type_var,
                **kwargs,
            )
            return col_name
    return None


async def _publish_thermal_loads(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> list[str]:
    """Publish predicted temperature and heating demand for thermal loads."""
    cols = []
    if "custom_predicted_temperature_id" not in ctx.params["passed_data"]:
        return cols
    custom_temp = ctx.params["passed_data"]["custom_predicted_temperature_id"]
    custom_heat = ctx.params["passed_data"].get("custom_heating_demand_id")
    def_load_config = ctx.optim_conf.get("def_load_config", [])
    if not isinstance(def_load_config, list):
        def_load_config = []
    for k in range(ctx.optim_conf["number_of_deferrable_loads"]):
        if k >= len(def_load_config):
            continue
        load_cfg = def_load_config[k]
        # heat_topology compiles each load to a {"thermal_source": ...} block; it must
        # publish its predicted temperature / heating demand like thermal_config and
        # thermal_battery do (issue #539 - the OptimizationCacheKey path already handles
        # thermal_source, this gate was the one spot that did not).
        if not any(
            k2 in load_cfg for k2 in ("thermal_config", "thermal_battery", "thermal_source")
        ):
            continue
        col_t = await _publish_thermal_variable(
            ctx.rh,
            opt_res_latest,
            ctx.idx,
            k,
            custom_temp,
            "predicted_temp_heater",
            "temperature",
            "temperature",
            ctx.common_kwargs,
        )
        if col_t:
            cols.append(col_t)
        col_h = await _publish_thermal_variable(
            ctx.rh,
            opt_res_latest,
            ctx.idx,
            k,
            custom_heat,
            "heating_demand_heater",
            "energy",
            "energy",
            ctx.common_kwargs,
        )
        if col_h:
            cols.append(col_h)
    return cols


_BATTERY_POWER_ENTITY_TEMPLATE = "sensor.p_batt_forecast_battery{k}"
_BATTERY_SOC_ENTITY_TEMPLATE = "sensor.soc_batt_forecast_battery{k}"
_DEFAULT_SOC_ENTITY_ID = "sensor.soc_batt_forecast"


def _battery_inverter_numbers(ctx: PublishContext) -> list[int] | None:
    """The inverter of each battery above one inverter, else None (#1150)."""
    if _publish_num_inverters(ctx) <= 1:
        return None
    index = ctx.plant_conf.get("battery_inverter_index")
    if not isinstance(index, list):
        return None
    try:
        return [int(value) for value in index]
    except (TypeError, ValueError, OverflowError):
        return None


def _inverter_attribute(inverters: list[int] | None, k: int) -> dict:
    """post_data keyword for the ``inverter`` attribute of battery k; empty at one inverter."""
    if inverters is None or k >= len(inverters):
        return {}
    return {"extra_attributes": {"inverter": inverters[k]}}


async def _publish_battery_data(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> list[str]:
    """Publish Battery Power (fleet total; per-battery at N>1) and SOC
    (bare at N=1, per-battery only at N>1)."""
    cols = []
    if not ctx.optim_conf["set_use_battery"]:
        return cols
    if "P_batt" not in opt_res_latest.columns:
        ctx.logger.error("P_batt was not found in results DataFrame.")
        return cols
    n_batt = utils.validate_num_batteries(ctx.plant_conf)
    # Above one inverter the bare sensors of a single battery name that battery's inverter.
    battery_inverters = _battery_inverter_numbers(ctx)
    bare_attributes = _inverter_attribute(battery_inverters, 0) if n_batt == 1 else {}
    # Power - fleet total. custom_batt_forecast_id overrides this one entity at
    # any N: unchanged code path, so this stays a true no-op at N=1.
    custom_batt = ctx.params["passed_data"]["custom_batt_forecast_id"]
    await ctx.rh.post_data(
        opt_res_latest["P_batt"],
        ctx.idx,
        custom_batt["entity_id"],
        "power",
        custom_batt["unit_of_measurement"],
        custom_batt["friendly_name"],
        type_var="batt",
        **ctx.common_kwargs,
        **bare_attributes,
    )
    cols.append("P_batt")

    if n_batt == 1:
        # N=1: exactly today's entity set, zero new entities. Still
        # overridable via custom_batt_soc_forecast_id.
        # Guard the bare SOC_opt read the same way P_batt is guarded above: a
        # stale N>1 results frame (fleet P_batt + SOC_opt_0/1, no bare
        # SOC_opt) replayed under a config reverted to N=1 must warn+skip
        # SOC, never KeyError.
        if "SOC_opt" not in opt_res_latest.columns:
            ctx.logger.error("SOC_opt was not found in results DataFrame.")
            return cols
        custom_soc = ctx.params["passed_data"]["custom_batt_soc_forecast_id"]
        await ctx.rh.post_data(
            opt_res_latest["SOC_opt"] * 100,
            ctx.idx,
            custom_soc["entity_id"],
            "battery",
            custom_soc["unit_of_measurement"],
            custom_soc["friendly_name"],
            type_var="SOC",
            **ctx.common_kwargs,
            **bare_attributes,
        )
        cols.append("SOC_opt")
        return cols

    # N > 1: no bare fleet SOC sensor - SOC has no meaningful fleet aggregate.
    # custom_batt_soc_forecast_id has no natural single target here (it
    # customizes the bare sensor that no longer exists at N>1), so a runtime
    # override is ignored with a one-time warning rather than silently
    # reinterpreted as a prefix. This keeps every per-battery entity id
    # exactly the pinned sensor.*_battery<K> name regardless of a legacy
    # single-battery override, adding no new config surface.
    custom_soc = ctx.params["passed_data"].get("custom_batt_soc_forecast_id") or {}
    if custom_soc.get("entity_id") not in (None, _DEFAULT_SOC_ENTITY_ID):
        ctx.logger.warning(
            "custom_batt_soc_forecast_id override (%s) has no effect when "
            "number_of_batteries=%d: SOC has no meaningful fleet aggregate, so "
            "per-battery SOC always publishes on the fixed "
            "sensor.soc_batt_forecast_battery<K> entity ids.",
            custom_soc.get("entity_id"),
            n_batt,
        )

    for k in range(n_batt):
        p_col = f"P_batt_{k}"
        if p_col in opt_res_latest.columns:
            await ctx.rh.post_data(
                opt_res_latest[p_col],
                ctx.idx,
                _BATTERY_POWER_ENTITY_TEMPLATE.format(k=k),
                "power",
                "W",
                f"Battery Power Forecast Battery {k}",
                type_var="batt",
                **ctx.common_kwargs,
                **_inverter_attribute(battery_inverters, k),
            )
            cols.append(p_col)
        else:
            ctx.logger.error(f"{p_col} was not found in results DataFrame.")

        soc_col = f"SOC_opt_{k}"
        if soc_col in opt_res_latest.columns:
            await ctx.rh.post_data(
                opt_res_latest[soc_col] * 100,
                ctx.idx,
                _BATTERY_SOC_ENTITY_TEMPLATE.format(k=k),
                "battery",
                "%",
                f"Battery SOC Forecast Battery {k}",
                type_var="SOC",
                **ctx.common_kwargs,
                **_inverter_attribute(battery_inverters, k),
            )
            cols.append(soc_col)
        else:
            ctx.logger.error(f"{soc_col} was not found in results DataFrame.")
    return cols


async def _publish_grid(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> list[str]:
    """Publish Grid Power."""
    custom_grid = ctx.params["passed_data"]["custom_grid_forecast_id"]
    await ctx.rh.post_data(
        opt_res_latest["P_grid"],
        ctx.idx,
        custom_grid["entity_id"],
        "power",
        custom_grid["unit_of_measurement"],
        custom_grid["friendly_name"],
        type_var="power",
        **ctx.common_kwargs,
    )
    return ["P_grid"]


async def _publish_status_and_costs(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> list[str]:
    """Publish the Optimization Status, the Costs and the unit prices."""
    cols = []
    # Optim Status
    custom_status = ctx.params["passed_data"]["custom_optim_status_id"]
    if "optim_status" not in opt_res_latest:
        opt_res_latest["optim_status"] = "Optimal"
        ctx.logger.warning("no optim_status in opt_res_latest")
    status_val = opt_res_latest["optim_status"]
    await ctx.rh.post_data(
        status_val,
        ctx.idx,
        custom_status["entity_id"],
        "",
        "",
        custom_status["friendly_name"],
        type_var="optim_status",
        **ctx.common_kwargs,
    )
    cols.append("optim_status")
    # Cost Function
    custom_cost = ctx.params["passed_data"]["custom_cost_fun_id"]
    col_cost_fun = [i for i in opt_res_latest.columns if "cost_fun_" in i]
    await ctx.rh.post_data(
        opt_res_latest[col_cost_fun],
        ctx.idx,
        custom_cost["entity_id"],
        "monetary",
        custom_cost["unit_of_measurement"],
        custom_cost["friendly_name"],
        type_var="cost_fun",
        **ctx.common_kwargs,
    )
    # Unit Costs
    for key, var_name in [
        ("custom_unit_load_cost_id", "unit_load_cost"),
        ("custom_unit_prod_price_id", "unit_prod_price"),
    ]:
        custom_id = ctx.params["passed_data"][key]
        await ctx.rh.post_data(
            opt_res_latest[var_name],
            ctx.idx,
            custom_id["entity_id"],
            "monetary",
            custom_id["unit_of_measurement"],
            custom_id["friendly_name"],
            type_var=var_name,
            **ctx.common_kwargs,
        )
        cols.append(var_name)
    return cols


# The order a publish of saved entities posts them in, the order _publish_data posts them:
# by plan column (metadata.json's "name"), battery power and state of charge, grid, the
# curtailment and hybrid inverter setpoints, deferrable loads, their command states (the
# same column, type "categorical"), thermal loads; then status, costs and prices; then the
# forecasts.
_CONTROL_RANKS = (
    (("P_batt", "SOC_opt"), None),
    (("P_grid",), None),
    (("P_PV_curtailment", "P_hybrid_inverter"), None),
    (("P_deferrable",), False),
    (("P_deferrable",), True),
    (("predicted_temp_heater", "heating_demand_heater"), None),
)
_STATUS_AND_COST_TYPES = ("optim_status", "cost_fun", "unit_load_cost", "unit_prod_price")


def _publish_rank(entity_metadata) -> int:
    """The rank of a saved entity in a publish (metadata.json's entry for the entity): 0 to
    5 for the control entities in _CONTROL_RANKS' order, 6 for status, costs and prices, 7
    for the rest."""
    if not isinstance(entity_metadata, dict):
        return len(_CONTROL_RANKS) + 1
    name = entity_metadata.get("name")
    if isinstance(name, str):
        command_state = entity_metadata.get("type_var") == "categorical"
        for rank, (prefixes, categorical) in enumerate(_CONTROL_RANKS):
            if name.startswith(prefixes) and categorical in (None, command_state):
                return rank
    if entity_metadata.get("type_var") in _STATUS_AND_COST_TYPES:
        return len(_CONTROL_RANKS)
    return len(_CONTROL_RANKS) + 1


async def _read_saved_metadata(entity_path: pathlib.Path):
    """metadata.json of the saved entities, parsed, or None when there is none. Read on
    retrieve_hass's metadata thread (run_metadata_io), so not while post_data replaces it,
    and as post_data writes it: text in the platform's encoding (a currency sign is not
    UTF-8 on Windows). The file is in the private folder, which only EMHASS writes, and is
    read as before, a link followed. One that is not a regular file (a folder, a FIFO)
    counts as none, as before, and so does one over 16 MiB. Raises OSError or ValueError
    for a file that cannot be read or parsed."""
    try:
        content = await retrieve_hass_run_metadata_io(
            retrieve_hass_read_metadata_text,
            entity_path / default_metadata_json,
            False,  # nofollow: a link is followed, as before
        )
    except state_files.NotARegularFile:
        return None
    if content is None:
        return None
    return orjson.loads(content)


async def _in_publish_order(entities: list[str], entity_path: pathlib.Path) -> list[str]:
    """The saved entity files in the publish order (_publish_rank), each rank in the
    folder's order. Without a readable metadata.json, the folder's order."""
    try:
        metadata = await _read_saved_metadata(entity_path)
    except (OSError, ValueError):
        return list(entities)
    if not isinstance(metadata, dict):
        return list(entities)
    return sorted(entities, key=lambda name: _publish_rank(metadata.get(name.replace(".json", ""))))


@contextlib.contextmanager
def _one_publish(logger: logging.Logger):
    """One publish: all its posts together get a bounded time
    (retrieve_hass._PUBLISH_TOTAL_TIMEOUT), each post its own timeout. Yields the
    publish's budget; its ``not_posted`` is final when the block ends."""
    with retrieve_hass_publishing(logger) as publish:
        yield publish


def _has_contiguous_hold(series: pd.Series, target: float, hold_steps: int) -> bool:
    """Return True if `series` contains a run of >= hold_steps consecutive
    values that are all >= target. Mirrors the contiguous-window requirement
    enforced by the legionella constraint in Optimization._add_thermal_battery_constraints.
    """
    if hold_steps <= 0 or series.empty:
        return False
    run = 0
    for value in series.to_numpy():
        if pd.notna(value) and value >= target:
            run += 1
            if run >= hold_steps:
                return True
        else:
            run = 0
    return False


async def _maybe_record_legionella_completion(
    ctx: PublishContext, opt_res_latest: pd.DataFrame
) -> None:
    """Mark a boiler's legionella cycle as completed (write-back last_run_iso)
    when the just-solved plan actually achieves a contiguous hold at/above the
    legionella target temperature. This is a "trust-the-plan" write-back: it
    marks completion once the optimizer has committed to a compliant plan,
    not once a real sensor confirms the tank reached temperature.
    """
    def_load_config = ctx.optim_conf.get("def_load_config", [])
    if not isinstance(def_load_config, list):
        return
    time_step = ctx.input_data_dict["retrieve_hass_conf"]["optimization_time_step"]
    time_step_hours = time_step.total_seconds() / 3600.0
    if time_step_hours <= 0:
        return

    boiler_indices: list[int] = []
    completions: list[str] = []
    for k, load_cfg in enumerate(def_load_config):
        hc = load_cfg.get("thermal_battery") if isinstance(load_cfg, dict) else None
        if not hc or not bool(hc.get("legionella_due", False)):
            continue
        col_name = f"predicted_temp_heater{k}"
        if col_name not in opt_res_latest.columns:
            continue
        legio_target = float(hc.get("legionella_target_temperature", 60.0))
        hold_hours = float(hc.get("legionella_hold_hours", 0.0) or 0.0)
        hold_steps = max(1, ceil(hold_hours / time_step_hours))
        if _has_contiguous_hold(opt_res_latest[col_name], legio_target, hold_steps):
            boiler_indices.append(k)
            completions.append(pd.Timestamp.now(tz=UTC).isoformat())
        else:
            ctx.logger.debug(
                "Legionella cycle for load %s planned but not yet confirmed "
                "in the solved plan (no contiguous hold found).",
                k,
            )

    if not boiler_indices:
        return

    # boiler index (0-based, among boilers only) is separate from the
    # deferrable-load index k. Map back to boiler position using the append
    # order recorded by _append_boiler_thermal_battery_loads (marked
    # "_source": "boiler_auto"), not just "any thermal_battery entry" -
    # a user-defined (non-boiler) thermal_battery load could sit at a lower
    # index and would otherwise throw this mapping off.
    boiler_last_run = list(ctx.optim_conf.get("boiler_legionella_last_run_iso", []))
    def_load_boiler_indices = [
        k
        for k, load_cfg in enumerate(def_load_config)
        if isinstance(load_cfg, dict)
        and load_cfg.get("thermal_battery", {}).get("_source") == "boiler_auto"
    ]
    for k, iso_ts in zip(boiler_indices, completions, strict=False):
        if k in def_load_boiler_indices:
            boiler_pos = def_load_boiler_indices.index(k)
            if boiler_pos < len(boiler_last_run):
                boiler_last_run[boiler_pos] = iso_ts

    await save_json_blob(
        ctx.emhass_conf,
        "boiler_runtime_state.json",
        {"boiler_legionella_last_run_iso": boiler_last_run},
        ctx.logger,
    )
    ctx.logger.info(
        "Legionella cycle completion recorded for boiler load(s): %s", boiler_indices
    )


async def _maybe_record_manual_load_commitments(
    ctx: PublishContext, opt_res_latest: pd.DataFrame
) -> dict:
    """Trust-the-plan write-back for manually-committed loads (see
    manual_load_enabled): the first time a ready appliance has no persisted
    commitment yet, read the just-solved plan's chosen start for that load
    and persist it to data/manual_load_commitments.json. Once a commitment
    exists it is never overwritten here - only
    _apply_manual_load_runtime_overrides clears it (on confirmation or
    deadline elapse), which is what keeps a shown-to-the-user plan from
    moving on a later re-optimization.

    Returns the (possibly updated) commitments dict so
    _publish_manual_load_actions doesn't have to re-read the file.
    """
    manual_load_indices = ctx.params.get("passed_data", {}).get("manual_load_indices", {})
    if not manual_load_indices:
        return {}

    commitments = await load_json_blob(
        ctx.emhass_conf, "manual_load_commitments.json", ctx.logger, default={}
    )
    if not isinstance(commitments, dict):
        commitments = {}
    changed = False

    for name, load_info in manual_load_indices.items():
        if isinstance(commitments.get(name), dict) and commitments[name].get("committed_start_iso"):
            continue  # already committed - the whole point is to never move it
        k = load_info["k"]
        col_name = f"P_deferrable{k}"
        if col_name not in opt_res_latest.columns:
            continue
        nominal_power = float(load_info.get("nominal_power", 0.0) or 0.0)
        active_threshold = max(0.1 * nominal_power, 20.0)
        active = opt_res_latest[col_name][opt_res_latest[col_name] >= active_threshold]
        if active.empty:
            continue  # solver didn't schedule it this cycle (e.g. not ready yet)
        start_time = active.index[0]
        if not isinstance(start_time, pd.Timestamp):
            continue
        start_time = (
            start_time.tz_localize(UTC) if start_time.tzinfo is None else start_time.tz_convert(UTC)
        )
        commitments[name] = {
            "committed_start_iso": start_time.isoformat(),
            "created_at_iso": pd.Timestamp.now(tz=UTC).isoformat(),
        }
        changed = True
        ctx.logger.info(
            "Manual load '%s' committed to start at %s", name, commitments[name]["committed_start_iso"]
        )

    if changed:
        await save_json_blob(ctx.emhass_conf, "manual_load_commitments.json", commitments, ctx.logger)
    return commitments


def _format_manual_load_action(committed_start: pd.Timestamp | None, now: pd.Timestamp) -> str:
    """Human-readable instruction for the manual-load action sensor - the
    user asked to see how to set the appliance's physical delay-start timer,
    not a raw timestamp.
    """
    if committed_start is None:
        return "waiting"
    remaining = committed_start - now
    total_minutes = int(remaining.total_seconds() // 60)
    if total_minutes <= 0:
        return "Start now"
    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"Set timer to {hours}h {minutes}m"
    return f"Set timer to {minutes}m"


async def _publish_manual_load_actions(ctx: PublishContext, commitments: dict) -> None:
    """Publish each manual load's human-readable timer instruction
    (sensor.manual_load_action_<name>): "waiting" with nothing committed yet,
    "Set timer to Xh Ym" once a start has been committed, "Start now" once
    that committed time has arrived. Derived state, not an opt_res column -
    published as a side-effect, same as _publish_deferrable_states.
    """
    manual_load_indices = ctx.params.get("passed_data", {}).get("manual_load_indices", {})
    if not manual_load_indices:
        return
    custom_action = ctx.params.get("passed_data", {}).get("custom_manual_load_action_id", [])
    now = pd.Timestamp.now(tz=UTC)

    for i, name in enumerate(manual_load_indices.keys()):
        if i >= len(custom_action):
            continue
        commitment = commitments.get(name)
        committed_start = None
        if isinstance(commitment, dict) and commitment.get("committed_start_iso"):
            try:
                committed_start = pd.Timestamp(commitment["committed_start_iso"])
                committed_start = (
                    committed_start.tz_localize(UTC)
                    if committed_start.tzinfo is None
                    else committed_start.tz_convert(UTC)
                )
            except (ValueError, TypeError):
                committed_start = None
        state = _format_manual_load_action(committed_start, now)
        entity_conf = custom_action[i]
        await ctx.rh.post_data(
            pd.Series([state], index=[now]),
            0,
            entity_conf["entity_id"],
            entity_conf["device_class"],
            entity_conf["unit_of_measurement"],
            entity_conf["friendly_name"],
            type_var="categorical",
            **ctx.common_kwargs,
        )


#: Label for a day whose persisted schedule matches none of the user's own
#: saved presets (room_thermal_schedule.json's "presets" blob, edited on
#: thermal_comfort.html) - never a real preset name, so it is always safe
#: to offer as an extra, inert "no real preset applies here" option
#: alongside the user's own preset names.
_COMFORT_PROFILE_LABEL_CUSTOM = "Aangepast"
_COMFORT_PROFILE_MATCH_TOLERANCE_C = 0.05
_SCHEDULE_DAYS_NL = {
    "Monday": "maandag",
    "Tuesday": "dinsdag",
    "Wednesday": "woensdag",
    "Thursday": "donderdag",
    "Friday": "vrijdag",
    "Saturday": "zaterdag",
    "Sunday": "zondag",
}


def _label_day_profile(day_min_temps: list, day_max_temps: list, presets: dict) -> str:
    """Classify one day's persisted 48-slot min/max-temperature arrays
    against the user's own saved presets (room_thermal_schedule.json's
    "presets" blob, edited on thermal_comfort.html; small tolerance for
    float round-tripping through JSON), or _COMFORT_PROFILE_LABEL_CUSTOM if
    it matches none (including when there are no presets at all)."""
    if isinstance(presets, dict):
        for name, profile in presets.items():
            if (
                isinstance(profile, list)
                and len(day_min_temps) == len(profile)
                and len(day_max_temps) == len(profile)
                and all(
                    isinstance(slot, dict)
                    and abs(float(mn) - float(slot.get("temp_min", float("nan"))))
                    < _COMFORT_PROFILE_MATCH_TOLERANCE_C
                    and abs(float(mx) - float(slot.get("temp_max", float("nan"))))
                    < _COMFORT_PROFILE_MATCH_TOLERANCE_C
                    for mn, mx, slot in zip(day_min_temps, day_max_temps, profile, strict=True)
                )
            ):
                return name
    return _COMFORT_PROFILE_LABEL_CUSTOM


async def _publish_comfort_targets(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> None:
    """Publish each thermal room's current effective comfort-band minimum -
    the value resolved right now from its saved weekly schedule
    (room_thermal_schedule.json, set via thermal_comfort.html / the
    /room-schedule endpoints) - so a simple Home Assistant dashboard can
    show "today's target temperature" without visiting EMHASS's own page.
    Each day of the week also rides along as an attribute (see
    _label_day_profile) - e.g. "maandag": "Comfort" - so the same dashboard
    can show the whole week's pattern, not just today's live number.

    Derived (not an opt_res column), published as a side-effect without
    being added to the returned column set - same convention as
    _publish_deferrable_states. Published only for a room that actually
    has a saved schedule entry (on at least one day); a room with no saved
    schedule - or no saved schedule file at all - publishes nothing here,
    same zero-config-unaffected treatment as _publish_deferrable_states.
    """
    custom_target = ctx.params["passed_data"].get("custom_comfort_target_id")
    if not custom_target:
        return
    schedule_blob = await load_json_blob(
        ctx.emhass_conf, "room_thermal_schedule.json", ctx.logger, default={}
    )
    week_schedule = schedule_blob.get("weekSchedule") if isinstance(schedule_blob, dict) else None
    if not isinstance(week_schedule, dict) or not week_schedule:
        return
    presets = schedule_blob.get("presets") if isinstance(schedule_blob, dict) else None
    if not isinstance(presets, dict):
        presets = {}
    time_zone = ctx.input_data_dict.get("retrieve_hass_conf", {}).get("time_zone") or "UTC"
    now_utc = pd.Timestamp(utils._get_now())
    try:
        now_local = now_utc.tz_convert(time_zone)
    except Exception:
        now_local = now_utc
    def_load_config = ctx.optim_conf.get("def_load_config", [])
    if not isinstance(def_load_config, list):
        def_load_config = []
    for k in range(ctx.optim_conf["number_of_deferrable_loads"]):
        if k >= len(def_load_config) or k >= len(custom_target):
            continue
        thermal_battery = (def_load_config[k] or {}).get("thermal_battery")
        if not isinstance(thermal_battery, dict):
            continue
        room_name = str(thermal_battery.get("name", "")).strip()
        if not room_name:
            continue
        room_has_schedule = any(
            isinstance(day_sched, dict) and room_name in day_sched
            for day_sched in week_schedule.values()
        )
        if not room_has_schedule:
            continue
        min_temps, _ = utils.flatten_room_schedule(
            week_schedule, room_name, now_local, pd.Timedelta(minutes=30), 1
        )
        day_labels = {}
        for day_en, day_nl in _SCHEDULE_DAYS_NL.items():
            day_sched = week_schedule.get(day_en)
            slots = day_sched.get(room_name) if isinstance(day_sched, dict) else None
            if not slots:
                continue
            day_min_temps = [s.get("temp_min") for s in slots if isinstance(s, dict)]
            day_max_temps = [s.get("temp_max") for s in slots if isinstance(s, dict)]
            day_labels[day_nl] = _label_day_profile(day_min_temps, day_max_temps, presets)
        entity_conf = custom_target[k]
        await ctx.rh.post_data(
            pd.Series([min_temps[0]], index=[opt_res_latest.index[ctx.idx]]),
            0,
            entity_conf["entity_id"],
            "temperature",
            entity_conf["unit_of_measurement"],
            entity_conf["friendly_name"],
            type_var="temperature",
            extra_attributes=day_labels,
            **ctx.common_kwargs,
        )


async def _publish_load_plans(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> None:
    """Publish each manual load's next planned run window from the latest
    optimization result, as a short human-readable string state: 'nu bezig'
    while the current step is inside the planned on-window, the planned
    start time (HH:MM) if the window is upcoming, or 'niet gepland' when
    the plan has no on-steps at all. The full window rides along as
    start/end attributes for a dashboard card that wants more detail.

    Complementary to _publish_manual_load_actions (that one reports the
    committed-timer workflow state; this one reports what the optimizer's
    own latest plan says, with no commitment step involved). Published
    only for loads configured with is_manual_load=true; a config with no
    manual loads publishes nothing here (zero-config unaffected).
    """
    custom_plan = ctx.params["passed_data"].get("custom_load_plan_id")
    if not custom_plan:
        return
    is_manual_load = ctx.optim_conf.get("is_manual_load", []) or []
    if not isinstance(is_manual_load, list):
        return
    for k in range(ctx.optim_conf["number_of_deferrable_loads"]):
        if k >= len(is_manual_load) or not is_manual_load[k]:
            continue
        if k >= len(custom_plan):
            continue
        col_name = f"P_deferrable{k}"
        if col_name not in opt_res_latest.columns:
            continue
        power = opt_res_latest[col_name].to_numpy(dtype=float)
        on_steps = np.where(power > 1.0)[0]
        attrs: dict = {}
        if len(on_steps) == 0:
            state = "niet gepland"
        else:
            start_idx, end_idx = int(on_steps[0]), int(on_steps[-1])
            attrs = {
                "start": opt_res_latest.index[start_idx].isoformat(),
                "end": opt_res_latest.index[end_idx].isoformat(),
            }
            if start_idx <= ctx.idx <= end_idx:
                state = "nu bezig"
            else:
                state = opt_res_latest.index[start_idx].strftime("%H:%M")
        entity_conf = custom_plan[k]
        await ctx.rh.post_data(
            pd.Series([state], index=[opt_res_latest.index[ctx.idx]]),
            0,
            entity_conf["entity_id"],
            entity_conf.get("device_class", "enum"),
            entity_conf["unit_of_measurement"],
            entity_conf["friendly_name"],
            type_var="categorical",
            extra_attributes=attrs,
            **ctx.common_kwargs,
        )


def _translate_ev_power_to_mode(power_w: float, max_1p: float, max_3p: float) -> tuple[str, str]:
    """Translate the optimizer's binary EV charging power - 0 W, or exactly
    its configured ceiling, see optimization_minlp.py's k_ev branch - into
    one of myenergi's discrete charge modes plus a phase setting.

    0 W is translated to "Eco", never "Stopped": the optimizer only ever
    decides whether to force a price-driven grid charge ("Fast"), never
    whether the car is actually connected. Eco (self-consuming any PV
    surplus) is the right passive default either way - a harmless no-op
    when the car is disconnected, and the desired behavior when it is
    connected but there is no reason to force a grid-priced charge right
    now (see memory/project_emhass_zappi_control_limits.md for why: Eco/
    Eco+/Fast are the only real modes, and only Fast's power is both
    grid-priced and roughly fixed - Eco's is exogenous, driven by real-time
    solar, not something this optimizer can or should predict).
    """
    if power_w < max_1p / 2:
        return "eco", "1_phase"
    if power_w <= max_1p * 1.05:
        return "fast", "1_phase"
    return "fast", "3_phase"


def _ev_conf_value(optim_conf: dict, key: str, i: int, default: float) -> float:
    values = optim_conf.get(key, [])
    try:
        return float(values[i]) if i < len(values) else default
    except (TypeError, ValueError):
        return default


def _ev_display_value(optim_conf: dict, key: str, i: int, default: str) -> str:
    values = optim_conf.get(key, [])
    if i < len(values) and values[i]:
        return str(values[i])
    return default


async def _publish_ev_targets(ctx: PublishContext, opt_res_latest: pd.DataFrame) -> list[str]:
    """Publish each EV charger's target charge mode and phase, translated
    from the optimizer's binary power output via _translate_ev_power_to_mode.
    EMHASS never calls the myenergi service directly; a companion HA
    automation reads these sensors and calls select.select_option.
    """
    cols = []
    ev_load_indices = ctx.params["passed_data"].get("ev_load_indices", {})
    if not ev_load_indices:
        return cols
    custom_mode = ctx.params["passed_data"].get("custom_ev_charge_mode_target_id", [])
    custom_phase = ctx.params["passed_data"].get("custom_ev_phase_target_id", [])
    mode_default_labels = {"fast": "Fast", "eco": "Eco"}
    mode_config_keys = {
        "fast": "ev_charge_mode_fast_value",
        "eco": "ev_charge_mode_eco_value",
    }
    phase_default_labels = {"1_phase": "1_phase", "3_phase": "3_phase"}
    phase_config_keys = {
        "1_phase": "ev_phase_select_value_1_phase",
        "3_phase": "ev_phase_select_value_3_phase",
    }

    for i, (name, k) in enumerate(ev_load_indices.items()):
        col_name = f"P_deferrable{k}"
        if col_name not in opt_res_latest.columns:
            continue
        max_1p = _ev_conf_value(ctx.optim_conf, "ev_charge_power_max_1_phase", i, 3680.0)
        max_3p = _ev_conf_value(ctx.optim_conf, "ev_charge_power_max_3_phase", i, 11000.0)

        modes = []
        phases = []
        for power_w in opt_res_latest[col_name]:
            mode, phase = _translate_ev_power_to_mode(float(power_w), max_1p, max_3p)
            modes.append(
                _ev_display_value(
                    ctx.optim_conf, mode_config_keys[mode], i, mode_default_labels[mode]
                )
            )
            phases.append(
                _ev_display_value(
                    ctx.optim_conf, phase_config_keys[phase], i, phase_default_labels[phase]
                )
            )
        mode_series = pd.Series(modes, index=opt_res_latest.index)
        phase_series = pd.Series(phases, index=opt_res_latest.index)
        mode_col_name = f"ev_charge_mode_target_{name}"
        phase_col_name = f"ev_phase_target_{name}"
        opt_res_latest[mode_col_name] = mode_series
        opt_res_latest[phase_col_name] = phase_series

        if i < len(custom_mode):
            entity_conf = custom_mode[i]
            await ctx.rh.post_data(
                mode_series,
                ctx.idx,
                entity_conf["entity_id"],
                entity_conf["device_class"],
                entity_conf["unit_of_measurement"],
                entity_conf["friendly_name"],
                type_var="categorical",
                **ctx.common_kwargs,
            )
            cols.append(mode_col_name)
        if i < len(custom_phase):
            entity_conf = custom_phase[i]
            await ctx.rh.post_data(
                phase_series,
                ctx.idx,
                entity_conf["entity_id"],
                entity_conf["device_class"],
                entity_conf["unit_of_measurement"],
                entity_conf["friendly_name"],
                type_var="categorical",
                **ctx.common_kwargs,
            )
            cols.append(phase_col_name)
    return cols


async def publish_data(
    input_data_dict: dict,
    logger: logging.Logger,
    save_data_to_file: bool | None = False,
    opt_res_latest: pd.DataFrame | None = None,
    entity_save: bool | None = False,
    dont_post: bool | None = False,
) -> pd.DataFrame:
    """
    Publish the data obtained from the optimization results.

    All posts of one publish together take at most retrieve_hass._PUBLISH_TOTAL_TIMEOUT
    seconds, the control entities first; the entities left after that are not posted
    (not retried). The result's ``attrs["entities_not_posted"]`` is the number of entities
    not posted or not confirmed: the posts not sent, and a post still running at the
    deadline (Home Assistant may have received it). No Home Assistant entity carries this
    number. The parameters are those of :func:`_publish_data`.
    """
    with _one_publish(logger) as publish:
        opt_res = await _publish_data(
            input_data_dict, logger, save_data_to_file, opt_res_latest, entity_save, dont_post
        )
    if opt_res is not None:
        opt_res.attrs["entities_not_posted"] = publish.not_posted
    return opt_res


async def _publish_data(
    input_data_dict: dict,
    logger: logging.Logger,
    save_data_to_file: bool | None = False,
    opt_res_latest: pd.DataFrame | None = None,
    entity_save: bool | None = False,
    dont_post: bool | None = False,
) -> pd.DataFrame:
    """
    Publish the data obtained from the optimization results.

    :param input_data_dict:  A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging object
    :param save_data_to_file: If True we will read data from optimization results in dayahead CSV file
    :type save_data_to_file: bool, optional
    :return: The output data of the optimization readed from a CSV file in the data folder
    :rtype: pd.DataFrame
    :param entity_save: Save built entities to data_path/entities
    :type entity_save: bool, optional
    :param dont_post: Do not post to Home Assistant. Works with entity_save
    :type dont_post: bool, optional

    """
    logger.info("Publishing data to HASS instance")
    # Parse Parameters
    params = _get_params(input_data_dict)
    # Check for Entity Publishing (Prefix mode)
    publish_prefix = params["passed_data"].get("publish_prefix", "")
    if not save_data_to_file and publish_prefix != "" and not dont_post:
        opt_res = await _publish_from_saved_entities(input_data_dict, logger, params)
        if opt_res is not None:
            opt_res.attrs["emhass_schema_version"] = EMHASS_SCHEMA_VERSION
            return opt_res
    # Load Optimization Results (if not passed)
    if opt_res_latest is None:
        opt_res_latest = _load_opt_res_latest(input_data_dict, logger, save_data_to_file)
        if opt_res_latest is None:
            return None
    # A failed/infeasible optimization yields a results frame with only the
    # optim_status column (see Optimization.perform_optimization); the forecast
    # and battery columns are absent. Publishing it would crash on the first
    # lookup (e.g. opt_res_latest["P_Load"]). Surface the failure instead.
    if "P_Load" not in opt_res_latest.columns:
        status = "unknown"
        if "optim_status" in opt_res_latest.columns and not opt_res_latest.empty:
            status = opt_res_latest["optim_status"].iloc[0]
        logger.error(
            "Optimization result is incomplete (status: %s); nothing to publish. "
            "Run a successful optimization before publishing.",
            status,
        )
        return None
    # Determine Closest Index
    if "step_duration_seconds" in opt_res_latest:
        # A shortened plan's rows are still intervals of the native grid: publish the
        # one running now ("nearest" could pick the next). Row 0 may be published
        # before its effective start, so the actuator can apply it at that instant.
        index = opt_res_latest.index
        now = pd.Timestamp(utils._get_now()).tz_convert(index.tz)
        idx_closest = index.get_indexer([now], method="ffill")[0]
        end = index[-1] + pd.Timedelta(
            seconds=float(opt_res_latest["step_duration_seconds"].iloc[-1])
        )
        if idx_closest < 0 or now >= end:
            logger.error("Shortened first-step plan does not cover this time; nothing published")
            return None
    else:
        idx_closest = _get_closest_index(
            input_data_dict["retrieve_hass_conf"], opt_res_latest.index
        )
    # Create Context
    common_kwargs = {
        "publish_prefix": publish_prefix,
        "save_entities": entity_save,
        "dont_post": dont_post,
    }
    ctx = PublishContext(
        input_data_dict=input_data_dict,
        params=params,
        idx=idx_closest,
        common_kwargs=common_kwargs,
        logger=logger,
    )
    # Publish Data Components. The control entities first (battery, grid, the curtailment
    # and hybrid inverter setpoints, deferrable loads and their command states, thermal
    # loads), then status, costs and prices, then the forecasts: when Home Assistant is too
    # slow for the whole publish, what is left out is the forecasts. _publish_rank orders
    # saved entities the same way. The power sensors are chosen before the first post, so
    # a plan column they lack is logged and skipped like a missing battery column.
    power_posts = _forecast_and_setpoint_posts(ctx, opt_res_latest)
    battery = await _publish_battery_data(ctx, opt_res_latest)
    grid = await _publish_grid(ctx, opt_res_latest)
    await _publish_power_posts(ctx, opt_res_latest, [p for p in power_posts if p.setpoint])
    deferrable = await _publish_deferrable_loads(ctx, opt_res_latest)
    deferrable_states = await _publish_deferrable_states(ctx, opt_res_latest)
    thermal = await _publish_thermal_loads(ctx, opt_res_latest)
    # Both derived (not opt_res columns, see their own docstrings), published as a
    # side-effect without being added to cols_published - same convention as
    # _publish_deferrable_states.
    await _publish_comfort_targets(ctx, opt_res_latest)
    await _publish_load_plans(ctx, opt_res_latest)
    await _maybe_record_legionella_completion(ctx, opt_res_latest)
    manual_load_commitments = await _maybe_record_manual_load_commitments(ctx, opt_res_latest)
    await _publish_manual_load_actions(ctx, manual_load_commitments)
    ev_targets = await _publish_ev_targets(ctx, opt_res_latest)
    status_and_costs = await _publish_status_and_costs(ctx, opt_res_latest)
    await _publish_power_posts(ctx, opt_res_latest, [p for p in power_posts if not p.setpoint])
    forecasts = [post.column for post in power_posts]
    # The summary's columns, in the order of the groups below
    cols_published = (
        forecasts
        + deferrable
        + deferrable_states
        + thermal
        + ev_targets
        + battery
        + grid
        + status_and_costs
    )
    # Return Summary DataFrame
    opt_res = opt_res_latest[cols_published].loc[[opt_res_latest.index[idx_closest]]]
    opt_res.attrs["emhass_schema_version"] = EMHASS_SCHEMA_VERSION
    return opt_res


async def continual_publish(
    input_data_dict: dict, entity_path: pathlib.Path, logger: logging.Logger
):
    """
    If continual_publish is true and a entity file saved in /data_path/entities, continually publish sensor on freq rate, updating entity current state value based on timestamp

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param entity_path: Path for entities folder in data_path
    :type entity_path: Path
    :param logger: The passed logger object
    :type logger: logging.Logger
    """
    logger.info("Continual publish thread service started")
    freq = input_data_dict["retrieve_hass_conf"].get(
        "optimization_time_step", pd.to_timedelta(1, "minutes")
    )
    while True:
        # Sleep for x seconds (using current time as a reference for time left)
        time_zone = input_data_dict["retrieve_hass_conf"]["time_zone"]
        period = freq.total_seconds()
        sleep_seconds = period - (datetime.now(time_zone).timestamp() % period)
        await asyncio.sleep(sleep_seconds)
        # Delegate processing to helper function to reduce complexity. A
        # transient failure in a single cycle (e.g. a half-written entity file
        # read mid-publish) must not kill the background task: log it and retry
        # on the next interval, otherwise published sensors freeze until restart.
        try:
            freq = await _publish_and_update_freq(input_data_dict, entity_path, logger, freq)
        except asyncio.CancelledError:
            # Task cancellation (e.g. shutdown) must propagate, never be retried.
            # CancelledError is a BaseException so the broad except below would
            # not catch it anyway; this makes that intent explicit.
            raise
        except Exception as e:
            # The type only: the error's text can quote Home Assistant's reply
            logger.error(
                f"continual_publish cycle failed; retrying next interval ({error_type(e)})"
            )
            logger.debug("continual_publish cycle failed at:\n%s", error_frames(e))
    return False


async def _publish_and_update_freq(input_data_dict, entity_path, logger, current_freq):
    """
    Helper to process entity publishing and frequency updates.
    Returns the (potentially updated) frequency.
    """
    # Guard clause: if path doesn't exist, do nothing and return current freq
    if not os.path.exists(entity_path):
        return current_freq
    entity_path_contents = os.listdir(entity_path)
    # Guard clause: if directory is empty, do nothing
    if not entity_path_contents:
        return current_freq
    # Loop through all saved entity files, their posts together in a bounded time and the
    # control entities first
    with _one_publish(logger):
        for entity in await _in_publish_order(entity_path_contents, entity_path):
            # Skip metadata and any in-flight atomic-write temp files: entity and
            # metadata files are committed via a "<name>.<...>.tmp" + os.replace, and
            # that temp file can be momentarily visible to this directory listing.
            if entity != default_metadata_json and not entity.endswith(".tmp"):
                await publish_json(
                    entity,
                    input_data_dict,
                    entity_path,
                    logger,
                    "continual_publish",
                )
    # Retrieve entity metadata from file
    metadata = await _read_saved_metadata(entity_path)
    # Check if freq should be shorter
    if metadata is not None and metadata.get("lowest_time_step") is not None:
        return pd.to_timedelta(metadata["lowest_time_step"], "minutes")
    return current_freq


def _saved_attributes(entity_metadata: dict, entity_id: str, logger: logging.Logger) -> dict | None:
    """The extra attributes saved for an entity (#1150), or None.

    metadata.json is a plain file, so a value that is not a dict is ignored with a warning
    rather than stopping the publish of every saved entity.
    """
    attributes = entity_metadata.get("attributes")
    if attributes is None or isinstance(attributes, dict):
        return attributes
    logger.warning(
        "Ignoring the saved attributes of %s: expected an object in metadata.json, got %s",
        entity_id,
        type(attributes).__name__,
    )
    return None


async def publish_json(
    entity: dict,
    input_data_dict: dict,
    entity_path: pathlib.Path,
    logger: logging.Logger,
    reference: str | None = "",
):
    """
    Extract saved entity data from .json (in data_path/entities), build entity, post results to post_data

    :param entity: json file containing entity data
    :type entity: dict
    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param entity_path: Path for entities folder in data_path
    :type entity_path: Path
    :param logger: The passed logger object
    :type logger: logging.Logger
    :param reference: String for identifying who ran the function
    :type reference: str, optional

    """
    # Retrieve entity metadata from file
    metadata = await _read_saved_metadata(entity_path)
    if metadata is None:
        logger.error(f"unable to locate metadata.json in: {entity_path}")
        return False
    # Round current timecode (now)
    now_precise = datetime.now(input_data_dict["retrieve_hass_conf"]["time_zone"]).replace(
        second=0, microsecond=0
    )
    # Retrieve entity data from file
    entity_data = pd.read_json(entity_path / entity, orient="index")
    # Remove ".json" from string for entity_id
    entity_id = entity.replace(".json", "")
    # Adjust Dataframe from received entity json file
    entity_data.columns = [metadata[entity_id]["name"]]
    entity_data.index.name = "timestamp"
    entity_data.index = pd.to_datetime(entity_data.index).tz_convert(
        input_data_dict["retrieve_hass_conf"]["time_zone"]
    )
    entity_data.index.freq = pd.to_timedelta(
        int(metadata[entity_id]["optimization_time_step"]), "minutes"
    )
    # Calculate the current state value
    if input_data_dict["retrieve_hass_conf"]["method_ts_round"] == "nearest":
        idx_closest = entity_data.index.get_indexer([now_precise], method="nearest")[0]
    elif input_data_dict["retrieve_hass_conf"]["method_ts_round"] == "first":
        idx_closest = entity_data.index.get_indexer([now_precise], method="ffill")[0]
    elif input_data_dict["retrieve_hass_conf"]["method_ts_round"] == "last":
        idx_closest = entity_data.index.get_indexer([now_precise], method="bfill")[0]
    if idx_closest == -1:
        idx_closest = entity_data.index.get_indexer([now_precise], method="nearest")[0]
    # Call post data
    if reference == "continual_publish":
        logger.debug("Auto Published sensor:")
        logger_levels = "DEBUG"
    else:
        logger_levels = "INFO"
    # post/save entity
    await input_data_dict["rh"].post_data(
        data_df=entity_data[metadata[entity_id]["name"]],
        idx=idx_closest,
        entity_id=entity_id,
        device_class=dict.get(metadata[entity_id], "device_class"),
        unit_of_measurement=metadata[entity_id]["unit_of_measurement"],
        friendly_name=metadata[entity_id]["friendly_name"],
        type_var=metadata[entity_id].get("type_var", ""),
        save_entities=False,
        logger_levels=logger_levels,
        extra_attributes=_saved_attributes(metadata[entity_id], entity_id, logger),
    )
    return entity_data[metadata[entity_id]["name"]]


def _parse_bool_arg(value: str) -> bool:
    """Parse a boolean command line value; argparse `type=bool` reads any text as True."""
    value = value.lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}")


def _package_root(file: str = __file__) -> pathlib.Path | None:
    """The root of the installed emhass package when it is installed from its source
    tree: the folder that holds ``src/emhass`` (``/app`` in the Docker image), where the
    default config.json is looked for. None for any other layout (a wheel in
    site-packages, a package folder copied elsewhere) and when that folder would be the
    file system's root: then no derived data folder is exempt."""
    package = pathlib.Path(file).resolve().parent
    root = package.parent.parent
    if package.parent.name != "src" or root == root.parent:
        return None
    return root


def _no_parent_step(path) -> bool:
    """``path`` as written has no ``..`` component (a ``..`` after a link climbs from where
    the link points, which the string does not show)."""
    return ".." not in pathlib.PurePath(str(path)).parts


def _real(path) -> str:
    """``path`` as the disk resolves it, as a comparable string."""
    return state_files._norm(os.path.realpath(str(path)))


def _is_folder(path, folder) -> bool:
    """``path`` names ``folder``: as written (no ``..``, the same normalised string)."""
    return _no_parent_step(path) and state_files._norm(path) == state_files._norm(folder)


def _is_link(path: str) -> bool:
    """``path`` is a symbolic link or, on Windows, a junction."""
    return os.path.islink(path) or os.path.isjunction(path)


def _no_link_below(path, folder) -> bool:
    """No component of ``path`` below ``folder`` (the last one included) is a link or a
    junction. ``path`` is inside ``folder`` as a string. A link there leads somewhere else
    on the disk and can be changed between this check and the use of the path, so it makes
    the path count as outside here (_in_folder), and main() stops for it before that
    matters (cli_link_refusal). The check fails closed: a component that is not there
    (FileNotFoundError, NotADirectoryError) is no link, but one that cannot be looked at
    (no permission, a path that is too long, a bad name) counts as a link."""
    start = os.path.abspath(str(folder))
    below = pathlib.PurePath(os.path.abspath(str(path))).parts[len(pathlib.PurePath(start).parts) :]
    current = start
    for part in below:
        current = os.path.join(current, part)
        try:
            os.lstat(current)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, ValueError):
            return False
        if _is_link(current):
            return False
    return True


def _in_folder(path, folder) -> bool:
    """``path`` is ``folder`` or inside it: as written (no ``..``), with no link or junction
    below ``folder``, and on the disk."""
    return (
        _no_parent_step(path)
        and state_files._within(state_files._norm(path), state_files._norm(folder))
        and _no_link_below(path, folder)
        and state_files._within(_real(path), _real(folder))
    )


def _written_inside(path, folder) -> bool:
    """``path`` is ``folder`` or inside it once its ``..`` steps are applied (strings only)."""
    return state_files._within(state_files._norm(path), state_files._norm(folder))


PARENT_STEP_TEXT = (
    "A path with '..' in it that leads into the folder DATA_PATH names or into the emhass "
    "installation is not accepted: write the path without '..' (for --data, --config or the "
    "data folder next to the configuration file), and run emhass again"
)
LINK_TEXTS = {
    "data": (
        "The folder --data names is not accepted: its path goes through a link or a junction "
        "below the folder DATA_PATH names. Name the real folder, without links, and run "
        "emhass again"
    ),
    "config": (
        "The folder of the configuration file (--config, or the default configuration file) "
        "is not accepted: its path goes through a link or a junction below the folder "
        "DATA_PATH names. Name the real folder, without links, and run emhass again"
    ),
    "derived": (
        "The data folder next to the configuration file is not accepted: it is a link or a "
        "junction below the folder DATA_PATH names, or its path goes through one. Make it a "
        "real folder, or name a real folder with --data, and run emhass again"
    ),
}
DATA_PATH_TEXT = (
    "DATA_PATH must be the absolute path of a folder, written without '..', and not the root "
    "of a file system: set it to the folder EMHASS keeps its own files in ("
    + ("for example C:\\emhass\\data\\" if os.name == "nt" else "/data/ in the Docker image")
    + "), and run emhass again"
)


def cli_data_path_refusal() -> str | None:
    """The fixed error text when DATA_PATH is set but is not the absolute path of a folder
    written without ``..``, or is the root of a file system (a drive root on Windows): every
    path would then count as inside it. None when it is not set or is sound."""
    env_private = os.getenv("DATA_PATH")
    if not env_private:
        return None
    path = pathlib.PurePath(env_private)
    if not path.is_absolute() or ".." in path.parts or path == pathlib.PurePath(path.anchor):
        return DATA_PATH_TEXT
    return None


def cli_parent_step_refusal(config_path, data_path) -> str | None:
    """The fixed error text when, with DATA_PATH set, the data folder or the configuration's
    folder is written with ``..`` and, once the ``..`` is applied, is inside the folder
    DATA_PATH names, or the configuration's folder is the emhass installation (the folder
    _package_root names, where the files are trusted). Such a path would count as outside
    (the string and the disk can disagree about it), and the run could only read input,
    so the command line stops and asks for the path without ``..``. None otherwise."""
    env_private = os.getenv("DATA_PATH")
    if not env_private:
        return None
    root = _package_root()
    folder = pathlib.Path(config_path).parent
    if not _no_parent_step(data_path) and _written_inside(data_path, env_private):
        return PARENT_STEP_TEXT
    if not _no_parent_step(folder) and (
        _written_inside(folder, env_private)
        or (root is not None and state_files._norm(folder) == state_files._norm(root))
    ):
        return PARENT_STEP_TEXT
    return None


def cli_link_refusal(config_path, data_path, data_given: bool = True) -> str | None:
    """The fixed error text (one of LINK_TEXTS, naming which folder is at fault, never a
    path) when, with DATA_PATH set, the data folder (``--data``, or the folder next to the
    configuration file when ``data_given`` is False) or the configuration's folder is
    inside the folder DATA_PATH names as written and a component below that folder is a
    link or a junction (whatever it leads to, and a component that cannot be looked at
    counts as one). Such a path can be pointed elsewhere between the check and the use, so
    the command line stops and asks for the real folder. A path outside DATA_PATH as
    written is not looked at here: it is read for input only (see cli_input_only), and a
    link there that leads into DATA_PATH does not make its target input. Called after
    cli_parent_step_refusal, so no path has ``..`` left that leads into DATA_PATH. Without
    --data the configuration's folder is looked at first, because the derived data folder
    is below it. None otherwise."""
    env_private = os.getenv("DATA_PATH")
    if not env_private:
        return None
    checks = [("config", pathlib.Path(config_path).parent), ("data", data_path)]
    if data_given:
        checks.reverse()
    else:
        checks[1] = ("derived", data_path)
    for kind, path in checks:
        if _written_inside(path, env_private) and not _no_link_below(path, env_private):
            return LINK_TEXTS[kind]
    return None


def cli_private_path(data_path: pathlib.Path, data_given: bool) -> pathlib.Path:
    """The command line's private folder: where it keeps its own files in a shared layout,
    its data signing key, and the one folder where untagged pickles still load.

    With DATA_PATH set (the Docker image sets DATA_PATH=/data/, the web server's folder),
    the folder DATA_PATH names, whether the data folder is the --data folder or, without
    --data, ``<config folder>/data``. A data folder outside DATA_PATH (``--data
    /share/emhass``, or ``--config /share/config.json`` without --data) is then a shared
    layout, read for input only; one inside it keeps its files where it is and shares the
    web server's signing key (see cli_input_only for what counts as inside). One exception
    keeps the image's ``docker exec ... emhass --action ...`` as it was: without --data,
    the data folder of the installation itself (``<package root>/data``, ``/app/data`` in
    the image, see _package_root) is its own private folder, so the command line does not
    touch the web server's files. Only that exact folder, written without ``..`` (the
    strings are compared, the disk is not asked); a folder below it or anywhere else under
    the package root is not. Without DATA_PATH (a checkout or a pip install) the data folder, as before."""
    env_private = os.getenv("DATA_PATH")
    if not env_private:
        return pathlib.Path(data_path)
    root = None if data_given else _package_root()
    if root is not None and _is_folder(data_path, root / "data"):
        return pathlib.Path(data_path)
    return pathlib.Path(env_private)


def cli_input_only(data_path: pathlib.Path, private_path: pathlib.Path) -> bool:
    """With DATA_PATH set, whether the data folder is read for input only: it is not inside
    the folder DATA_PATH names as written, or (see _in_folder) it is written with ``..``,
    has a link or a junction below that folder, or is not inside it on the disk. Such a
    folder counts as outside DATA_PATH, so EMHASS keeps its own files in the DATA_PATH
    folder. (main() never gets here with a ``..`` that leads into DATA_PATH or a link below
    it: cli_parent_step_refusal and cli_link_refusal stop it first; as a rule here they
    still count as outside.) False for the command line's own folder (the installation's
    data folder, see cli_private_path) and without DATA_PATH."""
    env_private = os.getenv("DATA_PATH")
    if not env_private or pathlib.Path(private_path) == pathlib.Path(data_path):
        return False
    return not _in_folder(data_path, env_private)


def cli_secrets_path(config_path: pathlib.Path) -> pathlib.Path | None:
    """The secrets file the command line reads without --secrets: ``secrets_emhass.yaml``
    next to the configuration file, as before, unless DATA_PATH is set and the
    configuration's folder is neither inside the folder DATA_PATH names (with no link or
    junction below it, see _in_folder; main() has stopped such a folder before this, see
    cli_link_refusal) nor the emhass installation itself (the folder _package_root names;
    as written without ``..``). A folder others can write, such as
    ``/share``, could otherwise hold
    a secrets file that sends the Home Assistant token from the environment to a server of
    its choosing. Then the default the image uses: the file SECRETS_PATH names, else
    ``secrets_emhass.yaml`` in the installation (``/app/secrets_emhass.yaml``), else none
    (the secrets come from the environment: EMHASS_URL, EMHASS_KEY, SUPERVISOR_TOKEN)."""
    folder = pathlib.Path(config_path).parent
    derived = folder / "secrets_emhass.yaml"
    env_private = os.getenv("DATA_PATH")
    if not env_private:
        return derived
    root = _package_root()
    if _in_folder(folder, env_private) or (root is not None and _is_folder(folder, root)):
        return derived
    if os.getenv("SECRETS_PATH"):
        return pathlib.Path(os.environ["SECRETS_PATH"])
    return root / "secrets_emhass.yaml" if root is not None else None


SECRETS_NOT_READ_TEXT = (
    "A secrets_emhass.yaml next to the configuration file is not read: that folder is not the "
    "folder DATA_PATH names or one inside it, and not the emhass installation folder itself, "
    "so what is in it (the Home Assistant URL and token, the time zone, the location) is not "
    "used. If you trust that file, pass --secrets <path> to read it"
)


def _warn_on_console(logger, handler, message: str) -> None:
    """A WARNING in the log and, when the log goes to a file only (``handler`` is a file
    handler, from --log2file True), on the console too. When the logger fell back to a
    console handler (the log file could not be opened) the line is already there once."""
    logger.warning(message)
    if isinstance(handler, logging.FileHandler):
        console = logging.StreamHandler()
        console.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        console.handle(
            logger.makeRecord(logger.name, logging.WARNING, __file__, 0, message, (), None)
        )


async def main():
    r"""Define the main command line entry function.

    This function may take several arguments as inputs. You can type `emhass --help` to see the list of options:

    - action: Set the desired action, options are: perfect-optim, dayahead-optim,
      naive-mpc-optim, publish-data, forecast-model-fit, forecast-model-predict, forecast-model-tune,
      forecast-calibration, pv-bias-calibration

    - config: Define path to the config.yaml file

    - costfun: Define the type of cost function, options are: profit, cost, self-consumption

    - log2file: Define if we should log to a file or not

    - params: Configuration parameters passed from data/options.json if using the add-on

    - runtimeparams: Pass runtime optimization parameters as dictionnary

    - debug: Use True for testing purposes

    """
    # Parsing arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action",
        type=str,
        help="Set the desired action, options are: perfect-optim, dayahead-optim,\
        naive-mpc-optim, publish-data, forecast-model-fit, forecast-model-predict, forecast-model-tune,\
        forecast-calibration, pv-bias-calibration",
    )
    parser.add_argument(
        "--config", type=str, help="Define path to the config.json/defaults.json file"
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="String of configuration parameters passed",
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Define path to the data folder (input .csv and .pkl files), by default "
        "<config folder>/data. Without the DATA_PATH environment variable it is also "
        "where EMHASS keeps its own files (models, results, the log, the signing key), "
        "as before. With DATA_PATH set (the Docker image sets DATA_PATH=/data/) the "
        "signing key is in the DATA_PATH folder, and a data folder outside it is read "
        "for input only: EMHASS keeps its own files in the DATA_PATH folder. This holds "
        "for --data and for <config folder>/data alike. A path inside the DATA_PATH folder "
        "with a link or a junction below it, or with a '..' component that leads into it, "
        "is refused with an error and exit status 2: name the real folder, without links "
        "and without '..'. Only the data folder of the emhass installation itself (the folder "
        "that holds src/emhass, /app in the image; a wheel install has none), as "
        "<config folder>/data without --data (/app/data from no --config or --config "
        "/app/config.json), keeps all its files, as before",
    )
    parser.add_argument("--root", type=str, help="Define path emhass root")
    parser.add_argument(
        "--costfun",
        type=str,
        default="profit",
        help="Define the type of cost function, options are: profit, cost, self-consumption",
    )
    parser.add_argument(
        "--log2file",
        type=_parse_bool_arg,
        default=False,
        help="Define if we should log to a file or not",
    )
    parser.add_argument(
        "--secrets",
        type=str,
        default=None,
        help="Define secret parameter file (secrets_emhass.yaml) path, read as given. "
        "Without it, secrets_emhass.yaml next to the configuration file; but with "
        "DATA_PATH set and the configuration neither in the DATA_PATH folder (or a folder "
        "inside it) nor in the emhass installation folder itself (--config "
        "/share/config.json), the file SECRETS_PATH "
        "names, else secrets_emhass.yaml in the installation (/app in the image), else "
        "none: the secrets then come from the environment (EMHASS_URL, EMHASS_KEY, "
        "SUPERVISOR_TOKEN)",
    )
    parser.add_argument(
        "--runtimeparams",
        type=str,
        default=None,
        help="Pass runtime optimization parameters as dictionnary",
    )
    parser.add_argument(
        "--debug",
        type=_parse_bool_arg,
        default=False,
        help="Use True for testing purposes",
    )
    args = parser.parse_args()

    # The path to the configuration files
    if args.config is not None:
        config_path = pathlib.Path(args.config)
    else:
        config_path = pathlib.Path(str(utils.get_root(__file__, num_parent=3) / "config.json"))
    if args.data is not None:
        data_path = pathlib.Path(args.data)
    else:
        data_path = config_path.parent / "data/"
    if args.root is not None:
        root_path = pathlib.Path(args.root)
    else:
        root_path = utils.get_root(__file__, num_parent=1)
    # A DATA_PATH that is not sound, a path with ".." that leads into it, or a path with a
    # link below it: stop before anything is read or written
    refusal = (
        cli_data_path_refusal()
        or cli_parent_step_refusal(config_path, data_path)
        or cli_link_refusal(config_path, data_path, args.data is not None)
    )
    if refusal is not None:
        utils.get_logger(__name__, {}, save_to_file=False)[0].error(refusal)
        raise SystemExit(2)
    secrets_not_derived = False
    if args.secrets is not None:
        secrets_path = pathlib.Path(args.secrets)
    else:
        secrets_path = cli_secrets_path(config_path)
        secrets_not_derived = secrets_path != config_path.parent / "secrets_emhass.yaml"

    associations_path = root_path / "data/associations.csv"
    defaults_path = root_path / "data/config_defaults.json"

    emhass_conf = {}
    emhass_conf["config_path"] = config_path
    emhass_conf["data_path"] = data_path
    emhass_conf["private_path"] = cli_private_path(data_path, args.data is not None)
    if cli_input_only(data_path, emhass_conf["private_path"]):
        emhass_conf["input_only"] = True
    state_files.register_private(emhass_conf["private_path"])
    emhass_conf["root_path"] = root_path
    emhass_conf["associations_path"] = associations_path
    emhass_conf["defaults_path"] = defaults_path
    # A --data folder that is not the private folder is input only (state_files)
    shared = state_files.settle_layout(emhass_conf)
    # create logger
    logger, ch = utils.get_logger(__name__, emhass_conf, save_to_file=bool(args.log2file))
    if shared:
        logger.info(
            "The data folder "
            + str(emhass_conf["input_path"])
            + " is read for input files only: it is not inside the folder DATA_PATH names, "
            "where EMHASS keeps its own files: " + str(emhass_conf["data_path"])
        )
    if secrets_not_derived:
        not_read = (
            "secrets_emhass.yaml is not read from the folder of the configuration file "
            + str(config_path.parent)
            + ", which is not the folder DATA_PATH names or one inside it, and not the emhass "
            "installation folder itself; "
            + (
                "reading " + str(secrets_path)
                if secrets_path is not None
                else "no secrets file is read, the secrets come from the environment "
                "(EMHASS_URL, EMHASS_KEY, SUPERVISOR_TOKEN)"
            )
        )
        logger.info(not_read + ". Pass --secrets to read a secrets file of your choice")
        if os.path.lexists(config_path.parent / "secrets_emhass.yaml"):
            # The settings in it (URL, token, time zone, location, ...) are lost: say so
            _warn_on_console(logger, ch, SECRETS_NOT_READ_TEXT)

    # Check paths
    logger.debug("config path: " + str(config_path))
    logger.debug("data path: " + str(data_path))
    logger.debug("root path: " + str(root_path))
    if not associations_path.exists():
        logger.error("Could not find associations.csv file in: " + str(associations_path))
        logger.error("Try setting config file path with --associations")
        return False
    if not config_path.exists():
        logger.warning("Could not find config.json file in: " + str(config_path))
        logger.warning("Try setting config file path with --config")
    if secrets_path is not None and not secrets_path.exists():
        logger.warning("Could not find secrets file in: " + str(secrets_path))
        logger.warning("Try setting secrets file path with --secrets")
    if not os.path.isdir(data_path):
        logger.error("Could not find data folder in: " + str(data_path))
        logger.error("Try setting data path with --data")
        return False
    if not os.path.isdir(emhass_conf["data_path"]):
        # A shared layout keeps EMHASS's own files in the folder DATA_PATH names
        logger.error("Could not find the folder DATA_PATH names: " + str(emhass_conf["data_path"]))
        return False
    if shared:
        # The latest results an older version left in the data folder, taken over once
        imported, refused = state_files.import_previous_results(emhass_conf, logger)
        if refused:
            state_files.warn_leftover_files(emhass_conf, logger, imported, refused)
    if not os.path.isdir(root_path):
        logger.error("Could not find emhass/src folder in: " + str(root_path))
        logger.error("Try setting emhass root path with --root")
        return False

    # Additional argument
    try:
        parser.add_argument(
            "--version",
            action="version",
            version="%(prog)s " + last_run.emhass_version(),
        )
        args = parser.parse_args()
    except Exception:
        logger.info(
            "Version not found for emhass package. Or importlib exited with PackageNotFoundError.",
        )

    # Setup config
    config = {}
    # Check if passed config file is yaml of json, build config accordingly
    if config_path.exists():
        # Safe: Use pathlib's suffix instead of regex to avoid ReDoS
        file_extension = config_path.suffix.lstrip(".").lower()

        if file_extension:
            match file_extension:
                case "json":
                    config = await utils.build_config(
                        emhass_conf, logger, defaults_path, config_path
                    )
                case "yaml" | "yml":
                    config = await utils.build_config(
                        emhass_conf, logger, defaults_path, config_path=config_path
                    )
                case _:
                    logger.warning(
                        f"Unsupported config file format: .{file_extension}, building parameters with only defaults"
                    )
                    config = await utils.build_config(emhass_conf, logger, defaults_path)
        else:
            logger.warning("Config file has no extension, building parameters with only defaults")
            config = await utils.build_config(emhass_conf, logger, defaults_path)
    else:
        # If unable to find config file, use only defaults_config.json
        logger.warning("Unable to obtain config.json file, building parameters with only defaults")
        config = await utils.build_config(emhass_conf, logger, defaults_path)
    if type(config) is bool and not config:
        raise Exception("Failed to find default config")

    # Obtain secrets from secrets_emhass.yaml?
    params_secrets = {}
    emhass_conf, built_secrets = await utils.build_secrets(
        emhass_conf, logger, secrets_path=secrets_path
    )
    params_secrets.update(built_secrets)

    # Build params
    params = await utils.build_params(emhass_conf, params_secrets, config, logger)
    if type(params) is bool:
        raise Exception("A error has occurred while building parameters")
    # Add any passed params from args to params
    if args.params:
        params.update(orjson.loads(args.params))
    # A dry run is the web server's dry-run URL. Asked for here, in the runtime
    # parameters or in --params' passed_data, it is refused rather than run
    # live, which would replace the plan the caller meant to keep.
    try:
        runtime = orjson.loads(args.runtimeparams) if args.runtimeparams else {}
    except orjson.JSONDecodeError:
        runtime = {}  # reported where the parameters are read
    for asked in (runtime, params.get("passed_data")):
        problem = (
            utils.dry_run_request_problem(asked, dry_run=False) if isinstance(asked, dict) else None
        )
        if problem:
            logger.error(problem)
            raise Exception(problem)

    # #1128: pure caller-fed calibration bypasses set_input_data_dict()
    # entirely. In particular, it must not contact Home Assistant, construct an
    # optimizer, write config, or apply its recommendation.
    if args.action == "pv-bias-calibration":
        result = await pv_bias_calibration(args.runtimeparams, logger)
        logger.info(result)
        ch.close()
        logger.removeHandler(ch)
        return result

    input_data_dict = await set_input_data_dict(
        emhass_conf,
        args.costfun,
        orjson.dumps(params).decode("utf-8"),
        args.runtimeparams,
        args.action,
        logger,
        args.debug,
    )
    if type(input_data_dict) is bool:
        raise Exception("A error has occurred while creating action objects")

    # Perform selected action
    if args.action == "perfect-optim":
        opt_res = await perfect_forecast_optim(input_data_dict, logger, debug=args.debug)
        action_result = opt_res
    elif args.action == "dayahead-optim":
        opt_res = await dayahead_forecast_optim(input_data_dict, logger, debug=args.debug)
        action_result = opt_res
    elif args.action == "naive-mpc-optim":
        opt_res = await naive_mpc_optim(input_data_dict, logger, debug=args.debug)
        action_result = opt_res
    elif args.action == "forecast-model-fit":
        action_result = await forecast_model_fit(input_data_dict, logger, debug=args.debug)
        opt_res = None
    elif args.action == "forecast-model-predict":
        if args.debug:
            _, _, mlf = await forecast_model_fit(input_data_dict, logger, debug=args.debug)
        else:
            mlf = None
        action_result = await forecast_model_predict(
            input_data_dict, logger, debug=args.debug, mlf=mlf
        )
        opt_res = None
    elif args.action == "forecast-model-tune":
        if args.debug:
            _, _, mlf = await forecast_model_fit(input_data_dict, logger, debug=args.debug)
        else:
            mlf = None
        action_result = await forecast_model_tune(
            input_data_dict, logger, debug=args.debug, mlf=mlf
        )
        opt_res = None
    elif args.action == "forecast-calibration":
        await forecast_calibration(input_data_dict, logger)
        opt_res = None
        action_result = opt_res
    elif args.action == "regressor-model-fit":
        action_result = await regressor_model_fit(input_data_dict, logger, debug=args.debug)
        opt_res = None
    elif args.action == "regressor-model-predict":
        if args.debug:
            mlr = await regressor_model_fit(input_data_dict, logger, debug=args.debug)
        else:
            mlr = None
        action_result = await regressor_model_predict(
            input_data_dict, logger, debug=args.debug, mlr=mlr
        )
        opt_res = None
    elif args.action == "export-influxdb-to-csv":
        action_result = await export_influxdb_to_csv(input_data_dict, logger)
        opt_res = None
    elif args.action == "publish-data":
        opt_res = await publish_data(input_data_dict, logger)
        action_result = opt_res
    else:
        logger.error("The passed action argument is not valid")
        logger.error(
            "Try setting --action: perfect-optim, dayahead-optim, naive-mpc-optim, forecast-model-fit, forecast-model-predict, forecast-model-tune, forecast-calibration, pv-bias-calibration, export-influxdb-to-csv or publish-data"
        )
        opt_res = None
        action_result = opt_res
    logger.info(opt_res)
    # Flush the logger
    ch.close()
    logger.removeHandler(ch)
    return action_result


_PV_HORIZON_MIN_OBSERVATIONS = 40  # a small multiple of pv_shading_kalman's own per-anchor minimum


async def refit_pv_horizon_model(input_data_dict: dict, logger: logging.Logger) -> dict | None:
    """Learn a per-direction PV shading/horizon profile from historical
    production, reusing the Kalman innovation-gate math already used for
    sensorless window/door detection (see pv_shading_kalman.py's own
    module docstring for why this is not a literal continuously-tracked
    Kalman state).

    Compares actual PV output (sensor_power_photovoltaics) against an
    unobstructed clear-sky PVLib simulation
    (Forecast._calculate_pvlib_power with apply_horizon_mask=False - it
    must never mask against a profile it may itself be in the middle of
    updating) driven by Open-Meteo historical weather
    (Forecast.get_historical_weather_from_open_meteo, added earlier this
    session), over a pv_horizon_refit_window_days window. The persisted
    profile (pv_horizon_profile.json) is only ever read at forecast time
    when pv_horizon_learning_enabled is true (see
    Forecast._apply_pv_horizon_mask) - this action always runs when
    invoked regardless of that flag, so a user can inspect a learned
    profile before switching it on.

    When sensor_power_photovoltaics_per_panel is configured (one entity_id
    per physical panel, e.g. optimizers/microinverters), this also learns a
    profile per panel - useful to localize a fixed, partial obstruction (a
    chimney affecting only some panels) that a single combined production
    sensor cannot distinguish from a full-width one. Diagnostics only (shown
    in the pv-horizon-refit result, not applied to the forecast); currently
    only supported with a single PV orientation group.

    :param input_data_dict: A dictionnary with multiple data used by the action functions
    :type input_data_dict: dict
    :param logger: The passed logger object
    :type logger: logging.Logger
    :return: A summary dict for the web UI, or None when failed
    :rtype: dict | None
    """
    from pvlib.irradiance import get_total_irradiance

    from emhass.pv_shading_kalman import (
        AZIMUTH_RENDER_SPACING_DEG,
        aggregate_horizon_profile,
        aggregate_partial_transmittance_surface,
        classify_hard_object_instants,
        classify_shaded_instants,
        compute_geometrically_blind_azimuths,
        compute_self_shading_curve,
        compute_sun_path_envelope,
        estimate_empirical_diffuse_transmission_factor,
    )

    optim_conf = input_data_dict["optim_conf"]
    retrieve_hass_conf = input_data_dict["retrieve_hass_conf"]
    emhass_conf = input_data_dict["emhass_conf"]
    rh = input_data_dict["rh"]
    fcst = input_data_dict["fcst"]

    pv_sensor = retrieve_hass_conf.get("sensor_power_photovoltaics", "")
    if not pv_sensor:
        logger.error("pv-horizon-refit: sensor_power_photovoltaics is not configured")
        return None
    panel_sensors = [
        s for s in retrieve_hass_conf.get("sensor_power_photovoltaics_per_panel", []) if s
    ]

    window_days = int(optim_conf.get("pv_horizon_refit_window_days", 60))
    days_list = utils.get_days_list(window_days)
    if not await rh.get_data(days_list, [pv_sensor, *panel_sensors]):
        logger.error("pv-horizon-refit: failed to retrieve history from Home Assistant/InfluxDB")
        return None
    if pv_sensor not in rh.df_final.columns:
        logger.error("pv-horizon-refit: no data retrieved for %s", pv_sensor)
        return None
    actual = rh.df_final[pv_sensor].dropna()
    if actual.empty:
        logger.error("pv-horizon-refit: no valid PV production data in the fetched window")
        return None

    try:
        weather = await fcst.get_historical_weather_from_open_meteo(
            days_list, ["ghi", "dni", "dhi", "outdoor_temp", "wind_speed"]
        )
    except Exception:
        logger.error(
            "pv-horizon-refit: failed to fetch historical weather from Open-Meteo", exc_info=True
        )
        return None
    weather = weather.rename(columns={"outdoor_temp": "temp_air"})
    # Open-Meteo's historical archive is hourly-only - a plain nearest-value
    # reindex duplicates each hour's reading across every sub-hourly actual
    # production timestamp, producing an artificial step in the "expected"
    # clear-sky simulation exactly on the hour (real irradiance never jumps
    # like that). Interpolating linearly in time between the two surrounding
    # real hourly readings removes that step - it doesn't invent information
    # about what truly happened between those two readings (a brief passing
    # cloud can still be missed), but it stops a purely artificial
    # discontinuity from masquerading as a shading-relevant signal.
    combined_index = weather.index.union(actual.index)
    weather = (
        weather.reindex(combined_index).interpolate(method="time").reindex(actual.index).dropna()
    )

    common_index = actual.index.intersection(weather.index)
    if len(common_index) < _PV_HORIZON_MIN_OBSERVATIONS:
        logger.error(
            "pv-horizon-refit: only %d aligned rows of actual production + weather over %d "
            "days - too little to learn anything from.",
            len(common_index),
            window_days,
        )
        return None
    actual = actual.loc[common_index]
    weather = weather.loc[common_index]

    expected = fcst._calculate_pvlib_power(weather, apply_horizon_mask=False).reindex(common_index)
    # shaded (broad gate - any statistically significant deficit) feeds
    # the new partial-transmittance surface below; hard_blocked (strict,
    # >=95%-blocked gate) feeds aggregate_horizon_profile - the "solid
    # obstruction" horizon proper. See classify_hard_object_instants's own
    # docstring for why these are deliberately two different tests.
    shaded = classify_shaded_instants(actual, expected)
    hard_blocked = classify_hard_object_instants(actual, expected)
    angles = Forecast.compute_solar_angles(
        weather, retrieve_hass_conf["Latitude"], retrieve_hass_conf["Longitude"]
    )

    previous = await load_json_blob(emhass_conf, "pv_horizon_profile.json", logger, default=None)
    previous_profile = (previous or {}).get("profile")
    previous_partial_surface = (previous or {}).get("profile_partial_transmittance")
    forgetting_factor = float(optim_conf.get("pv_horizon_refit_forgetting_factor", 0.7))
    profile = aggregate_horizon_profile(
        hard_blocked,
        angles["solar_azimuth"],
        angles["solar_elevation"],
        actual,
        expected,
        previous_profile,
        forgetting_factor,
    )
    # Genuinely partial attenuation (a tree canopy letting a varying
    # fraction of light through depending on exactly where in its canopy
    # the sun sits) - a separate, additional 2D (azimuth x elevation)
    # layer applied on top of the hard-object horizon above, since a
    # single scalar transmittance per azimuth can't represent it. Gated
    # at apply-time against the sun's own real yearly elevation envelope
    # (persisted below), computed once here rather than on every forecast
    # call - it only depends on site latitude/longitude, not on anything
    # that changes between refits.
    partial_surface = aggregate_partial_transmittance_surface(
        shaded,
        hard_blocked,
        angles["solar_azimuth"],
        angles["solar_elevation"],
        actual,
        expected,
        previous_partial_surface,
        forgetting_factor,
    )
    sun_min_curve, sun_max_curve = compute_sun_path_envelope(
        retrieve_hass_conf["Latitude"], retrieve_hass_conf["Longitude"]
    )

    plant_conf = input_data_dict["plant_conf"]  # also reused below (n_groups etc.)
    self_shading_curve_combined = compute_self_shading_curve(
        plant_conf["surface_tilt"][0], plant_conf["surface_azimuth"][0], AZIMUTH_RENDER_SPACING_DEG
    )

    # Empirical diffuse-light attenuation: a real-data alternative to
    # compute_diffuse_transmission_factor's purely theoretical integral
    # over the direct-beam horizon (which can't reflect an obstruction
    # that affects the sky dome differently than the direct-beam model
    # implies). Separates how much of the modeled DIRECT vs. DIFFUSE POA
    # share is actually getting through via a plain regression over
    # instants already confirmed clear of any known direct-beam shading -
    # see estimate_empirical_diffuse_transmission_factor's own docstring.
    poa = get_total_irradiance(
        surface_tilt=plant_conf["surface_tilt"][0],
        surface_azimuth=plant_conf["surface_azimuth"][0],
        solar_zenith=90.0 - angles["solar_elevation"],
        solar_azimuth=angles["solar_azimuth"],
        dni=weather["dni"],
        ghi=weather["ghi"],
        dhi=weather["dhi"],
    )
    poa_global_safe = poa["poa_global"].replace(0.0, np.nan)
    direct_share = (poa["poa_direct"] / poa_global_safe).fillna(0.0)
    diffuse_share = ((poa["poa_sky_diffuse"] + poa["poa_ground_diffuse"]) / poa_global_safe).fillna(0.0)
    confirmed_clear = ~shaded
    previous_diffuse_factors = (previous or {}).get("diffuse_transmission_factor")
    diffuse_transmission_factor = estimate_empirical_diffuse_transmission_factor(
        actual,
        expected,
        direct_share,
        diffuse_share,
        confirmed_clear,
        previous_diffuse_factors,
        forgetting_factor,
    )

    # Per-panel diagnostics: localizes shading to specific panels (e.g. a
    # chimney affecting only some of them) instead of only the combined
    # system total. Two supported plant_conf shapes:
    # - One orientation group: panels are physically identical, so the
    #   system-wide unobstructed simulation already computed above
    #   (expected) divided by the group's module count approximates each
    #   panel's own unobstructed baseline - no separate PVLib run needed.
    # - One orientation-group entry per panel, index-matched to
    #   sensor_power_photovoltaics_per_panel (e.g. a plant configured as
    #   N identical single-module/single-microinverter entries so the
    #   combined forecast caps each panel at its own real inverter rating):
    #   each panel's own exact PVLib simulation is used instead of the
    #   divided approximation.
    # A panel not currently configured/sensored keeps whatever was last
    # persisted for it (same carry-forward philosophy as the season split
    # in aggregate_horizon_profile), rather than being dropped from the file.
    # Geometrically-blind azimuths: purely from tilt/azimuth/site
    # location, no measurement needed - see compute_geometrically_blind_azimuths's
    # own docstring for why this matters (an anchor that can never be
    # tested stays at its cold-start default forever, indistinguishable
    # from a confirmed-clear reading unless told apart ahead of time).
    # Computed at AZIMUTH_RENDER_SPACING_DEG (not the coarser fitting
    # spacing) since these sets are consumed only by render_horizon_polar_grid's
    # fine-resolution chart, never by the live forecast mask. Only
    # well-defined for the combined/aggregate chart when every panel
    # shares one orientation - a multi-group plant has no single "blind
    # for the system as a whole" set.
    n_groups = len(plant_conf["surface_azimuth"])
    blind_azimuths_combined = (
        compute_geometrically_blind_azimuths(
            plant_conf["surface_tilt"][0],
            plant_conf["surface_azimuth"][0],
            retrieve_hass_conf["Latitude"],
            retrieve_hass_conf["Longitude"],
            spacing_deg=AZIMUTH_RENDER_SPACING_DEG,
        )
        if n_groups == 1
        else None
    )

    profile_per_panel = (previous or {}).get("profile_per_panel", {})
    partial_surface_per_panel = (previous or {}).get("profile_partial_transmittance_per_panel", {})
    blind_azimuths_per_panel: dict[str, set[int]] = {}
    self_shading_curve_per_panel: dict[str, dict[float, float | None]] = {}
    if panel_sensors:
        panel_expected_map: dict[str, pd.Series] = {}
        if n_groups == 1:
            module_count = plant_conf["modules_per_string"][0] * plant_conf["strings_per_inverter"][0]
            shared_expected = (expected / module_count).reindex(common_index)
            panel_expected_map = dict.fromkeys(panel_sensors, shared_expected)
            blind_azimuths_per_panel = dict.fromkeys(panel_sensors, blind_azimuths_combined)
            self_shading_curve_per_panel = dict.fromkeys(panel_sensors, self_shading_curve_combined)
        elif n_groups == len(panel_sensors):
            cec_databases = fcst._load_cec_databases()
            for i, sensor in enumerate(panel_sensors):
                panel_expected_map[sensor] = fcst._calculate_pvlib_power_for_index(
                    weather, i, apply_horizon_mask=False, cec_databases=cec_databases
                ).reindex(common_index)
                blind_azimuths_per_panel[sensor] = compute_geometrically_blind_azimuths(
                    plant_conf["surface_tilt"][i],
                    plant_conf["surface_azimuth"][i],
                    retrieve_hass_conf["Latitude"],
                    retrieve_hass_conf["Longitude"],
                    spacing_deg=AZIMUTH_RENDER_SPACING_DEG,
                )
                self_shading_curve_per_panel[sensor] = compute_self_shading_curve(
                    plant_conf["surface_tilt"][i],
                    plant_conf["surface_azimuth"][i],
                    AZIMUTH_RENDER_SPACING_DEG,
                )
        else:
            logger.warning(
                "pv-horizon-refit: sensor_power_photovoltaics_per_panel has %d sensor(s) "
                "but the PV plant config has %d orientation group(s) - expected either "
                "exactly 1 (divided across panels) or exactly %d (one config entry per "
                "panel, index-matched) - skipping per-panel refit.",
                len(panel_sensors),
                n_groups,
                len(panel_sensors),
            )

        # Peer reference for localizing which panel is responsible when
        # something's off, independent of the weather-anchored expectation
        # above (and its Open-Meteo hourly resolution ceiling): the best-
        # performing panel right now is the best available proxy for what
        # unobstructed output currently looks like. Needs at least 2
        # present panels - with only 1, "max across panels" is just that
        # panel itself (every peer-ratio trivially 1.0), which would
        # silently disable per-panel shading detection entirely below.
        present_panels = [s for s in panel_sensors if s in rh.df_final.columns]
        peer_reference = (
            rh.df_final[present_panels].max(axis=1) if len(present_panels) >= 2 else None
        )

        for sensor, panel_expected in panel_expected_map.items():
            if sensor not in rh.df_final.columns:
                continue
            panel_actual = rh.df_final[sensor].dropna()
            panel_common = panel_actual.index.intersection(panel_expected.index)
            if len(panel_common) < _PV_HORIZON_MIN_OBSERVATIONS:
                continue
            # hard_blocked (not the broader classify_shaded_instants) to
            # stay consistent with aggregate_horizon_profile's own
            # "solid obstruction" semantics - same reasoning as the
            # combined profile above. panel_shaded (the broader gate)
            # feeds this panel's own partial-transmittance surface below,
            # mirroring the combined shaded/hard_blocked split exactly.
            panel_hard_blocked = classify_hard_object_instants(
                panel_actual.loc[panel_common], panel_expected.loc[panel_common]
            )
            panel_shaded = classify_shaded_instants(
                panel_actual.loc[panel_common], panel_expected.loc[panel_common]
            )
            if peer_reference is not None:
                peer_common = panel_common.intersection(peer_reference.dropna().index)
                if len(peer_common) >= _PV_HORIZON_MIN_OBSERVATIONS:
                    # A moment where every panel dips together (weather, or
                    # a slow-moving obstruction currently covering the
                    # whole array) fails this peer test for all of them -
                    # AND, not replace, so that case is correctly left to
                    # the combined/system-wide profile above instead of
                    # being misattributed to one specific panel. Applied to
                    # both the hard-object and the broader shaded gate, so
                    # panel_shaded & ~panel_hard_blocked (the partial-
                    # transmittance surface's own input, same shape as the
                    # combined case) isn't corrupted by a whole-array dip
                    # that only the broader gate would otherwise still see.
                    peer_hard_blocked = classify_hard_object_instants(
                        panel_actual.loc[peer_common], peer_reference.loc[peer_common]
                    )
                    peer_shaded = classify_shaded_instants(
                        panel_actual.loc[peer_common], peer_reference.loc[peer_common]
                    )
                    panel_hard_blocked = panel_hard_blocked & peer_hard_blocked.reindex(
                        panel_common, fill_value=False
                    )
                    panel_shaded = panel_shaded & peer_shaded.reindex(
                        panel_common, fill_value=False
                    )
            profile_per_panel[sensor] = aggregate_horizon_profile(
                panel_hard_blocked,
                angles["solar_azimuth"].loc[panel_common],
                angles["solar_elevation"].loc[panel_common],
                panel_actual.loc[panel_common],
                panel_expected.loc[panel_common],
                profile_per_panel.get(sensor),
                forgetting_factor,
            )
            partial_surface_per_panel[sensor] = aggregate_partial_transmittance_surface(
                panel_shaded,
                panel_hard_blocked,
                angles["solar_azimuth"].loc[panel_common],
                angles["solar_elevation"].loc[panel_common],
                panel_actual.loc[panel_common],
                panel_expected.loc[panel_common],
                partial_surface_per_panel.get(sensor),
                forgetting_factor,
            )

    saved = await save_json_blob(
        emhass_conf,
        "pv_horizon_profile.json",
        {
            "profile": profile,
            "profile_per_panel": profile_per_panel,
            "profile_partial_transmittance": partial_surface,
            "profile_partial_transmittance_per_panel": partial_surface_per_panel,
            # String-keyed (JSON object keys must be strings) - converted
            # back to numeric in Forecast._apply_pv_horizon_mask.
            "sun_path_envelope": {
                "min": {str(k): v for k, v in sun_min_curve.items()},
                "max": {str(k): v for k, v in sun_max_curve.items()},
            },
            "diffuse_transmission_factor": diffuse_transmission_factor,
            "last_refit_iso": pd.Timestamp.now(tz="UTC").isoformat(),
        },
        logger,
    )
    if not saved:
        logger.error("pv-horizon-refit: failed to persist pv_horizon_profile.json")
        return None

    logger.info("pv-horizon-refit: updated horizon profile (%d anchors)", len(profile))
    result = {
        "pv_horizon_profile": profile,
        "n_shaded_instants": int(shaded.sum()),
        "n_observations": len(common_index),
        "blind_azimuths_combined": blind_azimuths_combined,
        "pv_horizon_partial_transmittance": partial_surface,
        "self_shading_curve_combined": self_shading_curve_combined,
        "sun_path_envelope": (sun_min_curve, sun_max_curve),
        "diffuse_transmission_factor": diffuse_transmission_factor,
    }
    if profile_per_panel:
        result["pv_horizon_profile_per_panel"] = profile_per_panel
        result["blind_azimuths_per_panel"] = blind_azimuths_per_panel
        result["self_shading_curve_per_panel"] = self_shading_curve_per_panel
        result["pv_horizon_partial_transmittance_per_panel"] = partial_surface_per_panel
    return result


async def _resolve_load_profiles(
    rh: RetrieveHass,
    optim_conf: dict,
    params_optim_conf: dict,
    retrieve_hass_conf: dict,
    params: dict,
    logger: logging.Logger,
) -> None:
    """Per-cycle WashData program discovery, for any deferrable load with
    load_washdata_enabled set AND a configured load_washdata_device -
    independent of is_manual_load (see associations.csv: "being a washing
    machine" and "being manually dispatched" are orthogonal). Runs inside
    set_input_data_dict, before Forecast/OptimizationCache/Optimization are
    built - unlike most other per-load fields, this is NOT frozen at
    config-save time: it's read fresh on every action call so a profile that
    WashData refines over more cycles is picked up automatically.

    load_washdata_enabled is checked explicitly (not just a non-empty
    device string) so that disabling the UI checkbox reliably turns this
    off even if load_washdata_device[k] still holds a previously-picked
    value underneath the now-hidden dropdown.

    For each enabled load with a configured device slug (e.g. "wasmachine"), fetches
    every entity via RetrieveHass.get_all_states() (a direct REST call,
    deliberately bypassing InfluxDB - see _fetch_ha_entity_payload's
    docstring) and discovers every learned program from the naming
    convention WashData's ha_washdata integration uses:
    sensor.<device>_profiel_<program>_aantal, whose attributes carry
    power_profile/power_profile_interval_min and whose numeric state is a
    run count. Ambiguity between multiple discovered programs is resolved
    two ways:
      - A manual load (is_manual_load[k]) with manual_load_program_select_sensor
        configured: read that entity's current option (e.g. WashData's own
        select.<device>_cyclusprogramma, which the human sets to the program
        they're about to run) and match it to a discovered program by slug -
        only a manual load can know this in advance, since a human is
        physically choosing it.
      - Otherwise (no select match, select unset/left on "auto_detect", or
        the load isn't manual): fall back to the most-used discovered
        program (highest run count), so an automatically-dispatched load can
        still benefit from a real learned power shape instead of a
        hand-typed load_programs guess.

    Only on a fully valid resolution does this swap that load's flat
    nominal_power_of_deferrable_loads[k] scalar for the resampled Watt
    sequence, mirroring the pre-existing load_type == "program_based"
    mechanism in _normalize_deferrable_load_categories.

    Mutates BOTH optim_conf (the object about to be used to build/cache the
    Optimization instance - see set_input_data_dict, where this and
    params["optim_conf"] are distinct dict objects by this point) and
    params_optim_conf (params["optim_conf"]) with the same values, so the
    resolved sequence is visible both to the solver's cache key/constraints
    and to _apply_manual_load_runtime_overrides / naive_mpc_optim /
    dayahead_forecast_optim, which all read params["optim_conf"].

    Any failure (HA unreachable, no learned program yet, missing/invalid
    profile attributes) is caught and logged per-load; that load's existing
    flat scalar values are left untouched, so it gracefully falls back to
    the flat model.
    """
    devices = optim_conf.get("load_washdata_device", []) or []
    enabled_flags = optim_conf.get("load_washdata_enabled", []) or []

    def _is_enabled(idx: int) -> bool:
        return bool(idx < len(enabled_flags) and enabled_flags[idx])

    if not any(
        _is_enabled(i) and str(device or "").strip()
        for i, device in enumerate(devices)
    ):
        return

    time_step = retrieve_hass_conf.get("optimization_time_step")
    if isinstance(time_step, (int, float)):
        time_step = pd.to_timedelta(time_step, "minutes")
    if not isinstance(time_step, pd.Timedelta) or time_step <= pd.Timedelta(0):
        return
    target_step_min = time_step / pd.Timedelta(minutes=1)

    is_manual_load = optim_conf.get("is_manual_load", []) or []
    program_select_sensors = retrieve_hass_conf.get("manual_load_program_select_sensor", []) or []
    ready_sensors = retrieve_hass_conf.get("manual_load_ready_sensor", []) or []

    all_states = None  # fetched lazily, once, only if a device is actually configured
    for k, device in enumerate(devices):
        device = str(device or "").strip()
        if not device or not _is_enabled(k):
            continue
        try:
            # A manual load that isn't "ready" must not resolve to a forced
            # sequence: _add_deferrable_load_constraints places a sequence
            # load's power pattern exactly once regardless of
            # operating_hours (meaningless for a sequence load, #887) - the
            # only thing that actually keeps it out of this cycle's plan is
            # never overwriting nominal_power_of_deferrable_loads[k] into a
            # list in the first place. Leaves the flat scalar untouched, so
            # the load falls through to the standard (non-sequence) path,
            # where _apply_manual_load_runtime_overrides's operating_hours=0
            # already means "optional". Does not know about an in-progress
            # commitment (that check lives in _apply_manual_load_runtime_
            # overrides, which runs later and has no visibility here) - a
            # load committed mid-cycle whose ready toggle flips off before
            # the next refresh keeps its already-resolved sequence from the
            # prior cycle's optim_conf, since this function only mutates
            # the current cycle's in-memory copy.
            if k < len(is_manual_load) and is_manual_load[k]:
                ready_sensor = str(ready_sensors[k]).strip() if k < len(ready_sensors) else ""
                if ready_sensor and await rh.get_current_state(ready_sensor) != 1.0:
                    logger.debug(
                        "Load %d ('%s'): manual load not ready (%s), skipping WashData "
                        "sequence resolution this cycle",
                        k,
                        device,
                        ready_sensor,
                    )
                    continue
            if all_states is None:
                all_states = await rh.get_all_states()
            prefix = f"sensor.{device}_profiel_"
            suffix = "_aantal"
            programs = []
            for state_obj in all_states:
                entity_id = str(state_obj.get("entity_id", ""))
                if not entity_id.startswith(prefix) or not entity_id.endswith(suffix):
                    continue
                attributes = state_obj.get("attributes") or {}
                sequence = utils._parse_profile_to_float_list(attributes.get("power_profile"))
                if not sequence:
                    continue
                try:
                    source_interval = float(attributes.get("power_profile_interval_min"))
                except (TypeError, ValueError):
                    source_interval = None
                if not source_interval or source_interval <= 0:
                    continue
                resampled = utils._resample_power_profile(sequence, source_interval, target_step_min)
                if not resampled:
                    continue
                try:
                    count = float(state_obj.get("state"))
                except (TypeError, ValueError):
                    count = 0.0
                slug = entity_id[len(prefix) : -len(suffix)]
                programs.append({"slug": slug, "power_pattern": resampled, "count": count})

            if not programs:
                logger.debug(
                    "Load %d: no learned WashData programs found yet for device '%s', "
                    "falling back to configured flat power/duration",
                    k,
                    device,
                )
                continue

            chosen = None
            if k < len(is_manual_load) and is_manual_load[k]:
                select_sensor = (
                    str(program_select_sensors[k]).strip()
                    if k < len(program_select_sensors)
                    else ""
                )
                if select_sensor:
                    payload = await rh.get_entity_state_and_attributes(select_sensor)
                    selected = str((payload or {}).get("state") or "").strip()
                    if selected and selected.lower() != "auto_detect":
                        selected_slug = re.sub(r"[^a-z0-9_]+", "_", selected.lower()).strip("_")
                        chosen = next((p for p in programs if p["slug"] == selected_slug), None)
                        if chosen is None:
                            logger.warning(
                                "Load %d: %s = '%s' doesn't match any discovered WashData "
                                "program for device '%s' (have: %s), falling back to most-used",
                                k,
                                select_sensor,
                                selected,
                                device,
                                ", ".join(p["slug"] for p in programs),
                            )

            if chosen is None:
                chosen = max(programs, key=lambda p: p["count"])

            resampled = chosen["power_pattern"]
            for oc in (optim_conf, params_optim_conf):
                nom = oc.get("nominal_power_of_deferrable_loads")
                if isinstance(nom, list) and k < len(nom):
                    nom[k] = list(resampled)
                op_hours = oc.get("operating_hours_of_each_deferrable_load")
                if isinstance(op_hours, list) and k < len(op_hours):
                    op_hours[k] = len(resampled)
                dispatch = oc.get("load_dispatch_mode")
                if isinstance(dispatch, list) and k < len(dispatch):
                    dispatch[k] = "program"

            logger.info(
                "Load %d ('%s'): resolved WashData program '%s' (%d steps at %.1f min, "
                "%d program(s) discovered)",
                k,
                device,
                chosen["slug"],
                len(resampled),
                target_step_min,
                len(programs),
            )
        except Exception as e:  # a WashData/HA hiccup must never break optimization
            logger.warning(
                "Load %d: error resolving WashData device '%s' (%s), falling back",
                k,
                device,
                e,
            )
            continue


def main_sync():
    """Sync wrapper for async main function - used as CLI entry point."""
    asyncio.run(main())


if __name__ == "__main__":
    main_sync()
