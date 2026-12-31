"""Experimental SCIP/MINLP dispatch path for a single ``weather_curve`` room.

Selected via ``optim_conf["weather_curve_solver"] == "minlp_scip"`` (default
``"milp"`` keeps the existing CVXPY/HiGHS path in
``Optimization._add_rc_physics_dispatch_milp_constraints`` entirely unchanged).

Why this is a separate module instead of an alternative branch inside one
room's constraint builder: CVXPY is DCP-only and cannot express the Carnot-COP
relation as a genuine nonlinear equality with a continuous supply temperature
- that relation only becomes expressible in CVXPY after discretizing supply
temperature into ``_RC_WEATHER_CURVE_SUPPLY_CANDIDATES`` exact one-hot
candidates (see that method's own docstring: Taylor and McCormick were tried
first and both were solver-exploitable). A genuinely continuous supply
temperature therefore needs a different solver for the whole per-call
problem, not just that one room's constraint - this module is that separate
problem, built directly against pyscipopt.

Scope, deliberately narrow (see memory/project_emhass_nuc_oom_milp_minlp.md
for the research this follows and AGENTS.md Section 5 on issue-first scope
for changes like this one): exactly one ``weather_curve`` room
(``supply_temp_is_decision_variable`` set on its ``thermal_battery`` block),
that room's ``cop_sensitivity`` at 0 (the general cop_scale correction would
need the same ratio re-derived as a nonlinear-in-supply_temp expression,
untested here), no boiler, exactly one EV charger if any (see
``_check_ev_eligibility``), ``costfun == "profit"``, at most one
battery on a single non-hybrid inverter with none of the real MILP's optional
battery extras (ramp-rate dynamics, self-discharge, SOC-dependent charge
derating, availability windows - see ``_check_battery_eligibility``).
``check_eligibility`` enforces all of this and returns a clear reason string
instead of ever silently falling back to the MILP path. ``perform_minlp_optimization``
accepts the same ``soc_init`` live-SOC passthrough the real MILP path's
``perform_optimization`` does; ``battery_target_state_of_charge`` is only the
fallback when the caller passes no live reading (``soc_init=None``).

Deferrable loads other than the room and the EV charger (see the ``k_ev``
branch below) match the real MILP's own ``param_target_energy`` semantics: a
total-energy requirement with no sequencing, freely splittable across the
horizon unless ``def_minimum_on_time`` says otherwise (see the load-building
loop below for the exact rule, including the one deliberate narrowing - a
``program_based`` load always gets a single contiguous block, stricter than
the MILP's own default for that case). A freely-splittable load with a
nonzero ``minimum_power_of_deferrable_loads`` entry dispatches at a
continuously-chosen power between that floor and its nominal ceiling on
every on-step, mirroring the real MILP's own ``min_power_of_deferrable_loads``
bound - a load with no minimum power (the common case, e.g.
Vaatwasser/washing_machine) still gets the simpler binary-at-ceiling
treatment. The EV charger is binary-at-ceiling only, regardless of any
configured minimum power: a real EVSE (e.g. a myenergi Zappi) has no
continuous-power service, only a small set of discrete charge modes, of
which only "Fast" is a deliberate, price-driven grid charge - and that mode
charges at a fixed, near-ceiling rate (confirmed against real household
PWM/current data), not a continuously commandable wattage. A load's
``nominal_power_of_deferrable_loads`` entry
may also be a list - the real MILP's own "sequence load" representation (a
genuine recorded power-over-time profile, e.g. from ``load_programs``) -
mirrored here exactly as a single contiguous placement of that profile,
never split or flattened to its average. A load type other than a plain
"on for N hours somewhere" or a profile is still out of scope (see
``check_eligibility``).

``heating_curve["max_ramp_c_per_h"]`` (optional, absent = unconstrained as
before) caps how fast ``supply_temp`` (the commanded setpoint) may change
between consecutive steps, in degrees per hour rather than per step so it
scales correctly with ``optimization_time_step``. ``heating_curve["supply_tau_h"]``
(optional, absent = instant tracking as before) instead models the heat
pump's own physical inertia as a first-order lag - a second variable,
``supply_actual``, chases ``supply_temp`` with that time constant (the same
EMA pattern already used for Q_emit/T_wall/T_mass), and it is
``supply_actual`` - the real water/refrigerant temperature - that the
Carnot-COP relation and the emitter's delta-T actually see, not the raw
setpoint. The two are independent and composable (a controller-imposed
command-rate limit vs. the water loop's own response lag) - set either, both,
or neither. Nothing in the real MILP path has an equivalent for either to
mirror; both are this module's own addition.

``heating_curve["min_on_time_h"]``/``["min_off_time_h"]`` (optional, absent =
unconstrained as before) give ``heat_on`` itself real anti-short-cycle
protection - the same concept the real MILP already applies to deferrable
loads (``def_minimum_on_time``/``off_time``), just never to its own
``heat_on``. Confirmed via a real 3-day run to matter a lot in practice:
without it, ``heat_on`` toggles almost every step and ``elec_hp`` swings
between near-zero and its peak within one step, because ``Q_emit``'s own EMA
barely damps that when ``tau_emit_h`` is only slightly longer than
``optimization_time_step``. Standard unit-commitment up/down-time
constraints, no extra binaries needed.

``heating_curve["water_loop_wh_per_c"]`` (optional, absent = no extra cost,
today's behavior) prices the heat needed to raise the water/refrigerant
loop's own temperature (not just the heat delivered to the room) through the
same COP as everything else - without this, ``supply_tau_h`` makes
``supply_actual`` rise realistically *slowly* but not realistically
*costly*, which is physically inconsistent (raising that same thermal mass
takes real energy). Deliberately NOT an extra COP penalty for the act of
ramping itself - a real, separate effect (compressor efficiency curves and
condenser approach-temperature both tend to worsen during fast transients),
but with no fitted data available to calibrate it, and stacking a second
unfitted guess on the first (``water_loop_wh_per_c`` already is one) was
judged not worth the extra speculation - noted here as a deliberately
out-of-scope refinement, not an oversight.

Validated end-to-end against the real MILP, including both real deferrable
loads and the grid/PV balance, on real household data (see
memory/project_emhass_nuc_oom_milp_minlp.md) - still an experimental path,
not a drop-in substitute for the MILP default.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading

import numpy as np
import pandas as pd

from emhass import utils
from emhass.thermal.thermal_mass_physics import (
    DEFAULT_X0,
    PARAM_NAMES,
    _facade_poa_vectorized,
    _facade_trig,
)

# Generous, not tight, bounds - same convention _add_rc_physics_dispatch_milp_constraints
# itself uses (correctness only needs the bound to contain every feasible value).
_TEMP_BOUND = (-20.0, 40.0)
_BIG_M_DELTA_SUPPLY = 150.0
_ELEC_HP_UB_W = 20000.0
_MIN_INV_COP, _MAX_INV_COP = 1.0 / 8.0, 1.0
# min_temperatures/max_temperatures are a soft floor/ceiling, not a hard one:
# a cold enough outdoor forecast combined with a high enough comfort target can
# make the hard version genuinely unreachable (confirmed on real data - see
# memory/project_emhass_rc_supply_temp_milp.md), which previously surfaced as a
# bare "Infeasible" with no plan at all. _MAX_COMFORT_SLACK_DEGREES bounds how
# far the room is allowed to miss the band; _COMFORT_SHORTFALL_PENALTY_PER_DEGREE
# mirrors optimization.py's own _COMFORT_VIOLATION_PENALTY_PER_DEGREE scale so
# the solver only ever uses slack when truly unavoidable, never as a cheaper
# alternative to heating.
_MAX_COMFORT_SLACK_DEGREES = 5.0
_COMFORT_SHORTFALL_PENALTY_PER_DEGREE = 1000.0
# lp_solver_mip_rel_gap is a RELATIVE tolerance, scaled against the whole
# objective - once _COMFORT_SHORTFALL_PENALTY_PER_DEGREE above makes that
# objective large (any real comfort shortfall), 1% of it can be many EUR,
# dwarfing the real electricity-cost savings (EV timing, battery cycling,
# COP) the rest of the model is built to find. Confirmed live: objective
# ~9832 (almost all comfort penalty), 1% gap left ~98 EUR of slack, hiding a
# COP sitting 4-5x above its own Carnot floor and a battery that never
# cycled again after one discharge. SCIP's gap/absgap stopping checks are
# independent ORs - whichever of (configured relative gap * objective) or
# limits/absgap is the LOOSER (larger) one is always satisfied first as the
# search's gap shrinks, so an absgap alone cannot tighten anything past
# whatever the relative gap already implies; only actually tightening the
# relative gap itself gives a bound that holds regardless of how large the
# comfort penalty happens to be. _MAX_EFFECTIVE_REL_GAP caps the EFFECTIVE
# relative gap used below (never looser than the caller's own config, which
# predates this large-magnitude penalty term); _MAX_ABS_GAP_EUR is kept
# alongside it for the opposite case (a small, comfort-penalty-free
# objective) where it can be the tighter of the two. lp_solver_timeout
# remains the backstop if proving this takes too long on a harder instance.
# 1e-5 was tried first and confirmed too aggressive on the real live
# instance (room+EV+battery+phase balance, not the smaller unit-test
# scenarios): combined with the 192 new cop_box_bin binaries the COP fix
# above adds, it hit the full lp_solver_timeout (180s) with gap=3.1 (310%!)
# and nodes=3947 - worse than the old 1% default's 2s/nodes=1. 1e-3 is a
# much smaller ask (10x tighter than the pre-fix 1%, not 100000x) and is
# the value to re-verify live before trusting it.
_MAX_EFFECTIVE_REL_GAP = 1e-3
_MAX_ABS_GAP_EUR = 0.01


class _MinlpWarmStartCache:
    """In-memory cache of the last accepted minlp_scip solution, to seed the
    next call's search instead of starting from scratch every time.

    Unlike command_line.py's OptimizationCache (which skips rebuilding the
    CVXPY problem itself), this module always rebuilds its pyscipopt model
    from scratch regardless - rebuilding here is cheap. What is expensive is
    the branch-and-bound search, and for a rolling horizon (the real
    naive-mpc-optim loop, called every cycle with the same number of steps n
    and the same dt_h, just a later first step) the previous cycle's
    solution is usually still close to feasible-and-good for the new one -
    shifted forward by however many steps elapsed between the two calls.
    Confirmed empirically (2026-12-31): 3 consecutive real 5-day
    naive-mpc-optim calls each took 162-181s with no speedup between them,
    because nothing here was warm-starting them.

    Thread-safe (same Lock pattern as OptimizationCache) since Supervisor's
    Gunicorn workers can solve concurrently.
    """

    _lock = threading.Lock()
    _key: tuple | None = None
    _first_step: pd.Timestamp | None = None
    _dt_h: float | None = None
    _values: dict[str, float] | None = None

    @classmethod
    def get(cls, key: tuple) -> tuple[pd.Timestamp, float, dict[str, float]] | None:
        with cls._lock:
            if cls._key != key or cls._values is None:
                return None
            return cls._first_step, cls._dt_h, cls._values

    @classmethod
    def set(cls, key: tuple, first_step: pd.Timestamp, dt_h: float, values: dict[str, float]) -> None:
        with cls._lock:
            cls._key, cls._first_step, cls._dt_h, cls._values = key, first_step, dt_h, values


def _apply_minlp_warm_start(
    m, key: tuple, first_step: pd.Timestamp, dt_h: float, logger: logging.Logger
) -> bool:
    """Seed ``m`` with the previous call's solution, time-shifted to this
    call's own first step, before ``m.optimize()``. Every per-timestep
    variable in this module is named "{prefix}_{t}" (or "{prefix}_{j}_{t}"
    for a per-load one) - t is always the trailing integer, so the old value
    for a variable named "{prefix}_{t}" is the cached one named
    "{prefix}_{t + shift}", shift being how many whole steps of dt_h fit
    between the two calls' first steps. A variable whose shifted name isn't
    in the cache (the horizon's new tail, or one that didn't exist last
    time) is simply left for SCIP to fill in itself - createPartialSol
    accepts a partial assignment by design.

    Deliberately permissive about *whether* to try this (a key mismatch or
    an unusable shift is never fatal, just skipped) because the real safety
    net is SCIP's own: addSol only ever accepts a solution that is actually
    feasible for THIS call's constraints, silently dropping it otherwise -
    so a stale or wrongly-shifted guess can only cost the (negligible) time
    spent building it, never bias or break the real result. Any exception
    here is therefore caught and logged, never raised - this is a pure speed
    heuristic, not part of correctness.

    Returns whether SCIP actually accepted the warm-started solution (True),
    purely so the caller/tests can tell - the production call site ignores
    it, since a False here is already harmless by design (see above).
    """
    cached = _MinlpWarmStartCache.get(key)
    if cached is None:
        logger.info("minlp_scip: warm start not attempted (nothing cached yet for this structure)")
        return False
    old_first_step, old_dt_h, old_values = cached
    if old_dt_h != dt_h:
        return False
    try:
        shift = round((first_step - old_first_step) / pd.Timedelta(hours=dt_h))
    except (TypeError, ValueError, OverflowError):
        return False
    try:
        sol = m.createPartialSol()
        matched = 0
        all_vars = m.getVars()
        for var in all_vars:
            prefix, _, suffix = var.name.rpartition("_")
            if not prefix or not suffix.lstrip("-").isdigit():
                continue
            old_name = f"{prefix}_{int(suffix) + shift}"
            if old_name in old_values:
                m.setSolVal(sol, var, old_values[old_name])
                matched += 1
        if not matched:
            m.freeSol(sol)
            return False
        accepted = bool(m.addSol(sol))
        # INFO, not DEBUG: this is the one line that tells an operator (or a
        # live log read after the fact) whether a given solve actually got a
        # warm start - the same visibility level as the "minlp_scip: status="
        # line right after it, which this is otherwise indistinguishable from
        # in a timelimit/timelimit comparison (shift=0 within the same 15-min
        # step, matched=all, STILL accepted=False, is a real and otherwise
        # silent failure mode worth seeing without re-running at DEBUG).
        logger.info(
            "minlp_scip: warm start offered (%d/%d vars matched, shift=%d steps), accepted=%s",
            matched,
            len(all_vars),
            shift,
            accepted,
        )
        return accepted
    except Exception as exc:  # pragma: no cover - a speed heuristic, never fatal
        logger.debug("minlp_scip: warm start skipped (%s)", exc)
        return False


def _save_minlp_warm_start(
    m, key: tuple, first_step: pd.Timestamp, dt_h: float, has_sol: bool, logger: logging.Logger
) -> None:
    """Record this call's solution for the next call's _apply_minlp_warm_start,
    once there is actually a solution worth reusing. Never fatal - see
    _apply_minlp_warm_start's own docstring for why a bad cache entry is
    harmless, not just a saving-side concern."""
    if not has_sol:
        return
    try:
        best = m.getBestSol()
        values = {var.name: m.getSolVal(best, var) for var in m.getVars()}
        _MinlpWarmStartCache.set(key, first_step, dt_h, values)
    except Exception as exc:  # pragma: no cover - a speed heuristic, never fatal
        logger.debug("minlp_scip: warm start not saved (%s)", exc)


def add_min_on_off_time_constraints(m, binary_var: list, min_on_steps: int, min_off_steps: int) -> None:
    """Standard unit-commitment minimum up/down-time constraints on an
    existing binary variable list, no extra binaries needed: "if the signal
    turns on/off at step t, it must stay that way for the next L steps."
    ``min_on_steps``/``min_off_steps`` <= 1 are each a no-op (nothing shorter
    than one step is enforceable in a per-step model anyway). Factored out of
    ``perform_minlp_optimization`` so it is unit-testable against a small
    standalone model, independent of the full RC/battery/load problem."""
    n = len(binary_var)
    for t in range(1, n):
        if min_on_steps > 1:
            for tau in range(t, min(t + min_on_steps, n)):
                m.addCons(binary_var[tau] >= binary_var[t] - binary_var[t - 1])
        if min_off_steps > 1:
            for tau in range(t, min(t + min_off_steps, n)):
                m.addCons(1 - binary_var[tau] >= binary_var[t - 1] - binary_var[t])


def _weather_curve_room_indices(optim_conf: dict) -> list[int]:
    def_load_config = optim_conf.get("def_load_config", []) or []
    out = []
    for k, cfg in enumerate(def_load_config):
        hc = cfg.get("thermal_battery") if isinstance(cfg, dict) else None
        if isinstance(hc, dict) and hc.get("supply_temp_is_decision_variable"):
            out.append(k)
    return out


def _ev_battery_load_indices(optim_conf: dict) -> list[int]:
    """Deferrable-load indices carrying an ``ev_battery`` config block
    (``utils._append_ev_deferrable_loads``) - dispatched with the dedicated
    SOC-recursion branch instead of the generic window/target-energy one."""
    def_load_config = optim_conf.get("def_load_config", []) or []
    out = []
    for k, cfg in enumerate(def_load_config):
        if isinstance(cfg, dict) and isinstance(cfg.get("ev_battery"), dict):
            out.append(k)
    return out


def _check_battery_eligibility(optim_conf: dict, plant_conf: dict) -> str | None:
    """Scoped battery support: exactly one battery, one (non-hybrid) inverter,
    none of the real MILP's optional extras (ramp-rate dynamics, self-discharge,
    SOC-dependent charge derating, availability windows) - those all need
    their own big-M machinery this module does not implement."""
    n_batt = int(plant_conf.get("number_of_batteries", 0) or 0)
    if n_batt != 1:
        return f"weather_curve_solver=minlp_scip supports exactly one battery; found {n_batt}"
    if int(plant_conf.get("number_of_inverters", 1) or 1) > 1 or plant_conf.get("inverter_is_hybrid"):
        return "weather_curve_solver=minlp_scip only supports a single, non-hybrid inverter with a battery"
    if optim_conf.get("set_battery_dynamic"):
        return "weather_curve_solver=minlp_scip does not support set_battery_dynamic=true (ramp-rate limits)"
    self_discharge = plant_conf.get("battery_self_discharge_power")
    if self_discharge not in (None, 0, 0.0):
        return "weather_curve_solver=minlp_scip does not support a nonzero battery_self_discharge_power yet"
    derating = plant_conf.get("battery_charge_power_derating")
    if derating:
        return "weather_curve_solver=minlp_scip does not support battery_charge_power_derating yet"
    return None


def _check_ev_eligibility(optim_conf: dict) -> str | None:
    """Scoped EV-charger support: exactly one charger. Its deferrable-load
    scope (fixed_power_non_splittable/program_based, a plain on-for-N-hours
    or profile block) is already enforced by the generic per-load scope loop
    in check_eligibility - this only scopes the EV-specific config surface
    itself."""
    num_chargers = int(optim_conf.get("number_of_ev_chargers", 0) or 0)
    if num_chargers != 1:
        return f"weather_curve_solver=minlp_scip supports exactly one EV charger; found {num_chargers}"
    return None


def check_eligibility(optim_conf: dict, plant_conf: dict, costfun: str) -> str | None:
    """None if ``minlp_scip`` is usable for this configuration, else why not."""
    try:
        import pyscipopt  # noqa: F401
    except ImportError:
        return (
            "weather_curve_solver=minlp_scip requires the optional 'pyscipopt' "
            "dependency (pip install 'emhass[scip]')"
        )
    rooms = _weather_curve_room_indices(optim_conf)
    if len(rooms) != 1:
        return (
            "weather_curve_solver=minlp_scip supports exactly one weather_curve "
            f"room (supply_temp_is_decision_variable); found {len(rooms)}"
        )
    k = rooms[0]
    hc = optim_conf["def_load_config"][k]["thermal_battery"]
    rc = hc.get("rc_physics_dispatch") or {}
    cop_sensitivity = float((rc.get("params") or {}).get("cop_sensitivity") or 0.0)
    if cop_sensitivity != 0.0:
        return (
            "weather_curve_solver=minlp_scip does not support a fitted "
            "cop_sensitivity != 0 yet (room has cop_sensitivity="
            f"{cop_sensitivity})"
        )
    if optim_conf.get("set_use_boiler"):
        return "weather_curve_solver=minlp_scip does not support set_use_boiler=true"
    if optim_conf.get("set_use_ev_charger"):
        reason = _check_ev_eligibility(optim_conf)
        if reason is not None:
            return reason
    if optim_conf.get("set_use_battery"):
        reason = _check_battery_eligibility(optim_conf, plant_conf)
        if reason is not None:
            return reason
    if costfun != "profit":
        return f"weather_curve_solver=minlp_scip only supports costfun='profit', got {costfun!r}"
    num_loads = int(optim_conf.get("number_of_deferrable_loads", 0) or 0)
    for j in range(num_loads):
        if j == k:
            continue
        hours = float((optim_conf.get("operating_hours_of_each_deferrable_load") or [0] * num_loads)[j] or 0.0)
        if hours <= 0:
            continue
        load_type = (optim_conf.get("load_type") or [""] * num_loads)[j]
        if load_type not in ("program_based", "fixed_power_non_splittable"):
            return (
                f"weather_curve_solver=minlp_scip only supports a plain on-for-N-hours "
                f"block for deferrable load {j} (load_type={load_type!r} not supported)"
            )
    return None


def _room_thermal_params(hc: dict) -> dict:
    rc = hc.get("rc_physics_dispatch") or {}
    p = rc.get("params") or {}
    values = [
        float(p[name]) if name in p and p[name] is not None else float(DEFAULT_X0[i])
        for i, name in enumerate(PARAM_NAMES)
    ]
    return dict(zip(PARAM_NAMES, values, strict=True))


def _solar_gain_arrays(
    opt, data_opt: pd.DataFrame, n: int, rc_params: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirrors _add_rc_physics_dispatch_milp_constraints's own solar-gain prep
    (horizontal_weight/facade_weight 0.35/0.65 are that method's own hardcoded
    defaults, reused here unchanged)."""

    def col(name, default=0.0):
        if name in data_opt.columns:
            return data_opt[name].to_numpy(dtype=float)
        return np.full(n, default)

    # Reuses the real Optimization._get_clean_outdoor_temp (its own
    # outdoor_temperature_forecast -> temp_air -> 15.0 fallback chain) instead
    # of only checking outdoor_temperature_forecast directly: the real
    # set_input_data_dict/open-meteo pipeline puts the actual forecast under
    # temp_air (pvlib's own column name), so the single-column check here
    # silently fell back to a flat 15.0C for every real dispatch call -
    # confirmed via a real 3-day run where curve_anchor stayed suspiciously
    # constant despite real, varying forecast weather.
    outdoor = opt._get_clean_outdoor_temp(data_opt, n)
    ghi, dni, dhi = col("ghi"), col("dni"), col("dhi")
    # Raw angle columns (degrees), sin/cos derived - same as
    # _add_rc_physics_dispatch_milp_constraints's own elev_arr/az_arr handling,
    # not a pair of pre-computed sin/cos columns.
    elev, az = col("solar_elevation", 0.0), col("solar_azimuth", 0.0)
    sun_alt_sin, sun_alt_cos = np.sin(np.radians(elev)), np.cos(np.radians(elev))
    sun_az_sin, sun_az_cos = np.sin(np.radians(az)), np.cos(np.radians(az))
    cos_tilt, sin_tilt, cos_az, sin_az = _facade_trig(
        rc_params["facade_azimuth_deg"], rc_params["facade_tilt_deg"]
    )
    poa = _facade_poa_vectorized(
        ghi, dni, dhi, sun_alt_sin, sun_alt_cos, sun_az_sin, sun_az_cos, cos_tilt, sin_tilt, cos_az, sin_az
    )
    q_solar = np.maximum(0.0, 0.35 * ghi + 0.65 * poa) / 1000.0
    wall_target = outdoor + rc_params["wall_solar_gain_c"] * q_solar
    solar_direction_gain = (
        rc_params["solar_gain_c_per_h"]
        + rc_params["solar_alt_sin_gain_c_per_h"] * sun_alt_sin
        + rc_params["solar_alt_cos_gain_c_per_h"] * sun_alt_cos
        + rc_params["solar_az_sin_gain_c_per_h"] * sun_az_sin
        + rc_params["solar_az_cos_gain_c_per_h"] * sun_az_cos
    )
    window_solar_total = np.maximum(0.0, solar_direction_gain) * q_solar  # blind_position assumed 0
    window_solar_convective = (1.0 - rc_params["window_solar_radiative_fraction"]) * window_solar_total
    window_solar_radiative = rc_params["window_solar_radiative_fraction"] * window_solar_total
    return outdoor, wall_target, (window_solar_convective, window_solar_radiative)


def _log_scip_time_breakdown(m, logger: logging.Logger) -> None:
    """Best-effort breakdown of where optimize() actually spent its solving
    time, beyond the single presolving_time/solving_time totals already
    logged by the caller - aggregated from SCIP's own full statistics dump
    (Model.writeStatisticsJson), which reports time per individual plugin
    (each heuristic, each separator/cut, each propagator, each branching
    rule) rather than per phase. Answers "where does the time go" when a
    solve is slow: e.g. mostly LP re-solves at B&B nodes vs. mostly
    primal heuristics vs. mostly cut separation. Never raises and never
    blocks the real result - this is diagnostic logging only, written to
    and read back from a throwaway temp file because pyscipopt only exposes
    this breakdown via a file write, not a return value.
    """
    try:
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            m.writeStatisticsJson(path)
            with open(path, encoding="utf-8") as f:
                stats = json.load(f)
        finally:
            os.remove(path)

        def _plugin_time_sum(section: dict) -> float:
            total = 0.0
            for entry in (section.get("plugins") or {}).values():
                for key in ("time", "exec_time", "total_time"):
                    if key in entry:
                        total += float(entry[key])
                        break
            return total

        lp_section = stats.get("lp") or {}
        lp_time = sum(
            float((lp_section.get(name) or {}).get("time", 0.0))
            for name in (
                "primal_lp",
                "dual_lp",
                "barrier_lp",
                "lex_dual_lp",
                "resolve_lp",
                "strongbranch_lp",
                "strongbranch_root_lp",
                "conflict_lp",
            )
        )
        heuristics_time = _plugin_time_sum(stats.get("heuristics") or {})
        separation_time = _plugin_time_sum(stats.get("separator") or {})
        propagation_time = _plugin_time_sum(stats.get("propagator") or {})
        branching_time = _plugin_time_sum(stats.get("branchrules") or {})
        logger.info(
            "minlp_scip: time breakdown - LP %.2fs, heuristics %.2fs, "
            "separation %.2fs, propagation %.2fs, branching %.2fs",
            lp_time,
            heuristics_time,
            separation_time,
            propagation_time,
            branching_time,
        )
    except Exception:  # pragma: no cover - diagnostics only, never fatal
        logger.debug("minlp_scip: time breakdown unavailable", exc_info=True)


def _add_phase_balance_constraints(
    m,
    optim_conf: dict,
    plant_conf: dict,
    data_opt: pd.DataFrame,
    p_def_var: dict[int, list],
    elec_hp: list,
    k_room: int,
    p_sto_pos: list | None,
    p_sto_neg: list | None,
    n: int,
    logger: logging.Logger,
) -> None:
    """Cap the combined power any single electrical phase (L1/L2/L3) draws
    from - or injects into - the grid, when plant_conf["number_of_phases"]
    is 2 or 3. A no-op (nothing added) otherwise, leaving every
    single-phase deployment byte-identical - mirrors
    optimization.py's own ``_add_phase_balance_constraints`` for this
    module's scope (room/EV/other deferrable loads, battery), including its
    tagging convention (``load_phase``/``battery_phase``, parsed by
    ``utils.resolve_phase_tag``) and its per-phase load/PV forecast columns
    (``p_load_phase_{L}``/``p_pv_phase_{L}``, optional - missing degrades to
    0, the safe direction of incompleteness). Unlike that method, a load or
    battery left unassigned (phase "") is simply excluded from every
    phase's sum here too - not a reason to add it to every phase, which
    would double-count it against the whole-house balance already enforced
    separately.
    """
    n_phases = int(plant_conf.get("number_of_phases", 1) or 1)
    if n_phases <= 1:
        return
    phase_labels = [f"L{i + 1}" for i in range(n_phases)]

    num_def_loads = int(optim_conf.get("number_of_deferrable_loads", 0) or 0)
    load_phase = optim_conf.get("load_phase", []) or []
    is_electric = optim_conf.get("is_electric_load", [True] * num_def_loads)
    battery_phase_raw = plant_conf.get("battery_phase", "")
    battery_phase = battery_phase_raw if isinstance(battery_phase_raw, list) else [battery_phase_raw]

    def _phase_limit_scalar(raw, i: int) -> float:
        if isinstance(raw, list):
            if len(raw) == n_phases:
                return float(raw[i])
            return float(raw[0]) if raw else 4000.0
        return float(raw) if raw is not None else 4000.0

    unknown_load_labels: set[str] = set()
    unknown_batt_labels: set[str] = set()

    # Pre-classify every load/battery once: each entry is (weight, key) -
    # weight=1.0 for a device pinned to exactly one phase, weight=1/len(labels)
    # for a "+"-combination device wired across more than one. The room's
    # own elec_hp is tagged via the same load_phase[k_room] entry as every
    # other load (see utils._append_generic_vectors's phase kwarg), but
    # isn't itself a member of p_def_var in this module - key "room" picks
    # elec_hp instead of p_def_var[k] below.
    load_terms_by_phase: dict[str, list[tuple[float, int | str]]] = {lbl: [] for lbl in phase_labels}
    for k in range(num_def_loads):
        if k != k_room and k not in p_def_var:
            continue
        if k < len(is_electric) and not bool(is_electric[k]):
            continue
        raw_tag = str(load_phase[k]).strip() if k < len(load_phase) else ""
        if not raw_tag:
            continue
        resolved = utils.resolve_phase_tag(raw_tag, phase_labels)
        if resolved is None:
            unknown_load_labels.add(raw_tag)
            continue
        weight = 1.0 / len(resolved)
        key = "room" if k == k_room else k
        for lbl in resolved:
            load_terms_by_phase[lbl].append((weight, key))

    batt_terms_by_phase: dict[str, list[float]] = {lbl: [] for lbl in phase_labels}
    if p_sto_pos is not None:
        raw_tag = str(battery_phase[0]).strip() if battery_phase else ""
        if raw_tag:
            resolved = utils.resolve_phase_tag(raw_tag, phase_labels)
            if resolved is None:
                unknown_batt_labels.add(raw_tag)
            else:
                weight = 1.0 / len(resolved)
                for lbl in resolved:
                    batt_terms_by_phase[lbl].append(weight)

    for i, label in enumerate(phase_labels):
        load_col = f"p_load_phase_{label}"
        pv_col = f"p_pv_phase_{label}"
        p_load_phase = (
            data_opt[load_col].to_numpy(dtype=float) if load_col in data_opt.columns else np.zeros(n)
        )
        p_pv_phase = (
            data_opt[pv_col].to_numpy(dtype=float) if pv_col in data_opt.columns else np.zeros(n)
        )
        max_import = _phase_limit_scalar(plant_conf.get("maximum_power_from_grid_per_phase", 4000), i)
        max_export = _phase_limit_scalar(plant_conf.get("maximum_power_to_grid_per_phase", 4000), i)
        load_terms = load_terms_by_phase[label]
        batt_terms = batt_terms_by_phase[label]
        if not load_terms and not batt_terms:
            # Nothing tagged to this phase contributes a solver variable -
            # g_phase would be a bare Python float, which pyscipopt's
            # addCons rejects (it needs a genuine expression). The
            # forecast-only load/PV split isn't itself something this
            # module's solver can act on without at least one tagged
            # device, so there is nothing to constrain here.
            continue
        for t in range(n):
            g_phase = float(p_load_phase[t]) - float(p_pv_phase[t])
            for weight, key in load_terms:
                g_phase = g_phase + weight * (elec_hp[t] if key == "room" else p_def_var[key][t])
            for weight in batt_terms:
                g_phase = g_phase - weight * (p_sto_pos[t] + p_sto_neg[t])
            m.addCons(g_phase <= max_import, name=f"phase_import_{label}_{t}")
            m.addCons(g_phase >= -max_export, name=f"phase_export_{label}_{t}")

    if unknown_load_labels:
        logger.warning(
            "load_phase contains phase label(s) %s not in the active phase set "
            "%s (number_of_phases=%d) - those loads are excluded from the "
            "per-phase power cap.",
            sorted(unknown_load_labels),
            phase_labels,
            n_phases,
        )
    if unknown_batt_labels:
        logger.warning(
            "battery_phase contains phase label(s) %s not in the active phase "
            "set %s (number_of_phases=%d) - the battery is excluded from "
            "the per-phase power cap.",
            sorted(unknown_batt_labels),
            phase_labels,
            n_phases,
        )


def perform_minlp_optimization(
    opt,
    data_opt: pd.DataFrame,
    p_pv: np.ndarray,
    p_load: np.ndarray,
    unit_load_cost: np.ndarray,
    unit_prod_price: np.ndarray,
    soc_init: float | list | None = None,
) -> pd.DataFrame:
    """Build and solve the scoped single-room problem; returns a DataFrame in
    the same column shape ``_perform_optimization_locked`` produces for the
    columns this scope touches (additive-only elsewhere - AGENTS.md Section 3
    rule 5).

    ``soc_init`` is the same live-SOC passthrough the real MILP path's
    ``perform_optimization`` already accepts (a bare float, or a one-element
    list under the single-battery calling convention); ``None`` falls back to
    ``battery_target_state_of_charge`` exactly as before.
    """
    from pyscipopt import Model, quicksum

    optim_conf, plant_conf = opt.optim_conf, opt.plant_conf
    logger: logging.Logger = opt.logger
    reason = check_eligibility(optim_conf, plant_conf, opt.costfun)
    if reason is not None:
        raise ValueError(reason)
    if isinstance(soc_init, (list, tuple)):
        soc_init = soc_init[0] if soc_init else None

    k_room = _weather_curve_room_indices(optim_conf)[0]
    hc = optim_conf["def_load_config"][k_room]["thermal_battery"]
    rc_params = _room_thermal_params(hc)
    ev_battery_indices = _ev_battery_load_indices(optim_conf)
    k_ev = ev_battery_indices[0] if ev_battery_indices else None
    n = opt.num_timesteps
    dt_h = float(opt.time_step)
    nominal_power_hp = float(plant_conf.get("heatpump_nominal_power", 0.0) or 0.0)
    if nominal_power_hp <= 0:
        raise ValueError(f"Load {k_room}: minlp_scip dispatch requires plant_conf['heatpump_nominal_power'] > 0.")

    start_temperature = float(hc.get("start_temperature", 20.0))
    min_temps = hc.get("min_temperatures") or [None, 18.0]
    max_temps = hc.get("max_temperatures") or [None, 24.0]
    # Per-step bounds, padded/extended to the full horizon - same semantics
    # as the real MILP's own Optimization._pad_temp_array (optimization.py
    # is out of scope to import from here, see utils.pad_temperature_array's
    # own docstring). By the time this module reads min_temperatures/
    # max_temperatures, utils.flatten_room_schedule has already resolved
    # any saved weekly comfort schedule (thermal_comfort.html /
    # room_thermal_schedule.json) into a real per-step array for a
    # heatpump_room_*-configured room - previously this collapsed that
    # whole array to ONE scalar (the first non-None entry) applied flat
    # across every step, silently discarding any such schedule.
    min_temp_arr = utils.pad_temperature_array(
        min_temps, n, float(next((v for v in min_temps if v is not None), 18.0))
    )
    max_temp_arr = utils.pad_temperature_array(
        max_temps, n, float(next((v for v in max_temps if v is not None), 24.0))
    )

    heating_curve = hc["heating_curve"]
    min_supply = float(heating_curve.get("min_supply", 25.0))
    max_supply = float(heating_curve.get("max_supply", 70.0))
    outdoor, wall_target, (window_solar_convective, window_solar_radiative) = _solar_gain_arrays(
        opt, data_opt, n, rc_params
    )
    curve_anchor = np.clip(
        heating_curve.get("offset", 40.0) + heating_curve.get("slope", -1.0) * outdoor, min_supply, max_supply
    )

    tau_emit, emit_gain = rc_params["tau_emit_h"], rc_params["emit_gain_per_h"]
    mass_tau, mass_gain = rc_params["mass_tau_h"], rc_params["mass_gain_per_h"]
    wall_tau, wall_to_mass_weight = rc_params["wall_tau_h"], rc_params["wall_to_mass_weight"]
    bias, carnot_eff = rc_params["bias_c_per_h"], rc_params["carnot_efficiency"]
    emitter_power_scale_w = rc_params["emitter_power_scale_w"]
    ua_base, ua_wind = rc_params["ua_base_per_h"], rc_params["ua_wind_per_h_per_speed"]
    wind_speed = (
        data_opt["wind_speed"].to_numpy(dtype=float) if "wind_speed" in data_opt.columns else np.zeros(n)
    )
    direction_loss = np.maximum(0.0, ua_base + ua_wind * wind_speed)

    emit_alpha = float(np.clip(dt_h / max(tau_emit, 1e-6), 0.0, 1.0))
    mass_alpha = float(np.clip(dt_h / max(mass_tau, 1e-6), 0.0, 1.0))
    wall_alpha = float(np.clip(dt_h / max(wall_tau, 1e-6), 0.0, 1.0))
    # h (below) is delta_supply = supply_actual - T_air[t-1], clipped to >= 0 -
    # it can never legitimately exceed max_supply (supply's own ceiling) minus
    # the lowest T_air is ever allowed to be. That floor is min_temp_arr's own
    # minimum for every t >= 1 (T_air[t] >= min_temp_arr[t] is a hard
    # constraint there) - but NOT for t=0, which is simply set to
    # start_temperature with no min/max check (a real cold room can start
    # below its own configured comfort floor, which is exactly why heating is
    # needed) - so the true floor is the lower of the two. This replaces the
    # flat, generic _BIG_M_DELTA_SUPPLY=150 with a bound derived from THIS
    # call's own config - always at least as tight, never tighter than
    # actually valid (min() with the generic constant is pure defensive
    # insurance, not expected to ever bind). Confirmed via minlp_scip's own
    # solve-time breakdown (LP/heuristics/propagation together over 90% of a
    # 180s timelimit solve on real data) that a looser-than-necessary bound
    # here measurably slows every downstream constraint that scales off it
    # (h/emit_raw/qemit_scaled/heat_rate_total/Q_emit's own EMA, via
    # q_emit_ub below).
    lowest_t_air_floor = min(float(np.min(min_temp_arr)) - _MAX_COMFORT_SLACK_DEGREES, start_temperature)
    big_m_delta_supply = min(max_supply - lowest_t_air_floor, _BIG_M_DELTA_SUPPLY)
    # Q_emit is an EMA of emit_raw (below), itself bounded by big_m_delta_supply,
    # so that same bound is already valid here - a convex combination of
    # values <= X is itself <= X.
    q_emit_ub = big_m_delta_supply

    m = Model("weather_curve_minlp")
    m.hideOutput()
    timeout = float(optim_conf.get("lp_solver_timeout", 45) or 45)
    m.setRealParam("limits/time", timeout)
    # SCIP's own limits/gap default is 0.0 - exact global optimality, no
    # tolerance - unlike the real MILP path's HiGHS solve, which already
    # honours this same lp_solver_mip_rel_gap (config_defaults.json ships
    # 0.01). Closing the last fraction of a percent of gap is often
    # disproportionately expensive on a non-convex MINLP, so leaving this
    # unset made every solve chase exact optimality regardless of what the
    # real MILP path accepts, and was a real factor in hitting
    # lp_solver_timeout on a long horizon. Mirror the same knob here.
    mip_gap = float(optim_conf.get("lp_solver_mip_rel_gap", 0.0) or 0.0)
    if mip_gap < 0:
        logger.warning("lp_solver_mip_rel_gap=%s is negative, using 0 (exact optimal)", mip_gap)
        mip_gap = 0.0
    elif mip_gap > 1:
        logger.warning("lp_solver_mip_rel_gap=%s exceeds 1.0 (100%%), clamping to 1.0", mip_gap)
        mip_gap = 1.0
    # See _MAX_EFFECTIVE_REL_GAP/_MAX_ABS_GAP_EUR above for why both are
    # needed: this module's own comfort-shortfall penalty can make the
    # configured relative gap alone hide real EUR-scale savings.
    mip_gap = min(mip_gap, _MAX_EFFECTIVE_REL_GAP)
    m.setRealParam("limits/gap", mip_gap)
    m.setRealParam("limits/absgap", _MAX_ABS_GAP_EUR)
    # SCIP's OBBT (optimization-based bound tightening) presolver/propagator
    # solves up to 2 extra LPs per "nonconvex" variable (its own default
    # scope: propagating/obbt/onlynonconvexvars) to tighten that variable's
    # bound beyond simple domain propagation - genuinely useful on a model
    # with a few such variables, but this one has one per timestep (the
    # Carnot-COP relation's own inv_cop_t, see this module's own docstring on
    # why it needs a real nonlinear solver at all), so OBBT's own cost scales
    # with the horizon. Confirmed live (2026-12-31, real room+battery+EV+
    # phase-balance model, 480 steps / 13656 vars, default settings): OBBT
    # alone used 171 of the 180s lp_solver_timeout (SCIP's own per-plugin
    # stats via writeStatisticsJson - the "propagation" time this module logs
    # is almost entirely this ONE propagator, not the many-rounds domain
    # propagation capping propagating/maxroundsroot controls, which was tried
    # first and had zero effect for exactly this reason), while leaving the
    # dual bound EXACTLY where it already was without it and nodes=1 (the
    # search never got to actually branch at all). Disabling it freed that
    # budget entirely to real search: nodes 1 -> 1608, propagation 170s ->
    # 3s, same unmoved dual bound either way - pure waste for this model's
    # shape, not a real tradeoff.
    m.setIntParam("propagating/obbt/freq", -1)
    m.setIntParam("propagating/obbt/maxprerounds", 0)

    T_air = [m.addVar(lb=_TEMP_BOUND[0], ub=_TEMP_BOUND[1], name=f"T_air_{t}") for t in range(n)]
    T_mass = [m.addVar(lb=_TEMP_BOUND[0], ub=_TEMP_BOUND[1], name=f"T_mass_{t}") for t in range(n)]
    T_wall = [m.addVar(lb=_TEMP_BOUND[0], ub=_TEMP_BOUND[1], name=f"T_wall_{t}") for t in range(n)]
    Q_emit = [m.addVar(lb=0.0, ub=q_emit_ub, name=f"Q_emit_{t}") for t in range(n)]
    supply_temp = [
        m.addVar(lb=min_supply, ub=float(curve_anchor[t]), name=f"supply_{t}") for t in range(n)
    ]
    # Optional ramp-rate limit on supply_temp, in degrees-per-hour so it scales
    # correctly with optimization_time_step (nothing in the real MILP path has
    # an equivalent for this exact decision variable to mirror, so this is this
    # module's own addition). None/absent keeps today's unconstrained behavior.
    # This is a hard cap on the *setpoint* itself (e.g. a controller-imposed
    # limit) - independent of, and composable with, supply_tau_h below (the
    # physical water loop's own lag behind whatever setpoint it is given).
    max_ramp_c_per_h = heating_curve.get("max_ramp_c_per_h")
    if max_ramp_c_per_h is not None:
        max_ramp_per_step = float(max_ramp_c_per_h) * dt_h
        for t in range(1, n):
            m.addCons(supply_temp[t] - supply_temp[t - 1] <= max_ramp_per_step)
            m.addCons(supply_temp[t - 1] - supply_temp[t] <= max_ramp_per_step)

    # Optional first-order lag modelling the heat pump's own physical inertia
    # (compressor ramp-up, water-loop thermal mass): the REAL flow temperature
    # (supply_actual) chases the commanded setpoint (supply_temp) with its own
    # time constant, the same EMA pattern already used for Q_emit/T_wall/T_mass
    # below - more physically grounded than a hard ramp cap (which only bounds
    # the worst case, not the actual response shape). Carnot-COP and the
    # emitter's delta-T both use supply_actual once this is set, since that is
    # the temperature the water/refrigerant loop - and so the physics - really
    # sees; supply_temp itself remains the solver's one true decision variable
    # (the commanded setpoint). None/absent keeps supply_actual == supply_temp.
    supply_tau_h = heating_curve.get("supply_tau_h")
    if supply_tau_h is not None:
        supply_alpha = float(np.clip(dt_h / max(float(supply_tau_h), 1e-6), 0.0, 1.0))
        supply_actual = [m.addVar(lb=min_supply, ub=max_supply, name=f"supply_actual_{t}") for t in range(n)]
        m.addCons(supply_actual[0] == supply_temp[0])
        for t in range(1, n):
            m.addCons(supply_actual[t] == supply_actual[t - 1] + supply_alpha * (supply_temp[t] - supply_actual[t - 1]))
    else:
        supply_actual = supply_temp

    heat_on = [m.addVar(vtype="B", name=f"heat_on_{t}") for t in range(n)]
    inv_cop = [m.addVar(lb=_MIN_INV_COP, ub=_MAX_INV_COP, name=f"inv_cop_{t}") for t in range(n)]
    # Pins inv_cop[t] to exactly max(_MIN_INV_COP, carnot_floor(t)) - see the
    # cop_{t}/cop_box_tie_{t}/cop_carnot_tie_{t} constraints below. Most
    # steps have a KNOWN regime - out_k (forecast, fixed) and supply_k's own
    # achievable range alone already decide which floor binds, before the
    # solver picks anything - and need no binary at all; only genuinely
    # ambiguous steps (where that achievable range straddles the COP-8 box
    # floor) get the disjunctive big-M tie, in cop_box_bin below (built
    # lazily, only for those steps). Correctness is unchanged (same pinned
    # value either way); what changes is the number of binaries the solver
    # has to branch on, which is what made this fix expensive to solve on
    # real data (see memory/project_emhass_nuc_oom_milp_minlp.md and this
    # room's own 180s timeouts right after this fix first shipped).
    #
    # carnot_floor(supply_k) is monotonically increasing in supply_k (more
    # algebra than physics: d/ds[(s-o)/(c*s)] = o/(c*s^2) > 0 for o,c,s > 0),
    # so its minimum/maximum over this step's own achievable supply_k range
    # occur exactly at that range's own endpoints.
    supply_k_lo = min_supply + 273.15
    # supply_actual[t]'s true ceiling: curve_anchor[t] itself when there is
    # no lag (supply_actual IS supply_temp then, already bounded by it); with
    # supply_tau_h set, supply_actual[t] is a convex combination of
    # supply_actual[t-1] and supply_temp[t] (see the EMA constraint above),
    # so by induction from supply_actual[0] == supply_temp[0] it can never
    # exceed the running max of curve_anchor up to t either - tighter than
    # the generic max_supply bound, and still exactly valid either way.
    supply_k_hi_arr = (
        np.maximum.accumulate(curve_anchor) if supply_tau_h is not None else curve_anchor
    ) + 273.15
    out_k_arr = np.asarray(outdoor, dtype=float) + 273.15
    floor_at_lo = (supply_k_lo - out_k_arr) / (carnot_eff * supply_k_lo)
    floor_at_hi = (supply_k_hi_arr - out_k_arr) / (carnot_eff * supply_k_hi_arr)
    cop_regime_carnot_always = floor_at_lo >= _MIN_INV_COP
    cop_regime_box_always = floor_at_hi <= _MIN_INV_COP
    cop_box_bin: dict[int, object] = {}
    # nominal_power_hp (validated > 0 above) is the real configured heat pump
    # rating - a 2x margin above it (for defrost/COP-sensitivity transients)
    # is still far tighter than the generic _ELEC_HP_UB_W=20000 for any real
    # residential unit, and min() keeps it at least as safe as before for an
    # unusually large configured plant.
    elec_hp_ub = min(2.0 * nominal_power_hp, _ELEC_HP_UB_W)
    elec_hp = [m.addVar(lb=0.0, ub=elec_hp_ub, name=f"elec_hp_{t}") for t in range(n)]

    # Soft comfort band: how far T_air[t] is allowed to fall short of
    # min_temp_arr[t]/overshoot max_temp_arr[t] when the hard version would be
    # infeasible. t=0 has no slack (T_air[0] is pinned to start_temperature,
    # never constrained against the band at all) - zero-length vars (lb=ub=0)
    # keep sol_val/the objective sum uniform over range(n) without a branch.
    comfort_slack_min = [m.addVar(lb=0.0, ub=0.0, name="comfort_slack_min_0")] + [
        m.addVar(lb=0.0, ub=_MAX_COMFORT_SLACK_DEGREES, name=f"comfort_slack_min_{t}") for t in range(1, n)
    ]
    comfort_slack_max = [m.addVar(lb=0.0, ub=0.0, name="comfort_slack_max_0")] + [
        m.addVar(lb=0.0, ub=_MAX_COMFORT_SLACK_DEGREES, name=f"comfort_slack_max_{t}") for t in range(1, n)
    ]

    # Optional minimum on/off time for heat_on itself - real heat pump
    # anti-short-cycle protection (the same concept the real MILP already
    # applies to deferrable loads via def_minimum_on_time/off_time, just
    # never to its own heat_on binary). Confirmed via a real 3-day run that
    # without this, heat_on toggles almost every step (elec_hp swinging
    # ~0-540W step to step) - Q_emit's own EMA barely damps that, since
    # tau_emit_h is itself only slightly longer than a typical
    # optimization_time_step. In min(dt_h) units since a real few-minute
    # anti-cycle timer is finer than this module's timestep can resolve anyway.
    min_on_steps = int(round(float(heating_curve.get("min_on_time_h") or 0.0) / dt_h))
    min_off_steps = int(round(float(heating_curve.get("min_off_time_h") or 0.0) / dt_h))
    add_min_on_off_time_constraints(m, heat_on, min_on_steps, min_off_steps)

    m.addCons(T_air[0] == start_temperature)
    m.addCons(T_mass[0] == start_temperature)
    m.addCons(T_wall[0] == start_temperature)
    m.addCons(Q_emit[0] == 0.0)
    m.addCons(elec_hp[0] == 0.0)

    for t in range(1, n):
        out_c = float(outdoor[t])
        out_k, supply_k = out_c + 273.15, supply_actual[t] + 273.15
        if cop_regime_carnot_always[t]:
            # The Carnot floor alone decides it for every supply_k this step
            # could ever pick - a plain equality, no binary needed. (Cost
            # pressure alone would already converge here at the TRUE
            # optimum, since inv_cop only ever costs money - but pinning it
            # directly removes the dependence on the solver actually
            # reaching that optimum, which is what the gap-tolerance finding
            # this fix followed from showed cannot be relied on.)
            m.addCons(inv_cop[t] * (carnot_eff * supply_k) == (supply_k - out_k), name=f"cop_{t}")
        elif cop_regime_box_always[t]:
            # Mirror image: even the best achievable Carnot floor this step
            # cannot beat the COP-8 box floor, so the box floor always
            # binds. Also a plain equality, no binary.
            m.addCons(inv_cop[t] == _MIN_INV_COP, name=f"cop_{t}")
        else:
            # Genuinely ambiguous: which floor binds depends on what
            # supply_k the solver ends up picking this step. Same
            # disjunctive big-M tie as the two cases above collapse to when
            # unambiguous - cop_box_bin[t]=1 selects the box floor, =0
            # selects the Carnot floor, exactly one feasible at any
            # (out_k, supply_k) pair, enforced by the line below interacting
            # with whichever of the two constraints after it is tight.
            m.addCons(inv_cop[t] * (carnot_eff * supply_k) >= (supply_k - out_k), name=f"cop_{t}")
            box_bin = m.addVar(vtype="B", name=f"cop_box_bin_{t}")
            cop_box_bin[t] = box_bin
            cop_big_m = _MAX_INV_COP * carnot_eff * (max_supply + 273.15) + abs(min_supply - out_c)
            m.addCons(
                inv_cop[t] * (carnot_eff * supply_k) <= (supply_k - out_k) + cop_big_m * box_bin,
                name=f"cop_carnot_tie_{t}",
            )
            m.addCons(
                inv_cop[t] <= _MIN_INV_COP + (_MAX_INV_COP - _MIN_INV_COP) * (1 - box_bin),
                name=f"cop_box_tie_{t}",
            )

        delta_supply = supply_actual[t] - T_air[t - 1]
        h = m.addVar(lb=0.0, ub=big_m_delta_supply, name=f"h_{t}")
        # h == max(0, delta_supply) exactly, via a binary marking the sign of
        # delta_supply - NOT just h >= delta_supply (that lower bound alone lets
        # h float arbitrarily above the true available delta-T whenever that is
        # cheaper than raising supply_temp, since inv_cop's Carnot floor below
        # only depends on supply_temp/outdoor, not on how much heat h actually
        # claims to deliver - confirmed as a real exploit by replaying the exact
        # recursion against a solved instance: reported h was ~4x the true
        # supply_temp-T_air delta at several steps, with supply_temp pinned at
        # its floor the whole horizon while T_air still visibly rose).
        relu_bin = m.addVar(vtype="B", name=f"relu_{t}")
        m.addCons(h >= delta_supply)
        m.addCons(h <= delta_supply + big_m_delta_supply * (1 - relu_bin))
        m.addCons(h <= big_m_delta_supply * relu_bin)
        # heat_on(binary) * h(continuous): exact MILP linearization (big-M), no
        # approximation needed regardless of solver.
        emit_raw = m.addVar(lb=0.0, ub=big_m_delta_supply, name=f"emit_raw_{t}")
        m.addCons(emit_raw <= big_m_delta_supply * heat_on[t])
        m.addCons(emit_raw <= h)
        m.addCons(emit_raw >= h - big_m_delta_supply * (1 - heat_on[t]))

        m.addCons(Q_emit[t] == Q_emit[t - 1] + emit_alpha * (emit_raw - Q_emit[t - 1]))
        m.addCons(T_wall[t] == T_wall[t - 1] + wall_alpha * (float(wall_target[t]) - T_wall[t - 1]))
        mass_target = T_air[t - 1] + wall_to_mass_weight * (T_wall[t] - T_air[t - 1])
        m.addCons(
            T_mass[t]
            == T_mass[t - 1]
            + mass_alpha * (mass_target - T_mass[t - 1])
            + dt_h * float(window_solar_radiative[t])
        )
        d_air_dt = (
            emit_gain * Q_emit[t]
            + float(window_solar_convective[t])
            - direction_loss[t] * (T_air[t - 1] - out_c)
            + mass_gain * (T_mass[t] - T_air[t - 1])
            + bias
        )
        m.addCons(T_air[t] == T_air[t - 1] + dt_h * d_air_dt)
        m.addCons(T_air[t] >= min_temp_arr[t] - comfort_slack_min[t])
        m.addCons(T_air[t] <= max_temp_arr[t] + comfort_slack_max[t])

        qemit_scaled = m.addVar(lb=0.0, ub=q_emit_ub * emitter_power_scale_w, name=f"qscaled_{t}")
        m.addCons(qemit_scaled == Q_emit[t] * emitter_power_scale_w)

        # Optional extra heat (hence extra electricity, through the SAME COP)
        # needed to raise the water/refrigerant loop's own temperature -
        # raising supply_actual isn't free just because it is slow
        # (supply_tau_h only makes it realistically slow, not realistically
        # costly - this closes that gap). Deliberately NOT an extra COP
        # penalty for ramping itself (a real, separate effect - compressor
        # efficiency curves and condenser approach-temperature during
        # transients - but with no fitted data to calibrate it; stacking an
        # unfitted guess on an unfitted guess was judged not worth it, see
        # memory/project_emhass_nuc_oom_milp_minlp.md).
        water_loop_wh_per_c = heating_curve.get("water_loop_wh_per_c")
        # Bounds delta_supply_actual (change in supply_actual between two
        # consecutive steps), a different quantity from big_m_delta_supply
        # above (room-to-supply, not supply-to-supply) - its own tight,
        # always-valid ceiling is supply_actual's full configured range.
        big_m_supply_range = min(max_supply - min_supply, _BIG_M_DELTA_SUPPLY)
        big_m_charge = big_m_supply_range * float(water_loop_wh_per_c or 0.0) / dt_h
        if water_loop_wh_per_c is not None:
            charge_rate = m.addVar(lb=0.0, ub=big_m_charge, name=f"charge_{t}")
            delta_supply_actual = supply_actual[t] - supply_actual[t - 1]
            rate_if_rising = float(water_loop_wh_per_c) / dt_h * delta_supply_actual
            # charge_rate == max(0, rate_if_rising) via a plain lower bound,
            # NOT the exact-ReLU tie (extra binary) used for h above: unlike
            # h (where inv_cop/Carnot is decoupled from Q_emit, a real
            # exploit - see the h comment), charge_rate only ever ADDS cost
            # here (into elec_hp, never into T_air/Q_emit/comfort) - there is
            # no decoupled benefit anywhere to exploit by inflating it, so
            # plain cost pressure alone already pins it to this minimum at
            # the optimum. Confirmed worth doing: with the tie, a real 3-day
            # run (battery+PV+2 profile loads+min_on_time, all together)
            # timed out finding zero feasible solutions in 120s; the ReLU
            # tie's extra per-step binary was one needless contributor to
            # that - this is simpler AND removes 1 binary/step for free.
            m.addCons(charge_rate >= rate_if_rising)
        else:
            charge_rate = 0.0
        heat_rate_total = m.addVar(
            lb=0.0, ub=q_emit_ub * emitter_power_scale_w + big_m_charge, name=f"heatrate_{t}"
        )
        m.addCons(heat_rate_total == qemit_scaled + charge_rate)
        m.addCons(elec_hp[t] == heat_rate_total * inv_cop[t], name=f"elec_{t}")

    # Deferrable loads: matches the real MILP's own semantics exactly - a
    # plain total-energy requirement (optimization.py's param_target_energy),
    # which by itself allows the required hours to land anywhere in the
    # window, split across any number of separate on-periods (confirmed by
    # reading that constraint: it has no sequencing term at all). Real
    # contiguity there is opt-in per load via def_minimum_on_time - 0 (the
    # default) means freely splittable, >= the required steps means a single
    # block. A value strictly between the two is a genuine minimum-up-time
    # constraint (can split into multiple blocks, each >= that length) - a
    # heavier unit-commitment formulation this module doesn't implement
    # (no real load needs it yet); it raises rather than silently ignoring
    # the setting.
    #
    # One deliberate narrowing beyond that parity, specific to this module:
    # load_type == "program_based" always forces a single contiguous block
    # regardless of def_minimum_on_time, because a real appliance program
    # (unlike a generic "run N hours somewhere" load) cannot physically be
    # paused and resumed - the main MILP path does not special-case this
    # (it falls through to the same generic energy-only constraint when
    # load_programs is empty, see utils.py's "falling back to
    # nominal_power_of_deferrable_loads" branch), so this module is
    # intentionally more conservative than the MILP default here, not just
    # matching it.
    num_loads = int(optim_conf.get("number_of_deferrable_loads", 0) or 0)
    nominal_powers = optim_conf.get("nominal_power_of_deferrable_loads") or [0.0] * num_loads
    operating_hours = optim_conf.get("operating_hours_of_each_deferrable_load") or [0.0] * num_loads
    min_powers = optim_conf.get("minimum_power_of_deferrable_loads") or [0.0] * num_loads
    start_steps = optim_conf.get("start_timesteps_of_each_deferrable_load") or [0] * num_loads
    end_steps = optim_conf.get("end_timesteps_of_each_deferrable_load") or [0] * num_loads
    min_on_times = optim_conf.get("def_minimum_on_time") or [0] * num_loads
    load_types = optim_conf.get("load_type") or [""] * num_loads
    # Explicit Variables (not raw Exprs) for every load's per-step power, tied
    # down by an equality constraint - keeps extraction via m.getSolVal
    # uniform with the rest of this module (Vars only), not dependent on
    # whichever Expr types getSolVal happens to accept.
    p_def_var: dict[int, list] = {}
    for j in range(num_loads):
        if j == k_room:
            continue
        if k_ev is not None and j == k_ev:
            # Scheduled-discharge virtual battery (see utils._append_ev_deferrable_loads's
            # "ev_battery" block): replaces the generic window/target-energy
            # branch below entirely for this load - operating_hours/start_steps/
            # end_steps are not read here, the SOC bounds plus known future
            # discharge (each trip) are what drives charging, letting the
            # solver pick genuinely the cheapest reachable slot(s) across the
            # whole horizon instead of a single per-cycle deadline.
            # capacity/min_soc/max_soc are static, build-time config (nested
            # under def_load_config, mirroring thermal_battery's convention).
            # soc_init/scheduled_discharge_*/unavailable_windows are runtime
            # overrides the MPC push script fills in every cycle - read FLAT
            # from optim_conf (per-charger lists, index 0: exactly one EV
            # charger is enforced by _check_ev_eligibility), the same
            # mechanism operating_hours_of_each_deferrable_load already uses,
            # since _append_ev_deferrable_loads builds the nested dict once
            # at config-build time, before any per-request override exists.
            ev_cfg = optim_conf["def_load_config"][j]["ev_battery"]
            # Binary-at-ceiling only (see the module docstring): a real EVSE's
            # only deliberate, price-driven grid-charge mode ("Fast") runs at
            # a fixed near-ceiling rate, not a continuously commandable
            # wattage - minimum_power_of_deferrable_loads is not read here.
            power_ub = float(nominal_powers[j] or 0.0)
            capacity_wh = float(ev_cfg.get("capacity_kwh", 0.0) or 0.0) * 1000.0
            soc_min = float(ev_cfg.get("min_soc", 0.0) or 0.0)
            soc_max = float(ev_cfg.get("max_soc", 1.0) or 1.0)
            soc_init_cfg = optim_conf.get("ev_battery_soc_init") or []
            soc_init_ev = float(soc_init_cfg[0]) if soc_init_cfg and soc_init_cfg[0] is not None else soc_min
            discharge_steps_cfg = optim_conf.get("ev_battery_scheduled_discharge_steps") or []
            discharge_kwh_cfg = optim_conf.get("ev_battery_scheduled_discharge_kwh") or []
            discharge_steps = [int(s) for s in (discharge_steps_cfg[0] if discharge_steps_cfg else [])]
            discharge_kwh = [float(v) for v in (discharge_kwh_cfg[0] if discharge_kwh_cfg else [])]
            discharge_at = {
                s: discharge_kwh[i] * 1000.0
                for i, s in enumerate(discharge_steps)
                if i < len(discharge_kwh)
            }
            unavailable_windows_cfg = optim_conf.get("ev_battery_unavailable_windows") or []
            unavailable_windows = [
                (int(w[0]), int(w[1]))
                for w in (unavailable_windows_cfg[0] if unavailable_windows_cfg else [])
                if len(w) == 2
            ]
            # One-sided SOC floor by a given step (charging-modes "weekly
            # schedule" / "single charge": reach P% by departure time T, with
            # no known trip duration or return time - so neither a discharge
            # event nor an unavailable window applies, only a lower bound at
            # that one step). Independent of, and combinable with, the
            # discharge/unavailable mechanism above.
            floor_steps_cfg = optim_conf.get("ev_battery_soc_floor_steps") or []
            floor_fractions_cfg = optim_conf.get("ev_battery_soc_floor_fractions") or []
            floor_steps = [int(s) for s in (floor_steps_cfg[0] if floor_steps_cfg else [])]
            floor_fractions = [float(v) for v in (floor_fractions_cfg[0] if floor_fractions_cfg else [])]
            floor_at = {
                s: floor_fractions[i] * capacity_wh
                for i, s in enumerate(floor_steps)
                if i < len(floor_fractions)
            }
            min_energy_ev = soc_min * capacity_wh
            max_energy_ev = soc_max * capacity_wh
            p_def_var[j] = [m.addVar(lb=0.0, ub=power_ub, name=f"p_def_{j}_{t}") for t in range(n)]
            on_bin = [m.addVar(vtype="B", name=f"defon_{j}_{t}") for t in range(n)]
            soc_prev_ev = soc_init_ev * capacity_wh
            for t in range(n):
                unavailable = any(lo <= t < hi for lo, hi in unavailable_windows)
                if unavailable:
                    m.addCons(p_def_var[j][t] == 0.0)
                else:
                    # "Fast" on, at its fixed ceiling rate, or off (the
                    # background default - Eco/Eco+ self-consuming PV, 0 W
                    # from the grid's perspective and outside this model's
                    # control). No continuous range in between - see the
                    # module docstring.
                    m.addCons(p_def_var[j][t] == power_ub * on_bin[t])
                step_lb = max(min_energy_ev, floor_at[t]) if t in floor_at else min_energy_ev
                soc_t = m.addVar(lb=step_lb, ub=max_energy_ev, name=f"ev_soc_{j}_{t}")
                m.addCons(soc_t == soc_prev_ev + p_def_var[j][t] * dt_h - discharge_at.get(t, 0.0))
                soc_prev_ev = soc_t
            continue
        power_raw = nominal_powers[j]
        # A list nominal_power_of_deferrable_loads[j] is the real MILP's own
        # "sequence load" representation (utils.py's _parse_program_power_sequence,
        # set from load_programs) - a real recorded power-over-time profile,
        # not a flat block. Mirrors optimization.py's own
        # `isinstance(..., list)` -> is_sequence_load check and its sequence_length.
        if isinstance(power_raw, list):
            profile = [float(v) for v in power_raw]
            req_steps = len(profile)
            power_ub = max(profile) if profile else 0.0
        else:
            profile = None
            hours = float(operating_hours[j] or 0.0)
            power_ub = float(power_raw or 0.0)
            req_steps = max(1, round(hours / dt_h)) if hours > 0 else 0
        if req_steps <= 0:
            p_def_var[j] = [m.addVar(lb=0.0, ub=0.0, name=f"p_def_{j}_{t}") for t in range(n)]
            continue
        lo = int(start_steps[j] or 0)
        hi = int(end_steps[j] or 0) or n
        hi = min(hi, n)
        min_on_steps = int(min_on_times[j] or 0) if j < len(min_on_times) else 0
        # A profile load is always a single contiguous placement (like the
        # real MILP's own y_seq mechanism - there is no "split a recorded
        # power-over-time curve across separate periods" concept).
        force_contiguous = profile is not None or load_types[j] == "program_based" or min_on_steps >= req_steps
        if not force_contiguous and min_on_steps > 0:
            raise ValueError(
                f"Load {j}: def_minimum_on_time={min_on_steps} between 0 and its "
                f"required {req_steps} steps needs a minimum-up-time (possibly "
                "multiple blocks) formulation this module does not implement."
            )
        p_def_var[j] = [m.addVar(lb=0.0, ub=power_ub, name=f"p_def_{j}_{t}") for t in range(n)]
        if not force_contiguous:
            # Freely splittable: an independent on/off binary per step, no
            # sequencing - matches the real MILP's own param_target_energy
            # constraint for this case.
            on_bin = [m.addVar(vtype="B", name=f"defon_{j}_{t}") for t in range(n)]
            min_power = float(min_powers[j] or 0.0) if j < len(min_powers) else 0.0
            if min_power > 0.0:
                # Continuously-variable power while on (e.g. an EV charger
                # between its real min and max rate), mirroring the real
                # MILP's own min_power_of_deferrable_loads bound
                # (optimization.py: p_deferrable[k] >= min_power * bin,
                # <= M * bin) instead of pinning every on-step to power_ub.
                # Power now varies, so step count alone no longer determines
                # kWh delivered - the energy target has to be a genuine
                # energy equality over the window, using the same
                # target_energy formula the real MILP uses (nominal_power *
                # operating_hours), not the req_steps-based count below.
                target_energy = power_ub * float(operating_hours[j] or 0.0)
                for t in range(n):
                    if lo <= t < hi:
                        m.addCons(p_def_var[j][t] >= min_power * on_bin[t])
                        m.addCons(p_def_var[j][t] <= power_ub * on_bin[t])
                    else:
                        m.addCons(p_def_var[j][t] == 0.0)
                m.addCons(quicksum(p_def_var[j][t] for t in range(lo, hi)) * dt_h == target_energy)
            else:
                # Total energy fixed via a step count at the nominal ceiling.
                m.addCons(quicksum(on_bin[t] for t in range(lo, hi)) == req_steps)
                for t in range(n):
                    if lo <= t < hi:
                        m.addCons(p_def_var[j][t] == power_ub * on_bin[t])
                    else:
                        m.addCons(p_def_var[j][t] == 0.0)
            continue
        num_starts = hi - lo - req_steps + 1
        if num_starts < 1:
            raise ValueError(f"Load {j}: {req_steps} required steps do not fit in its allowed window.")
        start_bin = [m.addVar(vtype="B", name=f"defstart_{j}_{s}") for s in range(num_starts)]
        m.addCons(quicksum(start_bin) == 1)
        for t in range(n):
            active_starts = [s for s in range(num_starts) if lo + s <= t < lo + s + req_steps]
            if not active_starts:
                m.addCons(p_def_var[j][t] == 0.0)
            elif profile is not None:
                m.addCons(
                    p_def_var[j][t] == quicksum(profile[t - (lo + s)] * start_bin[s] for s in active_starts)
                )
            else:
                m.addCons(p_def_var[j][t] == power_ub * quicksum(start_bin[s] for s in active_starts))

    # Battery (scoped: exactly one, non-hybrid single inverter - see
    # _check_battery_eligibility). Mirrors _add_battery_constraints' core
    # physics (discharge/charge mutual exclusivity via a binary, SOC as
    # cumulative Wh, set_nodischarge_to_grid's export cap) - not its optional
    # extras (ramp rate, self-discharge, SOC-dependent derating, availability
    # windows), which check_eligibility already refuses.
    p_sto_pos = p_sto_neg = None
    if optim_conf.get("set_use_battery"):
        cap = float(plant_conf.get("battery_nominal_energy_capacity", 0.0) or 0.0)
        max_dis = float(plant_conf.get("battery_discharge_power_max", 0.0) or 0.0)
        max_chg = float(plant_conf.get("battery_charge_power_max", 0.0) or 0.0)
        eff_dis = float(plant_conf.get("battery_discharge_efficiency", 1.0) or 1.0)
        eff_chg = float(plant_conf.get("battery_charge_efficiency", 1.0) or 1.0)
        # Optional power-dependent correction on top of the flat eff_dis/eff_chg
        # above: a fixed internal (battery-side) overhead, in Watts, incurred
        # whenever this timestep is in that direction's mode (gated by the
        # batt_dis_bin below, which already exists for charge/discharge
        # mutual exclusivity - no new binary needed). With this at its 0.0
        # default, battery_discharge_efficiency/battery_charge_efficiency keep
        # meaning today's flat ratio and every existing config is unaffected.
        # Set to a nonzero value, eff_dis/eff_chg instead become the
        # *marginal* (asymptotic, high-power) one-way efficiency, and the
        # realised efficiency at power P works out to
        # P / (P / eff_dis + loss_dis_w) - lower at low power, approaching
        # eff_dis as P grows (matches a real inverter/BMS curve: a roughly
        # constant overhead cost dominates at low power, so losses there are
        # relatively bigger, same shape a multi-point PWL curve would give,
        # without that mechanism's extra per-breakpoint binaries - see
        # inverter_power_curve_dc_ac/_ac_dc in optimization.py for that
        # richer but binary-heavy alternative, not used here on purpose).
        # Known, accepted approximation: on a fully idle step (both
        # p_sto_pos and p_sto_neg solve to exactly 0) batt_dis_bin can still
        # land on either side, so one of the two fixed-loss terms below is
        # technically "active" even though no power actually moved; the
        # solver has no incentive to prefer the costlier side, so the
        # phantom loss is at most min(loss_dis_w, loss_chg_w) * dt_h per
        # idle step - negligible next to real battery capacities and not
        # worth a second binary to remove.
        loss_dis_w = float(plant_conf.get("battery_discharge_fixed_loss_w", 0.0) or 0.0)
        loss_chg_w = float(plant_conf.get("battery_charge_fixed_loss_w", 0.0) or 0.0)
        soc_min = float(plant_conf.get("battery_minimum_state_of_charge", 0.0) or 0.0)
        soc_max = float(plant_conf.get("battery_maximum_state_of_charge", 1.0) or 1.0)
        # soc_init is the live-SOC passthrough from the real MILP path's own
        # soc_init parameter (see command_line._resolve_live_soc_init); fall
        # back to the configured target SOC only when no live reading reached
        # this call (e.g. the caller never resolved one).
        soc_init_value = (
            float(soc_init) if soc_init is not None else float(plant_conf.get("battery_target_state_of_charge", soc_min) or soc_min)
        )
        min_energy, max_energy = soc_min * cap, soc_max * cap

        p_sto_pos = [m.addVar(lb=0.0, ub=eff_dis * max_dis, name=f"batt_dis_{t}") for t in range(n)]
        p_sto_neg = [m.addVar(lb=-(1.0 / eff_chg) * max_chg, ub=0.0, name=f"batt_chg_{t}") for t in range(n)]
        batt_dis_bin = [m.addVar(vtype="B", name=f"batt_E_{t}") for t in range(n)]
        soc_prev = soc_init_value * cap
        for t in range(n):
            m.addCons(p_sto_pos[t] <= eff_dis * max_dis * batt_dis_bin[t])
            m.addCons(p_sto_neg[t] >= -(1.0 / eff_chg) * max_chg * (1 - batt_dis_bin[t]))
            power_flow = (
                p_sto_pos[t] * (1.0 / eff_dis) + p_sto_neg[t] * eff_chg
                + loss_dis_w * batt_dis_bin[t] + loss_chg_w * (1 - batt_dis_bin[t])
            )
            soc_t = m.addVar(lb=min_energy, ub=max_energy, name=f"soc_{t}")
            m.addCons(soc_t == soc_prev - power_flow * dt_h)
            soc_prev = soc_t
        if optim_conf.get("set_nocharge_from_grid"):
            for t in range(n):
                m.addCons(p_sto_neg[t] + float(p_pv[t]) >= 0)

    p_grid_pos = [m.addVar(lb=0.0, name=f"p_grid_pos_{t}") for t in range(n)]
    # pyscipopt's addVar defaults lb to 0.0, not -infinity - without this
    # explicit lb, p_grid_neg (export, meant to range over every negative
    # number up to -max_to_grid below) was pinned to exactly 0 by that
    # default, silently forbidding the model from ever exporting to the
    # grid at all. The real cap is the big-M constraint right below
    # (-p_grid_neg[t] <= max_to_grid * (1 - grid_dir[t])); this lb only
    # needs to stop cutting off every negative value before that.
    p_grid_neg = [m.addVar(lb=-float("inf"), ub=0.0, name=f"p_grid_neg_{t}") for t in range(n)]
    grid_dir = [m.addVar(vtype="B", name=f"grid_dir_{t}") for t in range(n)]
    max_from_grid = float(plant_conf.get("maximum_power_from_grid", 9000) or 9000)
    max_to_grid = float(plant_conf.get("maximum_power_to_grid", 9000) or 9000)
    for t in range(n):
        m.addCons(p_grid_pos[t] <= max_from_grid * grid_dir[t])
        m.addCons(-p_grid_neg[t] <= max_to_grid * (1 - grid_dir[t]))
        if optim_conf.get("set_use_battery") and optim_conf.get("set_nodischarge_to_grid"):
            export_ceiling = max(0.0, float(p_pv[t]) - float(p_load[t]))
            m.addCons(-p_grid_neg[t] <= export_ceiling)
        def_sum_t = quicksum(p_def_var[j][t] for j in range(num_loads) if j != k_room)
        batt_t = (p_sto_pos[t] + p_sto_neg[t]) if p_sto_pos is not None else 0.0
        m.addCons(
            float(p_pv[t]) - float(p_load[t]) - def_sum_t - elec_hp[t] + batt_t + p_grid_neg[t] + p_grid_pos[t] == 0,
            name=f"balance_{t}",
        )

    _add_phase_balance_constraints(
        m, optim_conf, plant_conf, data_opt, p_def_var, elec_hp, k_room, p_sto_pos, p_sto_neg, n, logger
    )

    true_cost = quicksum(
        (float(unit_load_cost[t]) * p_grid_pos[t] + float(unit_prod_price[t]) * p_grid_neg[t])
        for t in range(n)
    ) * (dt_h / 1000.0)
    comfort_shortfall_cost = quicksum(
        (comfort_slack_min[t] + comfort_slack_max[t]) for t in range(n)
    ) * _COMFORT_SHORTFALL_PENALTY_PER_DEGREE
    m.setObjective(true_cost + comfort_shortfall_cost, "minimize")

    warm_start_key = (n, round(dt_h * 60), k_room, k_ev, num_loads, bool(optim_conf.get("set_use_battery")))
    first_step = data_opt.index[0]
    _apply_minlp_warm_start(m, warm_start_key, first_step, dt_h, logger)

    m.optimize()
    status_raw = m.getStatus()
    has_sol = m.getNSols() > 0
    _save_minlp_warm_start(m, warm_start_key, first_step, dt_h, has_sol, logger)
    # Mirror the real MILP path's own status convention exactly (see
    # optimization.py's own "Optimal (Incumbent)" / last_run.OK_OPTIM_STATUSES):
    # SCIP's "gaplimit" is the same situation as HiGHS silently reporting
    # "optimal" after stopping within lp_solver_mip_rel_gap - HiGHS has no
    # separate status for that. A feasible incumbent found for any other
    # reason (time/memory/node limit) is published the same way the MILP path
    # publishes a time-limited incumbent. Without this mapping, last_run's and
    # plan_store's gates - both keyed on that exact MILP vocabulary - never
    # recognise a feasible SCIP timelimit/gaplimit result as a healthy run:
    # /api/v1/last-run reports "error" and /api/v1/plan is never updated, even
    # though a plan was computed and published to HA sensors (confirmed live:
    # a Woonkamer dayahead-optim hit "timelimit" with a feasible incumbent,
    # published fine to HA, but /api/v1/plan kept serving an hours-old
    # naive-mpc-optim snapshot purely because of this gap).
    if status_raw in ("optimal", "gaplimit"):
        status = "Optimal"
    elif has_sol:
        status = "Optimal (Incumbent)"
    else:
        status = (status_raw or "failure").title()
    try:
        gap_str = f"{m.getGap():.4f}" if has_sol else "n/a"
        dual_str = f"{m.getDualbound():.4g}"
    except Exception:  # pragma: no cover - diagnostics only, never fatal
        gap_str = dual_str = "n/a"
    logger.info(
        "minlp_scip: status=%s (reported as %s), solved in %.2fs (presolve %.2fs), "
        "gap=%s, dual_bound=%s, nodes=%d",
        status_raw,
        status,
        m.getSolvingTime(),
        m.getPresolvingTime(),
        gap_str,
        dual_str,
        m.getNTotalNodes(),
    )
    _log_scip_time_breakdown(m, logger)

    idx = data_opt.index
    opt_tp = pd.DataFrame(index=idx)
    opt_tp["P_PV"] = p_pv
    opt_tp["P_Load"] = p_load

    def sol_val(var_list):
        if not has_sol:
            return np.zeros(n)
        best = m.getBestSol()
        return np.array([m.getSolVal(best, v) for v in var_list], dtype=float)

    grid_pos_val = sol_val(p_grid_pos)
    grid_neg_val = sol_val(p_grid_neg)
    opt_tp["P_grid_pos"] = grid_pos_val
    opt_tp["P_grid_neg"] = grid_neg_val
    opt_tp["P_grid"] = grid_pos_val + grid_neg_val

    for j in range(num_loads):
        if j == k_room:
            opt_tp[f"P_deferrable{j}"] = sol_val(elec_hp)
        else:
            opt_tp[f"P_deferrable{j}"] = sol_val(p_def_var[j])

    if p_sto_pos is not None:
        p_batt_val = sol_val(p_sto_pos) + sol_val(p_sto_neg)
        opt_tp["P_batt"] = p_batt_val
        cap = float(plant_conf.get("battery_nominal_energy_capacity", 0.0) or 0.0)
        eff_dis = float(plant_conf.get("battery_discharge_efficiency", 1.0) or 1.0)
        eff_chg = float(plant_conf.get("battery_charge_efficiency", 1.0) or 1.0)
        loss_dis_w = float(plant_conf.get("battery_discharge_fixed_loss_w", 0.0) or 0.0)
        loss_chg_w = float(plant_conf.get("battery_charge_fixed_loss_w", 0.0) or 0.0)
        soc_min = float(plant_conf.get("battery_minimum_state_of_charge", 0.0) or 0.0)
        soc_init_value = (
            float(soc_init) if soc_init is not None else float(plant_conf.get("battery_target_state_of_charge", soc_min) or soc_min)
        )
        batt_dis_bin_val = sol_val(batt_dis_bin)
        power_flow_val = (
            sol_val(p_sto_pos) * (1.0 / eff_dis) + sol_val(p_sto_neg) * eff_chg
            + loss_dis_w * batt_dis_bin_val + loss_chg_w * (1 - batt_dis_bin_val)
        )
        energy_change_val = power_flow_val * dt_h
        opt_tp["SOC_opt"] = (
            soc_init_value - (np.cumsum(energy_change_val) / cap) if cap > 0 else soc_init_value
        )

    opt_tp["unit_load_cost"] = unit_load_cost
    opt_tp["unit_prod_price"] = unit_prod_price
    scale = -0.001 * dt_h
    cost_profit = scale * (opt_tp["P_grid_pos"] * unit_load_cost + opt_tp["P_grid_neg"] * unit_prod_price)
    opt_tp["cost_profit"] = cost_profit
    opt_tp["cost_fun_profit"] = cost_profit
    opt_tp["optim_status"] = status if has_sol else "Infeasible"
    opt_tp[f"predicted_temp_heater{k_room}"] = np.round(sol_val(T_air), 2)
    opt_tp[f"supply_temp_target_heater{k_room}"] = np.round(sol_val(supply_temp), 2)
    # min_temp_heater{k}/max_temp_heater{k} were enforced above (min_temp_arr/
    # max_temp_arr) but never published - the real MILP path's own
    # _build_results_dataframe does publish them (see optimization.py's
    # "Store Explicit Min/Max Constraints" block), and the add-on's "Thermal
    # loads temperature schedule" chart (utils.get_injection_dict_from_valid_results)
    # keys its comfort-band lines on exactly these two column names, so
    # without them a minlp_scip run's own chart had no band to show at all -
    # confirmed missing live on the NUC. outdoor_temp_heater{k} is additive-only
    # (AGENTS.md Section 3 rule 5), mirroring the same new column on the MILP path.
    opt_tp[f"min_temp_heater{k_room}"] = np.round(min_temp_arr[:n], 2)
    opt_tp[f"max_temp_heater{k_room}"] = np.round(max_temp_arr[:n], 2)
    opt_tp[f"outdoor_temp_heater{k_room}"] = np.round(np.asarray(outdoor[:n], dtype=float), 2)
    # Additive-only: how far T_air was actually allowed to miss the comfort
    # band (see _MAX_COMFORT_SLACK_DEGREES above) - solves to 0 whenever the
    # hard band was reachable, so any nonzero value here is a real, visible
    # comfort shortfall rather than one silently absorbed by the solver.
    opt_tp[f"comfort_shortfall_heater{k_room}"] = np.round(
        sol_val(comfort_slack_min) + sol_val(comfort_slack_max), 2
    )
    if supply_tau_h is not None:
        # Additive-only (AGENTS.md Section 3 rule 5): the real water/refrigerant
        # temperature actually driving the physics, lagging the setpoint above.
        opt_tp[f"supply_temp_actual_heater{k_room}"] = np.round(sol_val(supply_actual), 2)
    # Additive-only diagnostic columns: Q_emit/inv_cop/heat_on are otherwise
    # only reachable by tracing the solver internals (sys.settrace on a live
    # Model, as this module's own development notes did repeatedly - see
    # memory/project_emhass_nuc_oom_milp_minlp.md) - genuinely useful for
    # understanding/debugging a dispatch, not just for testing.
    opt_tp[f"q_emit_heater{k_room}"] = np.round(sol_val(Q_emit), 4)
    opt_tp[f"inv_cop_heater{k_room}"] = np.round(sol_val(inv_cop), 4)
    opt_tp[f"heat_on_heater{k_room}"] = np.round(sol_val(heat_on)).astype(int)

    opt.optim_status = opt_tp["optim_status"].iloc[0]
    m.freeProb()
    return opt_tp
