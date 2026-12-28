"""Restore synthetic supervisor planning fixtures for solver regressions."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from open_energy_planner.runtime.diagnostics.solver_replay import restore_problem
from open_energy_planner.solar.calculation.model import InverterStage

FIXTURE_DIRECTORY = Path(__file__).with_name("data")


def synthetic_supervisor_problem(thermal):
    """Restore independently captured synthetic cold-start or post-update inputs."""
    suffix = "" if thermal else "_without_thermal"
    path = FIXTURE_DIRECTORY / f"synthetic_supervisor_48h{suffix}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    intervals = [dict(zip(data["interval_fields"], row, strict=True)) for row in data["intervals"]]
    return restore_problem({**data["model"], "intervals": intervals})


def synthetic_mixed_calibration_problem(hold_count):
    """Use synthetic prices with an L2 converter curve and a three-phase battery inverter."""
    original = synthetic_supervisor_problem(False)
    primary, secondary = original.inverters
    (battery,) = original.batteries
    (valuation,) = original.terminal_valuations
    curve = (InverterStage(2000, 0.82), InverterStage(6000, 0.95))
    inverters = (
        replace(primary, ac_limit_w=6000, phase="L2", charge_stages=curve, discharge_stages=curve),
        replace(secondary, ac_limit_w=5000, phase="3", hybrid=True),
    )
    second_battery = replace(
        battery,
        device_id="second",
        inverter_id=secondary.inverter_id,
        battery=replace(
            battery.battery,
            capacity_kwh=4,
            initial_kwh=2,
            charge_limit_w=1500,
            discharge_limit_w=1500,
        ),
    )
    deadline = original.intervals[0].start + timedelta(hours=24)
    batteries = tuple(
        replace(
            unit,
            calibration_charge=True,
            calibration_hold_hours=0.25,
            calibration_due_at=deadline,
        )
        if index < hold_count
        else unit
        for index, unit in enumerate((battery, second_battery))
    )
    return replace(
        original,
        connection_phases=3,
        grid_import_limit_w=13800,
        inverters=inverters,
        batteries=batteries,
        terminal_valuations=(valuation, replace(valuation, device_id="second", usable_kwh=3)),
    )
