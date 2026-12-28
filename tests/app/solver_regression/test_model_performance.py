"""Protect first-solution and financial search time on fixed synthetic models."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from open_energy_planner.installation.validation import validate
from open_energy_planner.optimization.adapters.highs.solver import HighsSolver
from open_energy_planner.optimization.domain import FinancialTolerance, SolveOptions, Status
from open_energy_planner.runtime.diagnostics.solver_replay import restore_problem

FIXTURE_DIRECTORY = Path(__file__).with_name("data")
FIRST_CANDIDATE_BUDGET_S = 20
SOLVER_BUDGET_S = 30


def synthetic_supervisor_problem(thermal):
    """Restore independently captured synthetic cold-start or post-update inputs."""
    suffix = "" if thermal else "_without_thermal"
    path = FIXTURE_DIRECTORY / f"synthetic_supervisor_48h{suffix}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    intervals = [dict(zip(data["interval_fields"], row, strict=True)) for row in data["intervals"]]
    return restore_problem({**data["model"], "intervals": intervals})


@pytest.mark.parametrize(
    ("thermal", "balanced_phase", "second_battery", "cost_ceiling"),
    [
        pytest.param(False, False, False, -7.93, id="ordinary"),
        pytest.param(False, True, False, -7.93, id="balanced-three-phase"),
        pytest.param(False, True, True, -7.93, id="balanced-three-phase-two-batteries"),
        pytest.param(True, False, False, -8.80, id="thermal"),
        pytest.param(True, True, False, -8.80, id="thermal-balanced-three-phase"),
    ],
)
def test_synthetic_supervisor_model_performance(
    thermal, balanced_phase, second_battery, cost_ceiling
):
    """Find a candidate promptly and retain the documented reference economics within tolerance.

    See the cost ceilings in docs/development/INSTALLATION-PLANNING.md.
    """
    problem = synthetic_supervisor_problem(thermal)
    assert bool(problem.thermal_work) is thermal
    first, last = problem.intervals[0], problem.intervals[-1]
    quarter_start = first.start.replace(
        minute=first.start.minute // 15 * 15, second=0, microsecond=0
    )
    assert last.start + timedelta(hours=last.duration_h) == quarter_start + timedelta(hours=48)
    if balanced_phase:
        problem = replace(
            problem,
            connection_phases=3,
            inverters=tuple(replace(inverter, phase="3") for inverter in problem.inverters),
        )
    if second_battery:
        primary, secondary = problem.inverters
        battery = problem.batteries[0]
        valuation = problem.terminal_valuations[0]
        problem = replace(
            problem,
            inverters=(primary, replace(secondary, hybrid=True)),
            batteries=(
                battery,
                replace(
                    battery,
                    device_id="synthetic-second-battery",
                    inverter_id=secondary.inverter_id,
                    battery=replace(
                        battery.battery,
                        capacity_kwh=4,
                        initial_kwh=2,
                        charge_limit_w=1500,
                        discharge_limit_w=1500,
                    ),
                ),
            ),
            terminal_valuations=(
                valuation,
                replace(valuation, device_id="synthetic-second-battery", usable_kwh=3),
            ),
        )
    options = SolveOptions(
        time_limit_s=SOLVER_BUDGET_S,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )
    result = HighsSolver().solve(problem, options)
    elapsed = result.build_seconds + result.solve_seconds
    print(
        f"thermal={thermal} balanced_phase={balanced_phase} second_battery={second_battery} "
        f"first_candidate_seconds={result.first_candidate_seconds} "
        f"total_seconds={elapsed:.3f} stop_reason={result.stop_reason}"
    )
    assert result.first_candidate_seconds is not None, result.stop_reason
    assert result.first_candidate_seconds <= FIRST_CANDIDATE_BUDGET_S
    assert result.status == Status.OPTIMAL, result.stop_reason
    assert result.plan is not None
    assert elapsed <= SOLVER_BUDGET_S
    costs = validate(problem, result.plan)
    assert costs.objective <= cost_ceiling
