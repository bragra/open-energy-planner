"""Protect first-solution and financial search time on fixed synthetic models."""

import asyncio
from dataclasses import replace
from datetime import timedelta

import pytest

from open_energy_planner.appliances.ev.model import EVWork, refine
from open_energy_planner.installation.validation import validate
from open_energy_planner.optimization.adapters.highs.solver import HighsSolver
from open_energy_planner.optimization.domain import FinancialTolerance, SolveOptions, Status
from open_energy_planner.runtime.diagnostics.solver_replay import ReplayInput, replay
from tests.app.solver_regression.synthetic import (
    synthetic_mixed_calibration_problem,
    synthetic_supervisor_problem,
)

FIRST_CANDIDATE_BUDGET_S = 20
SOLVER_BUDGET_S = 30
MIXED_PHASE_TOTAL_BUDGET_S = 32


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


@pytest.mark.parametrize("hold_count", [0, 1, 2], ids=["ordinary", "one-hold", "two-holds"])
def test_mixed_phase_conversion_curve_returns_a_plan_on_time(hold_count):
    """Find a validated plan promptly with either ordinary dispatch or every feasible hold.

    The synthetic L2 and three-phase converters can both recharge inside the first
    24 hours. See the fixture assumptions in the installation planning guide.
    """
    problem = synthetic_mixed_calibration_problem(hold_count)
    options = SolveOptions(
        time_limit_s=SOLVER_BUDGET_S,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )
    result = HighsSolver().solve(problem, options)
    elapsed = result.build_seconds + result.solve_seconds
    print(
        f"mixed_phase_holds={hold_count} first_candidate_seconds={result.first_candidate_seconds} "
        f"total_seconds={elapsed:.3f} stop_reason={result.stop_reason}"
    )
    assert result.first_candidate_seconds is not None, result.stop_reason
    assert result.first_candidate_seconds <= FIRST_CANDIDATE_BUDGET_S
    assert elapsed <= MIXED_PHASE_TOTAL_BUDGET_S
    assert result.plan is not None
    validate(problem, result.plan)
    assert len(result.plan.calibration_starts or ()) == hold_count


def test_worker_returns_a_calibration_hold_and_full_ev_delivery():
    """Keep the hold and deliver 3 kWh for a 60 kWh EV going from 50% to 55%."""
    problem = synthetic_mixed_calibration_problem(1)
    first = problem.intervals[0].start
    ready = first.replace(minute=first.minute // 15 * 15, second=0, microsecond=0) + timedelta(
        minutes=15
    )
    ev = EVWork(
        "session",
        "point",
        "vehicle",
        ready,
        ready + timedelta(hours=5),
        60,
        50,
        55,
        1400,
        3680,
        "variable",
        phase="L1",
    )
    problem = refine(problem, (ev,))
    options = SolveOptions(
        time_limit_s=SOLVER_BUDGET_S,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )
    result = asyncio.run(replay(ReplayInput(problem, options, 25)))
    assert result.plan is not None, result.stop_reason
    assert result.first_candidate_seconds is not None, result.stop_reason
    assert result.first_candidate_seconds <= FIRST_CANDIDATE_BUDGET_S
    validate(problem, result.plan)
    assert len(result.plan.calibration_starts or ()) == 1
    assert sum(
        entry.stored_kwh for flow in result.plan.flows for entry in flow.ev
    ) == pytest.approx(3.0, abs=1e-5)
