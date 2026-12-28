"""Protect reuse of the final proved EV incumbent at the start of financial search."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from time import perf_counter

import highspy
import pytest

from open_energy_planner.appliances.ev.model import EVWork, refine
from open_energy_planner.installation.monthly_peak import (
    PEAK_TOLERANCE_KW,
    MonthlyPeak,
    peak_summary,
)
from open_energy_planner.installation.validation import validate
from open_energy_planner.optimization.adapters.highs import HighsSolver
from open_energy_planner.optimization.adapters.highs import ev as ev_adapter
from open_energy_planner.optimization.adapters.highs import monthly_peak as peak_module
from open_energy_planner.optimization.adapters.highs import solver as solver_module
from open_energy_planner.optimization.adapters.highs.calibration_witness import (
    satisfies_current_model,
)
from open_energy_planner.optimization.adapters.highs.installation import InstallationModelFactory
from open_energy_planner.optimization.domain import (
    FinancialTolerance,
    SolveOptions,
    SolvePhase,
    Status,
    Strategy,
)
from open_energy_planner.runtime.diagnostics.solver_replay import ReplayInput, replay
from open_energy_planner.solar.calculation.model import InverterStage
from tests.app.solver_regression.cases import CORE, START, installation, intervals
from tests.app.solver_regression.synthetic import synthetic_supervisor_problem

PERFORMANCE_BUDGET_SECONDS = 25.0
FIRST_CANDIDATE_LIMIT_SECONDS = 20.0
OBJECTIVE_CEILING = 5.0
WORKER_SOLVER_BUDGET_SECONDS = 45.0
WORKER_WATCHDOG_SECONDS = 15.0


def _ev_work(**changes):
    """Request 0.6 usable kWh through the fixed synthetic 11 kW charger."""
    return replace(
        EVWork(
            "session-a",
            "point-a",
            "car-a",
            START,
            START + timedelta(hours=2),
            60,
            50,
            51,
            1400,
            11000,
            "on_off",
        ),
        **changes,
    )


def _mixed_install():
    """Return the synthetic mixed single-phase and three-phase installation."""
    original = synthetic_supervisor_problem(False)
    first, other = original.inverters
    (unit,) = original.batteries
    (valuation,) = original.terminal_valuations
    extended = replace(
        original,
        inverters=(first, replace(other, hybrid=True)),
        batteries=(
            unit,
            replace(
                unit,
                device_id="second",
                inverter_id=other.inverter_id,
                battery=replace(
                    unit.battery,
                    capacity_kwh=4,
                    initial_kwh=2,
                    charge_limit_w=1500,
                    discharge_limit_w=1500,
                ),
            ),
        ),
        terminal_valuations=(valuation, replace(valuation, device_id="second", usable_kwh=3)),
    )
    first, second = extended.inverters
    return replace(
        extended,
        inverters=(replace(first, ac_limit_w=6000), replace(second, ac_limit_w=5000)),
    )


def _assign_phases(problem, assignments, connection, import_limit):
    """Assign inverter and EV phases while retaining the synthetic device limits."""
    return replace(
        problem,
        connection_phases=connection,
        grid_import_limit_w=import_limit,
        inverters=tuple(
            replace(inverter, phase=phase)
            for inverter, phase in zip(problem.inverters, assignments, strict=True)
        ),
    )


def _add_ev(problem, phase):
    """Add one five-hour synthetic EV request on the selected phase."""
    start = problem.intervals[0].start
    return refine(
        problem,
        (
            _ev_work(
                ready_at=start,
                deadline=start + timedelta(hours=5),
                phase=phase,
                maximum_w=3680 if phase == "L1" else 6900,
                target_soc=55,
                control="variable",
            ),
        ),
    )


def _conversion_curve_problem():
    """Build a mixed installation whose charging inverter uses a two-stage conversion curve."""
    mixed = _mixed_install()
    first, second = mixed.inverters
    stages = (InverterStage(2000, 0.82), InverterStage(6000, 0.95))
    curved = replace(
        mixed,
        inverters=(replace(first, charge_stages=stages, discharge_stages=stages), second),
    )
    return _add_ev(_assign_phases(curved, ("L1", "3"), 3, 13800), "L1")


def _two_departure_problem():
    """Add two synthetic EVs with separate deadlines and distinct phases."""
    mixed = _assign_phases(_mixed_install(), ("L1", "3"), 3, 13800)
    start = mixed.intervals[0].start
    first = _ev_work(
        ready_at=start,
        deadline=start + timedelta(hours=3),
        phase="L1",
        maximum_w=3680,
        target_soc=55,
        control="variable",
    )
    second = _ev_work(
        session_id="session-b",
        point_id="point-b",
        vehicle_id="car-b",
        ready_at=start,
        deadline=start + timedelta(hours=6),
        phase="L2",
        maximum_w=3680,
        target_soc=53,
        control="variable",
    )
    return refine(mixed, (first, second))


def _balanced_ev_problem():
    """Build a balanced three-phase synthetic installation with one EV request."""
    mixed = _mixed_install()
    first, second = mixed.inverters
    balanced = replace(mixed, inverters=(replace(first, ac_limit_w=10000), second))
    return _add_ev(_assign_phases(balanced, ("3", "3"), 3, 9200), "L1")


def _tight_ev_problem():
    """Return the mixed installation whose financial search needs the proved EV incumbent."""
    return _add_ev(_assign_phases(_mixed_install(), ("L1", "3"), 3, 13800), "L1")


def _with_monthly_peak(problem, target_kw=4.0):
    """Enable a synthetic monthly-peak objective on the existing interval horizon."""
    start = problem.intervals[0].start
    return replace(
        problem,
        monthly_peak=MonthlyPeak(target_kw, "Europe/Brussels", start, None),
    )


def _ev_peak_without_curve():
    """Combine the tight mixed EV case with a 4 kW synthetic monthly-peak target."""
    return _with_monthly_peak(_tight_ev_problem())


def _ev_peak_with_curve():
    """Combine the curved mixed EV case with a 4 kW synthetic monthly-peak target."""
    return _with_monthly_peak(_conversion_curve_problem())


def _simple_ev_peak_problem():
    """Build one quarter with EV work and a 4 kW synthetic peak target."""
    inputs = refine(
        installation(intervals((0.2,), (0,)), import_limit=11000, export_limit=11000),
        (_ev_work(deadline=START + timedelta(minutes=15)),),
    )
    return _with_monthly_peak(inputs)


def _model_with_proved_ev_lock():
    """Build one real EV model, prove its target and retain the final locked vector."""
    inputs = refine(
        installation(intervals((0.2,), (0,)), import_limit=11000, export_limit=11000),
        (_ev_work(deadline=START + timedelta(minutes=15)),),
    )
    model = InstallationModelFactory().build(inputs)
    context, native = model.context, model.context.native
    assert native.setOptionValue("threads", 1) == highspy.HighsStatus.kOk
    assert native.setOptionValue("output_flag", False) == highspy.HighsStatus.kOk
    expression = sum(context.binding("ev:session-a").ports["stored"])
    retained = []
    assert (
        ev_adapter._lock_ev_priority(
            native, expression, 0.6, perf_counter() + 10, retain=retained.append
        )
        is None
    )
    return model, expression, retained[-1]


def _delivered_ev(plan, problem):
    """Measure useful delivered EV energy per requested session."""
    return {
        work.session_id: sum(
            row.stored_kwh
            for flow in plan.flows
            for row in flow.ev
            if row.session_id == work.session_id
        )
        for work in problem.ev_work
    }


def test_valid_financial_seed_restores_solution_after_ev_lock():
    """A complete vector that satisfies every final native row is accepted as a start."""
    model, _expression, columns = _model_with_proved_ev_lock()
    native = model.context.native
    assert satisfies_current_model(native, columns)
    native.clearSolver()
    assert not native.getSolution().value_valid

    solver_module._offer_financial_ev_seed(native, columns)

    solution = native.getSolution()
    assert solution.value_valid
    assert list(solution.col_value) == pytest.approx(columns)


@pytest.mark.parametrize("damage", ["shape", "nonfinite", "bounds", "ev_lock"])
def test_invalid_financial_seed_is_not_offered(damage):
    """Reject truncated, nonfinite, out-of-bounds or stale-lock vectors without seeding."""
    model, expression, columns = _model_with_proved_ev_lock()
    native = model.context.native
    values = list(columns)
    if damage == "shape":
        values.pop()
    elif damage == "nonfinite":
        values[0] = float("nan")
    elif damage == "bounds":
        values[0] = 2.0
    else:
        native.addConstr(expression <= -0.1)

    assert not satisfies_current_model(native, values)
    native.clearSolver()
    solver_module._offer_financial_ev_seed(native, values)

    assert not native.getSolution().value_valid


def test_witness_rejects_fractional_integer_column():
    """An otherwise in-bounds vector cannot pass when an integer column is fractional."""
    native = highspy.Highs()
    assert native.setOptionValue("output_flag", False) == highspy.HighsStatus.kOk
    native.addBinary()

    assert satisfies_current_model(native, [1.0])
    assert not satisfies_current_model(native, [0.5])


def test_rejected_native_seed_clears_solver_for_ordinary_search(monkeypatch):
    """A native seed rejection clears the solver instead of failing the financial stage."""
    model, _expression, columns = _model_with_proved_ev_lock()
    native = model.context.native
    native.clearSolver()
    attempts, cleared = [], []

    def reject(_solution):
        attempts.append(True)
        return highspy.HighsStatus.kError

    def clear():
        cleared.append(True)
        return highspy.HighsStatus.kOk

    monkeypatch.setattr(native, "setSolution", reject)
    monkeypatch.setattr(native, "clearSolver", clear)
    solver_module._offer_financial_ev_seed(native, columns)

    assert attempts == [True]
    assert cleared == [True]


@pytest.mark.parametrize(
    ("seed_delay", "expected_budgets", "expected_runs"),
    [(4.0, [10.0, 6.0], 1), (11.0, [10.0], 0)],
)
def test_financial_seed_check_recomputes_remaining_shared_deadline(
    monkeypatch, seed_delay, expected_budgets, expected_runs
):
    """Seed verification consumes the shared deadline, so native search gets only the remainder."""
    model, _expression, columns = _model_with_proved_ev_lock()
    native = model.context.native
    clock = [0.0]
    budgets, runs = [], []
    original_budget = solver_module.set_time_budget
    original_offer = solver_module._offer_financial_ev_seed
    original_run = native.run

    def record_budget(native_model, seconds):
        budgets.append(seconds)
        return original_budget(native_model, seconds)

    def delayed_offer(native_model, incumbent):
        clock[0] = seed_delay
        return original_offer(native_model, incumbent)

    def record_run():
        runs.append(True)
        return original_run()

    monkeypatch.setattr(solver_module, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(solver_module, "set_time_budget", record_budget)
    monkeypatch.setattr(solver_module, "_offer_financial_ev_seed", delayed_offer)
    monkeypatch.setattr(native, "run", record_run)
    options = SolveOptions(time_limit_s=10, financial_tolerance=FinancialTolerance(0.25, 0.5))
    priority = solver_module._PriorityRequest(model, model.problem, options, 10.0, None)
    run = solver_module._FinancialRun(
        priority, 0.0, datetime(2026, 1, 1, tzinfo=UTC), 0.0, None, columns
    )

    result = HighsSolver()._run_financial(run)

    assert budgets == pytest.approx(expected_budgets)
    assert len(runs) == expected_runs
    if expected_runs:
        assert result.plan is not None
    else:
        assert result.stop_reason == "time_limit"
        assert result.plan is not None
        validate(model.problem, result.plan)


def test_rejected_vector_keeps_the_ordinary_financial_search_route(monkeypatch):
    """An invalid vector is ignored. Charging 2/3 kWh at 0.1 still costs 0.06666 through the cold solve."""
    original = solver_module._offer_financial_ev_seed
    offered = []

    def damage(native, incumbent):
        offered.append(len(incumbent))
        original(native, incumbent[:-1])

    monkeypatch.setattr(solver_module, "_offer_financial_ev_seed", damage)
    inputs = refine(
        installation(intervals((0.5, 0.1), (0, 0)), import_limit=11000, export_limit=11000),
        (_ev_work(),),
    )
    result = HighsSolver().solve(inputs, SolveOptions(time_limit_s=10))

    assert result.status == Status.OPTIMAL, result.stop_reason
    assert result.plan is not None
    costs = validate(inputs, result.plan)
    assert costs.objective == pytest.approx(0.1 * 2 / 3, abs=1e-6)
    assert offered


def test_financial_seed_uses_the_last_of_multiple_ev_departure_locks(monkeypatch):
    """Reoffer the final EV incumbent only after both departure locks are present."""
    original_lock = ev_adapter._lock_proved_ev_priority
    original_offer = solver_module._offer_financial_ev_seed
    locks, offers = [], []

    def track_lock(native, expression, solution, retain):
        locks.append(True)
        return original_lock(native, expression, solution, retain)

    def track_offer(native, incumbent):
        offers.append((len(locks), satisfies_current_model(native, incumbent)))
        return original_offer(native, incumbent)

    monkeypatch.setattr(ev_adapter, "_lock_proved_ev_priority", track_lock)
    monkeypatch.setattr(solver_module, "_offer_financial_ev_seed", track_offer)
    first = EVWork(
        "session-a",
        "point-a",
        "car-a",
        START,
        START + timedelta(minutes=15),
        10,
        0,
        4.6,
        1400,
        2300,
        "on_off",
    )
    second = replace(
        first,
        session_id="session-b",
        point_id="point-b",
        vehicle_id="car-b",
        deadline=START + timedelta(minutes=30),
    )
    inputs = refine(
        installation(intervals((0.5, 0.1), (0, 0)), import_limit=2300, export_limit=2300),
        (first, second),
    )

    result = HighsSolver().solve(inputs, SolveOptions(time_limit_s=10))

    assert result.status == Status.OPTIMAL, result.stop_reason
    validate(inputs, result.plan)
    assert offers == [(2, True)]


def test_no_ev_cost_search_does_not_offer_a_financial_seed(monkeypatch):
    """Keep a proven non-EV cost solve on the unchanged ordinary route."""
    offered = []
    monkeypatch.setattr(
        solver_module,
        "_offer_financial_ev_seed",
        lambda native, incumbent: offered.append(incumbent),
    )

    result = HighsSolver().solve(CORE[0].problem)

    assert result.status == Status.OPTIMAL, result.stop_reason
    assert validate(CORE[0].problem, result.plan).objective == pytest.approx(-0.28)
    assert offered == []


@pytest.mark.parametrize("case", ["consumption", "monthly-peak"])
def test_changed_strategy_or_later_lock_does_not_offer_a_financial_seed(monkeypatch, case):
    """Keep consumption and the later monthly-peak lock outside the EV seed shortcut."""
    offered = []
    monkeypatch.setattr(
        solver_module,
        "_offer_financial_ev_seed",
        lambda native, incumbent: offered.append(incumbent),
    )
    inputs = refine(
        installation(intervals((0.2,), (0,)), import_limit=11000, export_limit=11000),
        (_ev_work(deadline=START + timedelta(minutes=15)),),
    )
    if case == "consumption":
        options = SolveOptions(strategy=Strategy.CONSUMPTION, time_limit_s=10)
    else:
        inputs = replace(
            inputs,
            monthly_peak=MonthlyPeak(5, "Europe/Brussels", START, 4),
        )
        options = SolveOptions(time_limit_s=10)

    result = HighsSolver().solve(inputs, options)

    assert result.status == Status.OPTIMAL, result.stop_reason
    assert result.plan is not None
    validate(inputs, result.plan)
    delivered = sum(row.stored_kwh for flow in result.plan.flows for row in flow.ev)
    assert delivered == pytest.approx(0.6, abs=1e-6)
    assert offered == []


def test_unusable_prior_seed_leaves_monthly_peak_on_ordinary_search(monkeypatch):
    """An invalid inherited vector is rejected before peak variables and ordinary search succeeds."""
    inputs = _simple_ev_peak_problem()
    invalid = [float("nan")]
    observed = []
    original_reuse = peak_module.reuse_start_columns
    original_priority_service = solver_module._prioritize_service

    def track_reuse(native, candidate):
        columns = original_reuse(native, candidate)
        observed.append((candidate, columns))
        return columns

    def corrupt_proved_seed(model, *args, **kwargs):
        stopped, incumbent = original_priority_service(model, *args, **kwargs)
        assert stopped is None
        assert incumbent is not None
        model.context.native.clearSolver()
        return stopped, invalid

    monkeypatch.setattr(solver_module, "_prioritize_service", corrupt_proved_seed)
    monkeypatch.setattr(peak_module, "reuse_start_columns", track_reuse)

    result = HighsSolver().solve(inputs, SolveOptions(time_limit_s=10))

    assert observed == [(invalid, None)]
    assert result.status == Status.OPTIMAL, result.stop_reason
    assert result.plan is not None
    costs = validate(inputs, result.plan)
    assert _delivered_ev(result.plan, inputs) == pytest.approx({"session-a": 0.6}, abs=1e-6)
    (summary,) = peak_summary(inputs.monthly_peak, inputs.intervals, result.plan.flows)
    assert summary["planned_kw"] <= inputs.monthly_peak.target_kw + PEAK_TOLERANCE_KW + 1e-6
    assert costs.objective == pytest.approx(0.2 * 2 / 3, abs=1e-5)


def test_consumption_strategy_keeps_ev_monthly_peak_route(monkeypatch):
    """Consumption planning keeps its existing EV and monthly-peak stages without a financial EV seed."""
    inputs = _simple_ev_peak_problem()
    offered = []
    monkeypatch.setattr(
        solver_module,
        "_offer_financial_ev_seed",
        lambda native, incumbent: offered.append(incumbent),
    )

    result = HighsSolver().solve(
        inputs, SolveOptions(strategy=Strategy.CONSUMPTION, time_limit_s=10)
    )

    assert result.status == Status.OPTIMAL, result.stop_reason
    assert result.plan is not None
    assert result.consumption_optimum_kwh is not None
    validate(inputs, result.plan)
    assert _delivered_ev(result.plan, inputs) == pytest.approx({"session-a": 0.6}, abs=1e-6)
    assert offered == []


def test_monthly_peak_seed_validation_recomputes_shared_deadline(monkeypatch):
    """Peak seed validation consumes the shared deadline, so no stale native run starts."""
    inputs = _simple_ev_peak_problem()
    model = InstallationModelFactory().build(inputs)
    stopped, incumbent = solver_module._prioritize_service(
        model, inputs, perf_counter() + 10, None, retain_ev_incumbent=True
    )
    assert stopped is None
    assert incumbent is not None
    native = model.context.native
    assert satisfies_current_model(native, incumbent)

    clock = [90.0]
    deadline = 100.0
    budgets, offers, runs = [], [], []
    original_budget = peak_module.set_time_budget
    original_offer = peak_module.offer_start_columns
    original_run = native.run

    def track_budget(native_model, seconds):
        budgets.append(seconds)
        return original_budget(native_model, seconds)

    def offer_with_validation_delay(native_model, columns):
        installed = original_offer(native_model, columns)
        offers.append(installed)
        if len(offers) == 1:
            clock[0] = deadline + 1.0
        return installed

    def track_run():
        runs.append(True)
        return original_run()

    monkeypatch.setattr(peak_module, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(peak_module, "set_time_budget", track_budget)
    monkeypatch.setattr(peak_module, "offer_start_columns", offer_with_validation_delay)
    monkeypatch.setattr(native, "run", track_run)

    peak_module.prioritize_monthly_peak(model, inputs.monthly_peak, deadline, incumbent=incumbent)

    assert runs == []
    assert budgets == []
    assert len(offers) == 2
    assert all(columns is not None for columns in offers)
    assert [len(columns) for columns in offers] == [native.getNumCol(), native.getNumCol()]


@pytest.mark.planner_scenario
@pytest.mark.parametrize(
    ("builder", "expected_delivery"),
    [
        pytest.param(_conversion_curve_problem, {"session-a": 3.0}, id="conversion-curve"),
        pytest.param(
            _two_departure_problem,
            {"session-a": 3.0, "session-b": 1.8},
            id="two-departures",
        ),
        pytest.param(_balanced_ev_problem, {"session-a": 3.0}, id="balanced-ev"),
    ],
)
def test_financial_ev_seed_measures_plan_quality_and_search_time(builder, expected_delivery):
    """A validated plan appears within 25 s with each fixture's required EV delivery and bound.

    The 60 kWh EV starts at 50% state of charge. Reaching the 55% target requires
    3.0 kWh, and the second vehicle at 53% requires another 1.8 kWh. The 5.0
    objective ceiling is a loose regression bound above the known feasible cost
    for these fixtures, including the curved conversion case, so it catches a
    gross financial search regression without asserting one exact optimum.
    """
    inputs = builder()
    options = SolveOptions(
        time_limit_s=PERFORMANCE_BUDGET_SECONDS,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )
    result = HighsSolver().solve(inputs, options)
    elapsed = result.build_seconds + result.solve_seconds
    print(
        f"case={builder.__name__} first_candidate_seconds="
        f"{result.first_candidate_seconds} total_seconds={elapsed:.3f} "
        f"stop_reason={result.stop_reason}"
    )

    assert result.plan is not None, result.stop_reason
    assert result.status in (Status.FEASIBLE, Status.OPTIMAL)
    assert result.first_candidate_seconds is not None
    assert result.first_candidate_seconds <= FIRST_CANDIDATE_LIMIT_SECONDS
    assert elapsed <= PERFORMANCE_BUDGET_SECONDS + 1.0
    costs = validate(inputs, result.plan)
    delivered = _delivered_ev(result.plan, inputs)
    print(
        f"objective={costs.objective:.6f} ev_kwh="
        + ",".join(f"{identity}:{energy:.3f}" for identity, energy in delivered.items())
    )
    assert delivered == pytest.approx(expected_delivery, abs=1e-5)
    assert costs.objective <= OBJECTIVE_CEILING
    assert result.progress[-1].objective == pytest.approx(costs.objective, abs=1e-6)
    assert result.progress[-1].elapsed_seconds > result.first_candidate_seconds


@pytest.mark.planner_scenario
@pytest.mark.parametrize(
    ("builder", "expected_delivery"),
    [
        pytest.param(
            _ev_peak_without_curve,
            {"session-a": 3.0},
            id="ev-monthly-peak",
        ),
        pytest.param(
            _ev_peak_with_curve,
            {"session-a": 3.0},
            id="ev-monthly-peak-curve",
        ),
    ],
)
def test_ev_candidate_seeds_monthly_peak_before_financial_search(
    builder, expected_delivery, monkeypatch
):
    """Monthly peak runs before finance and retains the seeded EV delivery and peak target.

    Both fixtures request 3.0 kWh from a 60 kWh EV moving from 50% to 55%.
    The 4.0 kW monthly-peak target is feasible with that service delivery, and
    the 5.0 objective ceiling is the same loose financial regression bound as
    in the EV-only cases.
    """
    inputs = builder()
    events = []
    reused, offered = [], []
    original_peak = peak_module.prioritize_monthly_peak
    original_finance = HighsSolver._run_financial
    original_reuse = peak_module.reuse_start_columns
    original_offer = peak_module.offer_start_columns

    def track_peak(*args, **kwargs):
        events.append("peak")
        return original_peak(*args, **kwargs)

    def track_finance(solver, run):
        events.append("finance")
        return original_finance(solver, run)

    def track_reuse(native, incumbent):
        columns = original_reuse(native, incumbent)
        reused.append(
            (
                isinstance(columns, list),
                len(columns) if columns is not None else None,
                native.getNumCol(),
            )
        )
        return columns

    def track_offer(native, columns):
        installed = original_offer(native, columns)
        offered.append(
            (
                isinstance(installed, list),
                len(installed) if installed is not None else None,
                native.getNumCol(),
            )
        )
        return installed

    monkeypatch.setattr(peak_module, "prioritize_monthly_peak", track_peak)
    monkeypatch.setattr(HighsSolver, "_run_financial", track_finance)
    monkeypatch.setattr(peak_module, "reuse_start_columns", track_reuse)
    monkeypatch.setattr(peak_module, "offer_start_columns", track_offer)
    options = SolveOptions(
        time_limit_s=PERFORMANCE_BUDGET_SECONDS,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )

    result = HighsSolver().solve(inputs, options)
    elapsed = result.build_seconds + result.solve_seconds

    assert events == ["peak", "finance"]
    assert len(reused) == 1
    assert reused[0][0] is True
    assert len(offered) == 2
    assert all(is_list and length == column_count for is_list, length, column_count in offered)
    assert offered[0][2] == reused[0][2] + 1
    assert result.plan is not None, result.stop_reason
    assert result.status in (Status.FEASIBLE, Status.OPTIMAL)
    assert result.first_candidate_seconds is not None
    assert result.first_candidate_seconds <= FIRST_CANDIDATE_LIMIT_SECONDS
    assert result.financial_started_seconds is not None
    assert result.first_candidate_seconds >= result.financial_started_seconds
    assert elapsed <= PERFORMANCE_BUDGET_SECONDS + 1.0
    costs = validate(inputs, result.plan)
    delivered = _delivered_ev(result.plan, inputs)
    (summary,) = peak_summary(inputs.monthly_peak, inputs.intervals, result.plan.flows)
    print(
        f"case={builder.__name__} first_candidate_seconds={result.first_candidate_seconds} "
        f"total_seconds={elapsed:.3f} objective={costs.objective:.6f} "
        f"ev_kwh={delivered} peak_kw={summary['planned_kw']:.6f}"
    )
    assert delivered == pytest.approx(expected_delivery, abs=1e-5)
    assert summary["planned_kw"] <= (
        inputs.monthly_peak.effective_target(summary["month"]) + PEAK_TOLERANCE_KW + 1e-6
    )
    assert costs.objective <= OBJECTIVE_CEILING
    assert result.progress[-1].objective == pytest.approx(costs.objective, abs=1e-6)
    assert result.progress[-1].elapsed_seconds > result.first_candidate_seconds


def test_normal_worker_uses_valid_peak_candidate_for_financial_search():
    """A real worker returns an independently validated EV and monthly-peak plan.

    A 60 kWh EV moving from 50% to 55% requires 3.0 kWh. Its 4.0 kW monthly-peak
    target is feasible with that delivery, so the returned plan must respect the
    declared peak tolerance and the same loose 5.0 financial regression bound.
    """
    inputs = _ev_peak_without_curve()
    options = SolveOptions(
        time_limit_s=25,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )

    result = asyncio.run(replay(ReplayInput(inputs, options, 60)))

    assert result.plan is not None
    assert result.status in (Status.FEASIBLE, Status.OPTIMAL)
    assert result.timeout_progress is None
    assert result.financial_started_seconds is not None
    assert result.first_candidate_seconds >= result.financial_started_seconds
    costs = validate(inputs, result.plan)
    assert _delivered_ev(result.plan, inputs) == pytest.approx({"session-a": 3.0}, abs=1e-5)
    (summary,) = peak_summary(inputs.monthly_peak, inputs.intervals, result.plan.flows)
    assert summary["planned_kw"] <= (
        inputs.monthly_peak.effective_target(summary["month"]) + PEAK_TOLERANCE_KW + 1e-6
    )
    assert costs.objective <= OBJECTIVE_CEILING


def test_hard_worker_watchdog_retains_validated_ev_financial_checkpoint():
    """Stop a real child at the watchdog and keep only the independently checked financial plan.

    The 60 kWh EV moving from 50% to 55% requires 3.0 kWh. The 5.0 objective
    ceiling is the same loose financial bound used by the other EV planner
    scenarios.
    """
    inputs = _tight_ev_problem()
    options = SolveOptions(
        time_limit_s=WORKER_SOLVER_BUDGET_SECONDS,
        financial_tolerance=FinancialTolerance(absolute=0.25, relative_percent=0.5),
    )

    result = asyncio.run(replay(ReplayInput(inputs, options, WORKER_WATCHDOG_SECONDS)))

    assert result.status == Status.FEASIBLE
    assert result.stop_reason == "time_limit"
    assert result.plan is not None
    assert result.timeout_progress is not None
    assert result.timeout_progress.phase == SolvePhase.FINANCIAL
    assert result.first_candidate_seconds is not None
    assert result.first_candidate_seconds < WORKER_WATCHDOG_SECONDS
    costs = validate(inputs, result.plan)
    assert _delivered_ev(result.plan, inputs) == pytest.approx({"session-a": 3.0}, abs=1e-5)
    assert costs.objective <= OBJECTIVE_CEILING
