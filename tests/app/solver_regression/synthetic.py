"""Restore synthetic supervisor planning fixtures for solver regressions."""

import json
from pathlib import Path

from open_energy_planner.runtime.diagnostics.solver_replay import restore_problem

FIXTURE_DIRECTORY = Path(__file__).with_name("data")


def synthetic_supervisor_problem(thermal):
    """Restore independently captured synthetic cold-start or post-update inputs."""
    suffix = "" if thermal else "_without_thermal"
    path = FIXTURE_DIRECTORY / f"synthetic_supervisor_48h{suffix}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    intervals = [dict(zip(data["interval_fields"], row, strict=True)) for row in data["intervals"]]
    return restore_problem({**data["model"], "intervals": intervals})
