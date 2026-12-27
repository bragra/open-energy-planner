"""Prove the sensor alert lifecycle survives a real database reopen on every backend."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from open_energy_planner.runtime.diagnostics.measurement_outages import MeasurementOutages
from open_energy_planner.storage.adapters.lifecycle.schema import SCHEMA
from open_energy_planner.storage.adapters.lifecycle.sqlalchemy import (
    SqlPlanRepository,
    archive_engine,
)
from tests.database.support.backends import BACKENDS


@pytest.mark.parametrize("backend", BACKENDS, ids=[name for name, _ in BACKENDS])
def test_sensor_outage_recovery_and_seen_survive_database_restart(tmp_path, backend):
    """Reopen after confirmation and after Seen, using OEP's real runtime-state owner."""
    _, url = backend
    engine = archive_engine(tmp_path, url)
    start = datetime(2026, 8, 1, tzinfo=UTC)
    source = "sensor.test_import"

    async def scenario():
        """Check every persisted transition using freshly opened repository owners."""

        def reopen():
            """Open the outage owner against the same disposable database."""
            repository = SqlPlanRepository(tmp_path, engine=engine)

            async def save():
                """Commit the real runtime state through the existing archive transaction."""
                repository.save()

            return repository, MeasurementOutages(repository, save)

        repository, outage = reopen()
        await outage.observe({"grid": {source: True}}, start)
        await outage.observe({"grid": {source: True}}, start + timedelta(minutes=2))
        (active,) = outage.notices()
        repository.close()

        repository, outage = reopen()
        assert outage.notices()[0].key == active.key
        await outage.observe({"grid": {source: False}}, start + timedelta(days=1))
        (recovered,) = outage.notices()
        assert recovered.key == active.key and recovered.recovered_at == start + timedelta(days=1)
        await outage.seen(recovered.key)
        repository.close()

        repository, outage = reopen()
        assert not outage.notices()
        assert repository.committed_measurement_outages()["recovered"] == []
        repository.close()

    try:
        SCHEMA.drop_all(engine)
        asyncio.run(scenario())
    finally:
        try:
            SCHEMA.drop_all(engine)
        finally:
            engine.dispose()
