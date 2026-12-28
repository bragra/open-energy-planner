"""Use an explicit demo timezone without inventing a Home Assistant timezone."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from aiohttp.test_utils import TestClient, TestServer

from open_energy_planner.app import create_app
from open_energy_planner.optimization.performance import CalculationHistory
from open_energy_planner.storage.adapters.documents import SqlDocuments
from open_energy_planner.storage.adapters.lifecycle.sqlalchemy import SqlPlanRepository
from open_energy_planner.synthetic import capture


@pytest.mark.parametrize("source", ["synthetic", "home_assistant"])
def test_history_without_discovery_uses_utc_only_for_synthetic_mode(tmp_path, source):
    """A retained demo calculation is readable in UTC, but HA still requires its own timezone."""
    started = datetime.now(UTC) - timedelta(minutes=1)
    selected = started.date().isoformat()
    repository = SqlPlanRepository(tmp_path)
    history = CalculationHistory(SqlDocuments(repository.engine, "planning"))
    history.record(capture(started), None, started, started + timedelta(seconds=2), "rejected")
    repository.close()
    token = "synthetic-timezone-test-token-0123456789"

    async def scenario():
        """Read the real authenticated history route without a discovery catalogue."""
        async with TestClient(TestServer(create_app(tmp_path, token, source=source))) as client:
            response = await client.get(
                "/v1/planning-performance?day=" + selected,
                headers={"Authorization": f"Bearer {token}"},
            )
            if source == "home_assistant":
                assert response.status == 409
                assert await response.text() == "Home Assistant timezone is not available yet"
            else:
                assert response.status == 200
                body = await response.json()
                assert body["timezone"] == "UTC"
                assert body["day"] == selected
                assert len(body["calculations"]) == 1
                assert body["calculations"][0]["started_at"] == started.isoformat()

    asyncio.run(scenario())


def test_chart_day_exposes_a_calculation_crossing_midnight_separately(tmp_path):
    """Keep actual start-day history intact and expose preceding evidence for the chart."""
    day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    started = day - timedelta(seconds=20)
    repository = SqlPlanRepository(tmp_path)
    history = CalculationHistory(SqlDocuments(repository.engine, "planning"))
    history.record(capture(started), None, started, day + timedelta(seconds=5), "rejected")
    previous = history.day(started.date().isoformat(), "UTC")
    assert len(previous) == 1
    assert history.day(day.date().isoformat(), "UTC") == []
    repository.close()
    token = "synthetic-timezone-test-token-0123456789"

    async def scenario():
        """Resolve the same archived calculation through the authenticated details route."""
        async with TestClient(
            TestServer(create_app(tmp_path, token, source="synthetic"))
        ) as client:
            headers = {"Authorization": f"Bearer {token}"}
            async with client.get(
                "/v1/planning-performance?day=" + day.date().isoformat(), headers=headers
            ) as response:
                assert response.status == 200
                evidence = await response.json()
            assert evidence["calculations"] == []
            assert evidence["preceding_calculation"] == previous[0]
            async with client.get(
                "/v1/planning-performance/" + previous[0]["id"], headers=headers
            ) as response:
                assert response.status == 200

    asyncio.run(scenario())
