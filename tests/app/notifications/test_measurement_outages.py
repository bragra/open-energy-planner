"""Exercise durable sensor outage acknowledgement and recovery."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from aiohttp.test_utils import TestClient, TestServer

from open_energy_planner.app import create_app
from open_energy_planner.runtime.diagnostics import measurement_outages as outage_runtime
from open_energy_planner.runtime.diagnostics.measurement_outages import (
    MeasurementOutages,
    configured_availability_sources,
    measurement_groups,
)

START = datetime(2026, 8, 1, tzinfo=UTC)
GRID = "sensor.test_grid"
IMPORT = "sensor.test_import"


def _test_repository():
    """Model the immediately committed state seam in lifecycle-only tests."""
    ledger = SimpleNamespace(state={})
    ledger.committed_measurement_outages = lambda: ledger.state.get("measurement_outages")
    return ledger


class MeasurementOutagesTest(IsolatedAsyncioTestCase):
    """Exercise outage episodes through asynchronous persistence calls."""

    async def test_unseen_recovery_survives_restart_and_moves_to_history(self):
        """Retain the original unread incident across restart, recovery and acknowledgement."""
        repository = _test_repository()
        save = AsyncMock()
        outage = MeasurementOutages(repository, save)
        await outage.observe({"grid": {GRID: True}}, START)
        await outage.observe({"grid": {GRID: True}}, START + timedelta(seconds=119))
        assert outage.notices() == ()
        save.assert_not_awaited()

        await outage.observe(
            {"grid": {GRID: True}}, START + timedelta(minutes=2), blocking={"grid"}
        )
        (active,) = outage.notices()
        assert active.since == START
        assert active.blocks == ("planning",)
        await outage.observe(
            {"grid": {GRID: True}}, START + timedelta(minutes=3), blocking={"grid"}
        )
        save.assert_awaited_once()

        reopened = MeasurementOutages(repository, save)
        end = START + timedelta(days=2)
        await reopened.observe({"grid": {GRID: False}}, end)
        (recovered,) = reopened.notices()
        assert recovered.key == active.key
        assert recovered.state == "recovered"
        assert recovered.blocks == ()
        assert recovered.recovered_at == end
        await reopened.seen(recovered.key)
        assert reopened.notices() == ()
        assert reopened.history()[0].key == active.key

    async def test_seen_active_warning_remains_until_confirmed_recovery(self):
        """Keep active incidents visible even after they have been seen."""
        outage = MeasurementOutages(_test_repository(), AsyncMock())
        await outage.observe({"grid": {GRID: True}}, START)
        await outage.observe({"grid": {GRID: True}}, START + timedelta(minutes=2))
        (active,) = outage.notices()
        await outage.seen(active.key)
        assert outage.notices()[0].acknowledged
        await outage.observe({}, START + timedelta(minutes=3))
        assert outage.notices()[0].state == "active"
        await outage.observe({"grid": {GRID: False}}, START + timedelta(minutes=4))
        assert outage.notices() == ()
        assert outage.history()[0].recovered_at == START + timedelta(minutes=4)

    async def test_short_outage_and_connection_gap_do_not_confirm_a_new_warning(self):
        """Require recurring sensor evidence rather than elapsed offline time."""
        outage = MeasurementOutages(_test_repository(), AsyncMock())
        await outage.observe({"grid": {GRID: True}}, START)
        await outage.observe({"grid": {GRID: False}}, START + timedelta(minutes=1))
        await outage.observe({"grid": {GRID: True}}, START + timedelta(minutes=2))
        await outage.observe({"grid": {GRID: True}}, START + timedelta(hours=1))
        await outage.observe(
            {"grid": {GRID: True}}, START + timedelta(hours=1, minutes=2), suppress_active=True
        )
        assert outage.notices() == ()


def test_live_outage_and_seen_use_real_routes_and_committed_repository(tmp_path, monkeypatch):
    """Prove capture, recovery and acknowledgement through authenticated HTTP and restart."""
    monkeypatch.setattr(outage_runtime, "OUTAGE_DELAY", timedelta(seconds=2))
    token = "test-sensor-outage-dummy-token"
    headers = {"Authorization": f"Bearer {token}"}

    def new_app():
        """Use one real temporary database and a deterministic unavailable forecast."""
        return create_app(
            tmp_path,
            token,
            source="home_assistant",
            basis_source=SimpleNamespace(current=lambda *args, **kwargs: None),
        )

    async def notices(client):
        """Read the real notification source collections."""
        response = await client.get("/v1/notifications")
        assert response.ok
        result = await response.json()
        current = [row for row in result["notifications"] if row["code"] == "measurement_outage"]
        return current, result["history"]

    async def capture(client, revision, when, *, healthy=False):
        """Post a complete normalized capture for the configured grid meter."""
        stamp = when.isoformat()
        source = {"key": "grid.power", "entity_id": GRID}
        reading = {
            **source,
            "value": 0,
            "unit": "W",
            "observed_at": stamp,
            "reported_at": stamp,
            "timestamp_kind": "ha_report",
        }
        response = await client.post(
            "/v1/observations",
            json={
                "config_revision": revision,
                "captured_at": stamp,
                "readings": [reading] if healthy else [],
                "issues": [] if healthy else [{**source, "reason": "unavailable"}],
            },
        )
        assert response.ok, await response.text()

    async def scenario():
        """Confirm an unseen incident survives restart and stays archived after Seen."""
        now = datetime.now(UTC) - timedelta(seconds=5)
        async with TestClient(TestServer(new_app()), headers=headers) as client:
            response = await client.put(
                "/v1/sources",
                json={"bindings": [{"key": "grid.power", "entity_id": GRID, "quantity": "power"}]},
            )
            assert response.ok
            revision = (await response.json())["measurement_config"]["revision"]
            await capture(client, revision, now)
            assert await notices(client) == ([], [])
            await capture(client, revision, now + timedelta(seconds=2))
            current, history = await notices(client)
            assert len(current) == 1 and history == []
            key = current[0]["key"]
            assert current[0]["blocks"] == ["planning"]

        async with TestClient(TestServer(new_app()), headers=headers) as client:
            current, _ = await notices(client)
            assert current == []
            await capture(client, revision, datetime.now(UTC), healthy=True)
            current, history = await notices(client)
            assert current[0]["state"] == "recovered" and history == []
            assert current[0]["key"] == key
            response = await client.post(
                "/v1/notifications/measurement-outage-seen", params={"key": key}
            )
            assert response.ok
            current, history = await notices(client)
            assert current == [] and history[0]["key"] == key

    asyncio.run(scenario())


def test_health_sources_include_selected_grid_battery_solar_and_device_meters():
    """Only monitored dependencies are offered to Home Assistant."""
    battery = SimpleNamespace(
        device_id="one", energy_entity="sensor.discharge", charge_energy_entity="sensor.charge"
    )
    installation = SimpleNamespace(batteries=(battery,))
    solar = SimpleNamespace(sources=(SimpleNamespace(source_id="roof", entity_id="sensor.roof"),))
    demand = SimpleNamespace(consumers=SimpleNamespace(selected=({"entity_id": "sensor.washer"},)))
    catalogue = {
        "suggestions": {
            "settlement": {"imports": [IMPORT], "exports": ["sensor.export"]},
            "consumers": [
                {"entity_id": "sensor.washer", "power_entity": "sensor.washer_power"},
                {"entity_id": "sensor.ignored", "power_entity": "sensor.ignored_power"},
            ],
        }
    }
    ev = {"points": [{"energy_entity": "sensor.ev", "power_entity": "sensor.ev_power"}]}
    thermal = {"stores": [{"enabled": False, "energy_entity": "sensor.disabled"}]}
    assert configured_availability_sources(installation, solar, demand, catalogue, ev, thermal) == {
        "grid": ["sensor.export", IMPORT],
        "battery.one": ["sensor.charge", "sensor.discharge"],
        "solar.roof": ["sensor.roof"],
        "device.sensor.washer": ["sensor.washer", "sensor.washer_power"],
        "device.charger.sensor.ev": ["sensor.ev", "sensor.ev_power"],
    }


def test_group_current_grid_power_and_energy_without_reading_unconfigured_sources():
    """Group only active meter identities and keep a genuine zero power reading."""
    configuration = SimpleNamespace(bindings=(SimpleNamespace(key="grid.power", entity_id=GRID),))
    report = SimpleNamespace(
        readings=(SimpleNamespace(key="grid.power", value=0),),
        issues=(),
    )
    expected = {"grid": [IMPORT]}
    health = {IMPORT: False, "sensor.other": False}
    assert measurement_groups(configuration, report, expected, health) == {
        "grid": {GRID: False, IMPORT: True},
    }
    assert measurement_groups(configuration, report, expected, health, island_mode=True) == {}
