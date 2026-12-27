"""Exercise durable sensor outage acknowledgement and recovery."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from open_energy_planner.app import create_app
from open_energy_planner.notifications.api import NOTIFICATION_HISTORY, register
from open_energy_planner.notifications.collection import NotificationCenter
from open_energy_planner.notifications.model import NoticeText, Notification
from open_energy_planner.runtime.diagnostics import measurement_outages as outage_runtime
from open_energy_planner.runtime.diagnostics.measurement_outages import (
    MeasurementOutages,
    configured_availability_sources,
    measurement_groups,
    register_outages,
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

    async def test_old_clock_cannot_close_a_retained_outage(self):
        """A corrected wall clock can precede the persisted incident after restart."""
        repository = _test_repository()
        outage = MeasurementOutages(repository, AsyncMock())
        await outage.observe({"grid": {GRID: True}}, START)
        await outage.observe({"grid": {GRID: True}}, START + timedelta(minutes=2))
        reopened = MeasurementOutages(repository, AsyncMock())
        await reopened.observe({"grid": {GRID: False}}, START - timedelta(minutes=1))
        assert reopened.notices()[0].state == "active"
        await reopened.observe({"grid": {GRID: False}}, START + timedelta(minutes=3))
        assert reopened.notices()[0].recovered_at == START + timedelta(minutes=3)

    async def test_unseen_recoveries_are_not_ejected_by_acknowledged_history(self):
        """Bound the archive without discarding the user's outstanding acknowledgement."""
        outage = MeasurementOutages(_test_repository(), AsyncMock())
        for index in range(102):
            started = START + timedelta(minutes=index * 4)
            await outage.observe({"grid": {GRID: True}}, started)
            await outage.observe({"grid": {GRID: True}}, started + timedelta(minutes=2))
            await outage.observe({"grid": {GRID: False}}, started + timedelta(minutes=3))
            if index:
                await outage.seen(outage.notices()[-1].key)
        (unseen,) = outage.notices()
        assert unseen.since == START
        assert len(outage.history()) == 100
        await outage.seen(unseen.key)
        assert not outage.notices() and len(outage.history()) == 100

    async def test_new_sensor_needs_its_own_acknowledgement_and_removed_binding_is_pruned(self):
        """Reject a stale Seen request and never record configuration removal as recovery."""
        outage = MeasurementOutages(_test_repository(), AsyncMock())
        await outage.observe({"grid": {GRID: True}}, START)
        await outage.observe({"grid": {GRID: True}}, START + timedelta(minutes=2))
        (previous,) = outage.notices()
        await outage.seen(previous.key)
        await outage.observe({"grid": {GRID: True, IMPORT: True}}, START + timedelta(minutes=3))
        (expanded,) = outage.notices()
        assert not expanded.acknowledged and expanded.key != previous.key
        with self.assertRaises(web.HTTPConflict):
            await outage.seen(previous.key)
        await outage.observe(
            {"grid": {IMPORT: True}}, START + timedelta(minutes=4), configured={"grid": {IMPORT}}
        )
        assert GRID not in outage.notices()[0].text.message
        await outage.observe({}, START + timedelta(minutes=5), configured={})
        assert not outage.notices() and not outage.history()

    async def test_failed_save_retains_recovery_across_a_second_dropout(self):
        """Retry the original timestamp after storage recovers even if the sensor failed again."""
        ledger = _test_repository()
        committed = {}
        ledger.committed_measurement_outages = lambda: committed.get("measurement_outages")
        fail = False

        async def save():
            if fail:
                ledger.state = committed.copy()
                raise OSError("Temporary storage failure")
            committed.update(ledger.state)

        outage = MeasurementOutages(ledger, save)
        await outage.observe({"grid": {GRID: True}}, START)
        await outage.observe({"grid": {GRID: True}}, START + timedelta(minutes=2))
        recovered_at = START + timedelta(minutes=3)
        fail = True
        with self.assertRaises(OSError):
            await outage.observe({"grid": {GRID: False}}, recovered_at)
        assert outage.notices()[0].state == "active"
        fail = False
        await outage.observe({"grid": {GRID: True}}, START + timedelta(minutes=4))
        (recovered,) = outage.notices()
        assert recovered.recovered_at == recovered_at

    async def test_unavailable_catalogue_preserves_confirmed_accounting_outage(self):
        """A missing catalogue after restart is not removal of a selected energy meter."""
        repository = _test_repository()
        outage = MeasurementOutages(repository, AsyncMock())
        options = {"catalogue_sources": {"grid": {IMPORT}}}
        await outage.observe({"grid": {IMPORT: True}}, START, **options)
        await outage.observe({"grid": {IMPORT: True}}, START + timedelta(minutes=2), **options)
        (original,) = outage.notices()
        await outage.seen(original.key)
        reopened = MeasurementOutages(repository, AsyncMock())
        stamp = START + timedelta(minutes=3)
        await reopened.observe({"grid": {GRID: False}}, stamp, configured={"grid": {GRID}})
        (retained,) = reopened.notices()
        assert retained.key == original.key and retained.acknowledged
        await reopened.observe(
            {"grid": {GRID: False}}, stamp, configured={"grid": {GRID}}, catalogue_sources={}
        )
        assert not reopened.notices() and not reopened.history()


def test_receipt_precedes_blocked_outage_save():
    """The observation response completes while the accepted diagnostic transition still waits."""

    async def scenario():
        app = web.Application()
        lock, saving, release = asyncio.Lock(), asyncio.Event(), asyncio.Event()
        repository = _test_repository()
        committed = {}
        repository.committed_measurement_outages = lambda: committed.get("measurement_outages")

        async def save():
            saving.set()
            await release.wait()
            committed.update(repository.state)

        center = NotificationCenter()
        register(app, center)
        submit = register_outages(app, center, repository, lock, save, reports_current=lambda: True)
        stamp = [START]

        async def observation(_request):
            async with lock:
                submit({"grid": {GRID: True}}, stamp[0])
            return web.json_response({"accepted": True})

        app.router.add_post("/observation-receipt", observation)
        async with TestClient(TestServer(app)) as client:
            try:
                assert (await client.post("/observation-receipt")).ok
                stamp[0] += timedelta(minutes=2)
                async with asyncio.timeout(2):
                    response = await client.post("/observation-receipt")
                    assert await response.json() == {"accepted": True}
                    await saving.wait()
                    assert not committed
                    assert (await (await client.get("/v1/notifications")).json())[
                        "notifications"
                    ] == []
            finally:
                release.set()
        assert committed["measurement_outages"]["active"]["grid"]["entities"] == [GRID]

    asyncio.run(scenario())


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

    async def wait_for_outage(client):
        async with asyncio.timeout(5):
            while True:
                result = await notices(client)
                if result[0]:
                    return result
                await asyncio.sleep(0.01)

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
            current, history = await wait_for_outage(client)
            assert len(current) == 1 and history == []
            key = current[0]["key"]
            assert current[0]["blocks"] == ["planning"]

        async with TestClient(TestServer(new_app()), headers=headers) as client:
            current, _ = await notices(client)
            assert current == []
            await capture(client, revision, datetime.now(UTC), healthy=True)
            current, history = await wait_for_outage(client)
            assert current[0]["state"] == "active" and current[0]["recovered_at"] and history == []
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
    demand = SimpleNamespace(
        consumers=SimpleNamespace(
            selected=(
                {"entity_id": "sensor.washer"},
                {"entity_id": "sensor.ev"},
                {"entity_id": "sensor.boiler_energy"},
            )
        )
    )
    catalogue = {
        "suggestions": {
            "settlement": {"imports": [IMPORT], "exports": ["sensor.export"]},
            "consumers": [
                {"entity_id": "sensor.washer", "power_entity": "sensor.washer_power"},
                {"entity_id": "sensor.ignored", "power_entity": "sensor.ignored_power"},
                {"entity_id": "sensor.ev", "power_entity": "sensor.ev_alternate_power"},
            ],
        }
    }
    ev = {
        "points": [{"energy_entity": "sensor.ev", "power_entity": "sensor.ev_power"}],
        "vehicles": [{"soc_entity": "sensor.car_soc"}],
    }
    thermal = {
        "stores": [
            {"enabled": False, "energy_entity": "sensor.disabled"},
            {"energy_entity": "sensor.boiler_energy", "temperature_entity": "water_heater.boiler"},
        ],
        "applications": [
            {
                "buffer": {
                    "temperature_entity": "sensor.buffer_temperature",
                    "direct_cop_entity": "sensor.buffer_cop",
                }
            }
        ],
    }
    assert configured_availability_sources(installation, solar, demand, catalogue, ev, thermal) == {
        "grid": ["sensor.export", IMPORT],
        "battery.one": ["sensor.charge", "sensor.discharge"],
        "solar.roof": ["sensor.roof"],
        "device.sensor.washer": ["sensor.washer", "sensor.washer_power"],
        "device.charger.sensor.ev": ["sensor.ev", "sensor.ev_alternate_power", "sensor.ev_power"],
        "device.thermal.sensor.boiler_energy": ["sensor.boiler_energy", "water_heater.boiler"],
        "device.thermal.sensor.buffer_temperature": [
            "sensor.buffer_cop",
            "sensor.buffer_temperature",
        ],
        "device.vehicle.sensor.car_soc": ["sensor.car_soc"],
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


def test_history_failure_does_not_hide_unrelated_notifications():
    """Keep live warnings readable even if previously saved history is unreadable."""
    app = web.Application()
    center = NotificationCenter()
    center.register(
        "test", lambda: (Notification("test", "example", NoticeText("Current warning", "Visible")),)
    )
    register(app, center)

    def damaged_history():
        raise ValueError("Invalid history record")

    app[NOTIFICATION_HISTORY] = damaged_history

    async def scenario():
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/v1/notifications")
            assert response.ok
            payload = await response.json()
            assert payload["history"] == []
            assert payload["notifications"][0]["title"] == "Current warning"

    asyncio.run(scenario())
