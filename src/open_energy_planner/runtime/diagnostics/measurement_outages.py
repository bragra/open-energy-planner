"""Track and acknowledge confirmed outages of configured Home Assistant measurements."""

from collections import defaultdict
from datetime import datetime, timedelta

from aiohttp import web

from open_energy_planner.notifications.api import NOTIFICATION_HISTORY
from open_energy_planner.notifications.model import Lifecycle, NoticeText, Notification

OUTAGE_DELAY = timedelta(minutes=2)
MAX_CONFIRMATION_GAP = timedelta(minutes=5)
MAX_RECOVERED_OUTAGES = 100
STATE_KEY = "measurement_outages"
NOTICE_CODE = "measurement_outage"


def configured_availability_sources(installation, solar, demand, catalogue, ev, thermal):
    """Offer only selected statistics and appliance sources for current HA state checks."""
    groups = defaultdict(set)
    if installation is not None:
        grid = (catalogue or {}).get("suggestions", {}).get("settlement", {})
        groups["grid"].update((*grid.get("imports", ()), *grid.get("exports", ())))
        for battery in installation.batteries:
            groups[f"battery.{battery.device_id}"].update(
                (battery.energy_entity, battery.charge_energy_entity)
            )
    if solar is not None:
        for source in solar.sources:
            groups[f"solar.{source.source_id}"].add(source.entity_id)
    power_by_meter = {
        row["entity_id"]: row.get("power_entity")
        for row in (catalogue or {}).get("suggestions", {}).get("consumers", ())
    }
    for consumer in demand.consumers.selected:
        meter = consumer["entity_id"]
        groups[f"device.{meter}"].update((meter, power_by_meter.get(meter)))
    for kind, rows, fields in (
        ("charger", ev.get("points", ()), ("energy_entity", "power_entity")),
        (
            "thermal",
            thermal.get("stores", ()),
            ("energy_entity", "power_entity", "temperature_entity"),
        ),
    ):
        for row in rows:
            if row.get("enabled") is False:
                continue
            entities = tuple(row[field] for field in fields if row.get(field))
            if entities:
                groups[f"device.{kind}.{entities[0]}"].update(entities)
    return {
        group: sorted(entity for entity in entities if entity and entity.startswith("sensor."))
        for group, entities in groups.items()
    }


def measurement_groups(configuration, report, extra_sources, health, *, island_mode=False):
    """Project only configured, explicitly reported measurement states."""
    reported = {reading.key for reading in report.readings}
    failed = {issue.key for issue in report.issues}
    groups = defaultdict(dict)
    present = reported | failed
    for binding in configuration.bindings:
        group = _source_group(binding.key, island_mode)
        if group is not None and binding.key in present:
            groups[group][binding.entity_id] = binding.key in failed or groups[group].get(
                binding.entity_id, False
            )
    if isinstance(health, dict):
        for group, entities in extra_sources.items():
            if island_mode and group == "grid":
                continue
            for entity in entities:
                available = health.get(entity)
                if type(available) is bool:
                    groups[group][entity] = not available or groups[group].get(entity, False)
    return groups


def configured_measurement_groups(configuration, extra_sources):
    """Distinguish a removed binding from a binding absent in this capture."""
    groups = {group: set(entities) for group, entities in extra_sources.items()}
    for binding in configuration.bindings:
        group = _source_group(binding.key, False)
        if group is not None:
            groups.setdefault(group, set()).add(binding.entity_id)
    return groups


def blocking_groups(configuration, report, island_mode):
    """Identify active required readings independently of the notification debounce."""
    failed = {issue.key for issue in report.issues}
    return {
        _source_group(binding.key, island_mode)
        for binding in configuration.bindings
        if binding.required and binding.key in failed
    }


def _source_group(key, island_mode):
    """Group readings from the grid and from each individually configured device."""
    parts = key.split(".")
    if parts[0] == "grid":
        return None if island_mode or key == "grid.island_mode" else "grid"
    if len(parts) >= 3 and parts[0] in {"battery", "solar", "device"}:
        return ".".join(parts[:2])
    if parts[0] in {"battery", "household", "pv"}:
        return parts[0]
    return None


class MeasurementOutages:
    """Persist confirmed episodes via the application's existing runtime state writer."""

    def __init__(self, repository, save_state):
        """Bind durable runtime state and start a fresh confirmation window."""
        self.repository = repository
        self.save_state = save_state
        self.pending = {}

    def _state(self):
        return self.repository.state.get(STATE_KEY, {"active": {}, "recovered": []})

    async def observe(
        self, groups, captured_at, *, configured=None, blocking=(), suppress_active=False
    ):
        """Keep unconfirmed periods in memory and persist only episode transitions."""
        if suppress_active:
            self.pending.clear()
            return
        previous = self._state()
        active = dict(previous["active"])
        if configured is not None:
            active = {
                group: row
                for group, row in active.items()
                if set(row["entities"]).issubset(configured.get(group, ()))
            }
        recovered = list(previous["recovered"])
        for group, sensors in groups.items():
            failed = sorted(entity for entity, broken in sensors.items() if broken)
            current = active.get(group)
            if failed:
                first, previous_capture = self.pending.get(group, (captured_at, captured_at))
                if captured_at - previous_capture > MAX_CONFIRMATION_GAP:
                    first = captured_at
                self.pending[group] = first, captured_at
                if current is None and captured_at - first >= OUTAGE_DELAY:
                    active[group] = {
                        "key": f"measurement-outage:{group}:{first.isoformat()}",
                        "group": group,
                        "since": first.isoformat(),
                        "entities": failed,
                        "seen": False,
                        "blocking": group in blocking,
                    }
                elif current is not None:
                    active[group] = {
                        **current,
                        "entities": sorted(set(current["entities"]) | set(failed)),
                        "blocking": group in blocking,
                    }
            else:
                self.pending.pop(group, None)
                if current is not None and set(current["entities"]).issubset(sensors):
                    recovered.append({**active.pop(group), "recovered_at": captured_at.isoformat()})
        self.pending = {group: start for group, start in self.pending.items() if group in groups}
        changed = {"active": active, "recovered": recovered[-MAX_RECOVERED_OUTAGES:]}
        if changed != previous:
            self.repository.state[STATE_KEY] = changed
            await self.save_state()

    def notices(self):
        """Keep active warnings visible and show unread recovered episodes."""
        state = self._state()
        return tuple(
            _notice(row)
            for row in (*state["active"].values(), *state["recovered"])
            if "recovered_at" not in row or not row["seen"]
        )

    def history(self):
        """Show acknowledged recovered incidents without increasing the bell count."""
        return tuple(_notice(row) for row in reversed(self._state()["recovered"]) if row["seen"])

    async def seen(self, key):
        """Acknowledge this exact episode even if recovery occurred during the click."""
        state = self._state()
        active = {
            group: {**row, "seen": True} if row["key"] == key else row
            for group, row in state["active"].items()
        }
        recovered = [
            {**row, "seen": True} if row["key"] == key else row for row in state["recovered"]
        ]
        if not any(row["key"] == key for row in (*active.values(), *recovered)):
            raise web.HTTPConflict(text="The sensor outage has changed")
        updated = {"active": active, "recovered": recovered}
        if updated != state:
            self.repository.state[STATE_KEY] = updated
            await self.save_state()


def _notice(row):
    """Describe the affected configured source and the actual recovery boundary."""
    entities = ", ".join(row["entities"])
    recovered_at = row.get("recovered_at")
    effect = (
        "A required reading is missing. A new plan cannot be calculated."
        if row.get("blocking")
        else "The affected meter data can be missing from history or energy calculations."
    )
    return Notification(
        row["key"],
        NOTICE_CODE,
        NoticeText(
            "Sensor readings recovered" if recovered_at else "Sensor readings unavailable",
            (
                f"{entities}. Home Assistant supplied usable readings again."
                if recovered_at
                else f"{entities}. Home Assistant could not supply usable readings. {effect} "
                "Check these sensors in Home Assistant and their selection in Installation settings."
            ),
            "Check installation",
            "/setup",
            "info" if recovered_at else "warning",
        ),
        state=Lifecycle.RECOVERED if recovered_at else Lifecycle.ACTIVE,
        blocks=("planning",) if row.get("blocking") and not recovered_at else (),
        since=datetime.fromisoformat(row["since"]),
        recovered_at=datetime.fromisoformat(recovered_at) if recovered_at else None,
        acknowledged=row["seen"],
    )


OUTAGES = web.AppKey("measurement_outages", MeasurementOutages)


def register_outages(app, center, repository, lock, save_state, *, reports_current):
    """Connect the outage owner to the existing notification center."""
    outages = MeasurementOutages(repository, save_state)
    app[OUTAGES] = outages

    def current_notices():
        """Keep recovered events visible during a general Home Assistant disconnect."""
        notices = outages.notices()
        if reports_current():
            return notices
        return tuple(notice for notice in notices if notice.state is Lifecycle.RECOVERED)

    center.register("measurement-outages", current_notices)

    async def seen(request):
        async with lock:
            await outages.seen(request.query.get("key"))
        return web.json_response({"acknowledged": True})

    app[NOTIFICATION_HISTORY] = lambda: [
        notice.document("measurement-outages") for notice in outages.history()
    ]
    app.router.add_post("/v1/notifications/measurement-outage-seen", seen)
    return outages
