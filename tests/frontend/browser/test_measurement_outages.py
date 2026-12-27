"""Confirm recovered sensor outages stay unread until seen on both viewports."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import expect


@pytest.mark.parametrize("app_site", ["ingress"], indirect=True)
def test_seen_dismisses_recovered_measurement_notification(app_page):
    """Retain the recovered incident until the operator explicitly acknowledges it."""
    page, url = app_page
    notice = {
        "key": "measurement-outage:grid:2026-10-31T10:00:00+00:00",
        "owner": "measurement-outages",
        "code": "measurement_outage",
        "title": "Sensor readings recovered",
        "message": "sensor.example_grid\n\nHome Assistant is reporting usable readings again. Data from the outage period may still be missing.",
        "level": "info",
        "state": "active",
        "blocks": [],
        "action_label": "Check installation",
        "action_path": "/setup",
        "since": "2026-10-31T10:00:00+00:00",
        "recovered_at": "2026-11-02T10:00:00+00:00",
    }
    result = {"notifications": [notice]}
    page.route("**/v1/notifications", lambda route: route.fulfill(json=result))

    def acknowledge(route):
        """Dismiss the acknowledged recovery without creating another entry."""
        assert route.request.method == "POST"
        assert parse_qs(urlsplit(route.request.url).query) == {"key": [notice["key"]]}
        result["notifications"] = []
        route.fulfill(json={"acknowledged": True})

    page.route("**/v1/notifications/measurement-outage-seen?*", acknowledge)
    page.goto(url + "/setup")
    bell = page.locator(".notification-toggle")
    bell.click()
    popup = page.get_by_role("dialog", name="Notifications", exact=True)
    expect(popup).to_contain_text("Sensor readings recovered")
    expect(popup).to_contain_text("sensor.example_grid")
    expect(popup).to_contain_text("Data from the outage period may still be missing.")
    expect(popup).to_contain_text("Started at:")
    expect(popup).to_contain_text("Recovered at:")
    expect(popup).to_contain_text("Outage duration: 2 d 0 h 0 min")
    seen = popup.get_by_role("button", name="Seen", exact=True)
    expect(popup.get_by_role("listitem").locator(":scope > :last-child")).to_have_text("Seen")
    output = Path("results/ci")
    output.mkdir(parents=True, exist_ok=True)
    popup.screenshot(path=output / f"measurement-recovered-{page.viewport_size['width']}.png")
    seen.click()
    expect(bell).to_be_hidden()
    expect(page.get_by_text("Sensor readings recovered", exact=True)).to_have_count(0)
