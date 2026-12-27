"""Confirm recovered sensor outages stay unread until seen on both viewports."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import expect


@pytest.mark.parametrize("app_site", ["ingress"], indirect=True)
def test_recovered_measurement_moves_from_notifications_to_history(app_page):
    """Retain the recovered incident until the operator explicitly acknowledges it."""
    page, url = app_page
    notice = {
        "key": "measurement-outage:grid:2026-10-31T10:00:00+00:00",
        "owner": "measurement-outages",
        "code": "measurement_outage",
        "title": "Sensor readings recovered",
        "message": "sensor.example_grid\n\nHome Assistant supplied usable readings again.",
        "level": "info",
        "state": "active",
        "blocks": [],
        "action_label": "Check installation",
        "action_path": "/setup",
        "since": "2026-10-31T10:00:00+00:00",
        "recovered_at": "2026-11-02T10:00:00+00:00",
    }
    result = {"notifications": [notice], "history": []}
    page.route("**/v1/notifications", lambda route: route.fulfill(json=result))

    def acknowledge(route):
        """Keep the original incident in history after the matching POST."""
        assert route.request.method == "POST"
        assert parse_qs(urlsplit(route.request.url).query) == {"key": [notice["key"]]}
        archive = [
            {
                **notice,
                "key": f"incident-{index}",
                "message": f"sensor.previous_{index}",
                "acknowledged": True,
            }
            for index in range(25)
        ]
        result.update(notifications=[], history=[{**notice, "acknowledged": True}, *archive])
        route.fulfill(json={"acknowledged": True})

    page.route("**/v1/notifications/measurement-outage-seen?*", acknowledge)
    page.goto(url + "/setup")
    bell = page.locator(".notification-toggle")
    bell.click()
    popup = page.get_by_role("dialog", name="Notifications", exact=True)
    expect(popup).to_contain_text("Sensor readings recovered")
    expect(popup).to_contain_text("sensor.example_grid")
    expect(popup).to_contain_text("Outage duration: 2 d 0 h 0 min")
    output = Path("results/ci")
    output.mkdir(parents=True, exist_ok=True)
    popup.screenshot(path=output / f"measurement-recovered-{page.viewport_size['width']}.png")
    popup.get_by_role("button", name="Seen", exact=True).click()
    expect(bell).to_be_hidden()
    page.get_by_text("Sensor outage history", exact=True).click()
    banner = page.get_by_role("region", name="Notifications", exact=True)
    history = banner.locator(".sensor-outage-history")
    expect(history.get_by_role("listitem")).to_have_count(25)
    expect(history.get_by_role("status")).to_have_text("Page 1")
    history.screenshot(path=output / f"measurement-history-{page.viewport_size['width']}.png")
    history.get_by_role("button", name="Next").click()
    expect(history.get_by_role("listitem")).to_have_count(1)
    expect(history.get_by_role("status")).to_have_text("Page 2")
    history.get_by_role("button", name="Previous").click()
    history.locator("summary").filter(has_text="sensor.example_grid").click()
    expect(banner.get_by_role("heading", name="Sensor readings recovered")).to_be_visible()
    incident = history.get_by_role("listitem").filter(has_text="sensor.example_grid")
    expect(incident.get_by_text("Outage duration: 2 d 0 h 0 min", exact=True)).to_be_visible()
    history.get_by_role("button", name="Next").click()
    history.get_by_role("button", name="Previous").click()
    expect(incident.get_by_role("article")).to_be_visible()
    incident.locator("summary").click()
    history.get_by_role("button", name="Next").click()
    history.get_by_role("button", name="Previous").click()
    expect(incident.get_by_role("article")).to_be_hidden()
    incident.locator("summary").click()

    expect(banner.get_by_role("button", name="Seen", exact=True)).to_have_count(0)
    result["history"][0]["message"] = "sensor.example_grid\n\nUpdated measurement history."
    with page.expect_response("**/v1/notifications") as refreshed:
        page.evaluate(
            """async () => {
                const pageModule = document.querySelector('script[type="module"][src]').src;
                const {refreshNotifications} = await import(new URL('./notifications.js', pageModule).href);
                await refreshNotifications({ingress: true, timezone: "UTC"});
            }"""
        )
    assert refreshed.value.json()["history"][0]["message"].endswith("Updated measurement history.")
    expect(
        incident.get_by_role("article").get_by_text("Updated measurement history.", exact=True)
    ).to_be_visible()
