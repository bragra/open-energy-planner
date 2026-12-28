"""Shared consumption forecast notices do not blame an unrelated charge point."""

from open_energy_planner.appliances.cycles.notifications import explain_problem


def test_shared_forecast_wait_notice_names_consumption_forecasts():
    """A selected-consumer rebuild explains the affected operation and recovery action."""
    notice = explain_problem("appliance_forecast_boundary_unavailable")
    assert notice.title == "Waiting for consumption forecasts"
    assert "selected consumption devices" in notice.message
    assert "remaining household forecast" in notice.message
    assert "automatic retry" in notice.message
    assert "Consumption and cycles" in notice.message
    assert "charge point" not in notice.message.lower()
    assert notice.action_path == "/appliance-settings"
    assert explain_problem("ev_forecast_boundary_unavailable") is None
