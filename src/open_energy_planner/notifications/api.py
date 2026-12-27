"""Expose authenticated module-owned notices through the existing app middleware."""

from collections.abc import Callable

from aiohttp import web

from .collection import NotificationCenter

NOTIFICATIONS = web.AppKey("notifications", NotificationCenter)
NOTIFICATION_HISTORY = web.AppKey("notification_history", Callable)


def register(app: web.Application, center: NotificationCenter):
    """Install one read-only collection route and a shared module-registration seam."""
    app[NOTIFICATIONS] = center

    async def notifications(_request):
        """Read a synchronous status snapshot without taking the product mutation lock."""
        result = center.document()
        history = app.get(NOTIFICATION_HISTORY)
        if history is not None:
            result["history"] = center.history_document(history)
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    app.router.add_get("/v1/notifications", notifications)
