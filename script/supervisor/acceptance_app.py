"""Compose simulated prices and weather only inside the disposable Supervisor acceptance app image."""

import os
from contextlib import asynccontextmanager


@asynccontextmanager
async def temperature_factory(documents=None, history_start=None):
    """Accept the production history dependencies and supply fixed offline temperatures."""
    from acceptance_sources import TestTemperatures

    yield TestTemperatures()


@asynccontextmanager
async def live_weather_factory(store=None, history_start=None):
    """Supply the existing simulated irradiance and temperature through the live weather port."""
    from acceptance_sources import TestWeather

    yield TestWeather()


def price_factory(market_area, *, home_assistant=False):
    """Supply deterministic market data through the production price-service port."""
    from acceptance_sources import TestPrices

    from open_energy_planner.prices.storage.adapters.store import PriceStore
    from open_energy_planner.storage.adapters.documents import SqlDocuments

    @asynccontextmanager
    async def opened(database_engine):
        """Keep normal price persistence without external market requests."""
        yield TestPrices(
            market_area, None, None, PriceStore(SqlDocuments(database_engine, "prices"))
        )

    return opened


def main():
    """Use deterministic market and weather inputs for the disposable acceptance."""
    if os.environ.get("OEP_SUPERVISOR_SMOKE") != "1":
        raise RuntimeError("Simulated prices and weather require disposable Supervisor acceptance")
    from production_ha_app import main as production_main

    from open_energy_planner.prices import bootstrap
    from open_energy_planner.weather import history, provider, satellite

    bootstrap.price_factory = price_factory
    history.weather_factory = temperature_factory
    provider.live_weather_factory = live_weather_factory
    satellite.satellite_factory = None
    production_main()


if __name__ == "__main__":
    main()
