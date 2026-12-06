"""Uvicorn entry point for the local authenticated API."""

import logging
import threading
from contextlib import asynccontextmanager

from local_app.api import app, create_app
from local_app.runtime import warn_if_models_missing

__all__ = ["app", "create_app"]

startup_checks: list[threading.Thread] = []
_app_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _lifespan(application):
    # In the background: a slow or absent Ollama must not delay the API.
    check = threading.Thread(target=warn_if_models_missing, daemon=True,
                             args=(application.state.runtime, logging.getLogger("teachcopilot")))
    check.start()
    startup_checks.append(check)
    async with _app_lifespan(application) as state:
        yield state


app.router.lifespan_context = _lifespan
