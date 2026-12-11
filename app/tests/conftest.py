"""Shared test fixtures."""

from collections.abc import Callable
from typing import Any

import httpx
import pytest


@pytest.fixture
def mock_httpx(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[[httpx.Request], httpx.Response]], None]:
    """Route every ``httpx.AsyncClient`` in the app through a mock transport handler."""
    real_client = httpx.AsyncClient

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> None:
        def client_factory(*_args: Any, **kwargs: Any) -> httpx.AsyncClient:
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    return install
