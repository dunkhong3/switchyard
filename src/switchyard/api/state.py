"""What the HTTP app keeps between requests, which is the gateway, the key store and admin logins."""

from __future__ import annotations

from dataclasses import dataclass, field

from switchyard.api.keys import KeyStore
from switchyard.api.ui.auth import UiAuth
from switchyard.execution.gateway import Gateway


@dataclass
class AppState:
    gateway: Gateway
    keys: KeyStore | None
    ui: UiAuth = field(default_factory=UiAuth)
