"""What the HTTP app keeps between requests, which is the gateway and the key store."""

from __future__ import annotations

from dataclasses import dataclass

from switchyard.api.keys import KeyStore
from switchyard.execution.gateway import Gateway


@dataclass
class AppState:
    gateway: Gateway
    keys: KeyStore | None
