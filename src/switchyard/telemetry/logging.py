"""Structured JSON logs through structlog, with secret redaction as the last step before output.

Every line carries a time, a level and an event name in `noun.verb` form,
such as `request.completed`, plus the request ID, app and model where they
apply (design section 13.4). The redaction processor runs on every value,
including formatted exceptions, so a key that slips into a message is masked
before it reaches stdout or the log file.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any

import structlog
from structlog.typing import EventDict, WrappedLogger

from switchyard.core.redact import redact_value

_LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40, "critical": 50}


def redact_processor(_logger: WrappedLogger, _method: str, event_dict: EventDict) -> EventDict:
    return {key: redact_value(value, key) for key, value in event_dict.items()}


def configure_logging(level: str = "info", file: str | None = None) -> None:
    """Send JSON logs to stdout and, when a file is given, to a rotating log file."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if file:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(file, maxBytes=20_000_000, backupCount=5)
        )
    root = logging.getLogger("switchyard")
    root.handlers.clear()
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)
    root.setLevel(_LEVELS.get(level.lower(), 20))
    root.propagate = False
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            redact_processor,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(_LEVELS.get(level.lower(), 20)),
        cache_logger_on_first_use=False,
    )


def get_logger(**initial: Any) -> Any:
    return structlog.get_logger("switchyard").bind(**initial)
