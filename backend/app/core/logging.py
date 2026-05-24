"""
Logging configuration.
Produces structured JSON logs in production, pretty logs in development.
"""

import logging
import sys
from typing import Any, Dict

from app.core.config import settings


class JSONFormatter(logging.Formatter):
    """
    Formats log records as single-line JSON.
    Makes logs easy to parse by log aggregators (Datadog, Loki, etc.)
    """

    def format(self, record: logging.LogRecord) -> str:
        import json
        import traceback

        log_data: Dict[str, Any] = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = traceback.format_exception(*record.exc_info)

        # Add any extra fields attached to the record
        for key, value in record.__dict__.items():
            if key not in {
                "args", "asctime", "created", "exc_info", "exc_text",
                "filename", "funcName", "id", "levelname", "levelno",
                "lineno", "module", "msecs", "message", "msg", "name",
                "pathname", "process", "processName", "relativeCreated",
                "stack_info", "thread", "threadName",
            }:
                log_data[key] = value

        return json.dumps(log_data)


def setup_logging() -> None:
    """
    Configure root logger based on settings.
    Call this once at application startup.
    """
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Remove any existing handlers
    root_logger = logging.getLogger()
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)

    if settings.log_format == "json" and settings.app_env != "development":
        handler.setFormatter(JSONFormatter())
    else:
        # Pretty format for local development
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    # Quieten noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a named logger. Use this in every module instead of print()."""
    return logging.getLogger(name)
