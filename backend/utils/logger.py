import logging
import os
import sys


def configure_logging() -> None:
    level = os.getenv(
        "MORPHOTRIAD_LOG_LEVEL", "INFO"
    ).strip().upper()

    if level not in {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }:
        raise ValueError(
            f"Invalid logging level: {level}"
        )

    logger = logging.getLogger("backend")
    logger.setLevel(level)
    logger.propagate = False

    if any(
        handler.name == "morphotriad-console"
        for handler in logger.handlers
    ):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.name = "morphotriad-console"

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    handler.setFormatter(formatter)
    logger.addHandler(handler)