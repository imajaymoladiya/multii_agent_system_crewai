import logging
import logging.handlers
import os
import sys
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

_FMT = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# One log file per calendar day: logs/2026-06-23.log
_DATE_LOG = os.path.join(LOG_DIR, f"{datetime.now().strftime('%Y-%m-%d')}.log")


def _make_handlers():
    # Terminal output
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(_FMT)
    console.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

    # Date-stamped file — appends across server restarts on the same day
    daily = logging.FileHandler(_DATE_LOG, mode="a", encoding="utf-8")
    daily.setFormatter(_FMT)
    daily.setLevel(logging.DEBUG)

    return [console, daily]


_handlers = _make_handlers()


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        for h in _handlers:
            logger.addHandler(h)
        logger.propagate = False
    return logger


def log_agent_start(logger: logging.Logger, agent: str, topic: str):
    logger.info("=" * 70)
    logger.info(f"AGENT START  >>> {agent}")
    logger.info(f"TOPIC        >>> {topic}")
    logger.info("=" * 70)


def log_agent_end(logger: logging.Logger, agent: str, output: str):
    preview = (output[:300].replace("\n", " ") if output else "N/A") + "..."
    logger.info("-" * 70)
    logger.info(f"AGENT END    <<< {agent}")
    logger.info(f"OUTPUT       --- {preview}")
    logger.info("-" * 70)


def log_step(logger: logging.Logger, step: int, total: int, label: str):
    logger.info(f"[WORKFLOW] Step {step}/{total} — {label}")
