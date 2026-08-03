"""Logger — Structured logging with color and file output"""
"""JARVIS — Logger | utils/logger.py
Structured, colored, rotating logger with file + console + remote output.
"""
import logging, logging.handlers, os, sys, time
from typing import Optional
from utils.constants import LOGS_DIR


class ColorFormatter(logging.Formatter):
    COLORS = {
        "DEBUG":    "\033[36m",    # Cyan
        "INFO":     "\033[32m",    # Green
        "WARNING":  "\033[33m",    # Yellow
        "ERROR":    "\033[31m",    # Red
        "CRITICAL": "\033[35m",    # Magenta
    }
    RESET   = "\033[0m"
    BOLD    = "\033[1m"

    def format(self, record: logging.LogRecord) -> str:
        color  = self.COLORS.get(record.levelname, "")
        reset  = self.RESET
        name   = record.name.replace("JARVIS.", "")
        ts     = self.formatTime(record, "%H:%M:%S")
        level  = f"{color}{record.levelname:8s}{reset}"
        module = f"\033[90m[{name}]{reset}"
        msg    = record.getMessage()
        line   = f"{ts} {level} {module} {msg}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logger(
    name: str = "JARVIS",
    level: str = "INFO",
    log_file: bool = True,
    max_bytes: int = 10 * 1024 * 1024,   # 10 MB
    backup_count: int = 5,
    colored_console: bool = True,
) -> logging.Logger:
    """Configure and return the root JARVIS logger."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logger    = logging.getLogger(name)
    logger.setLevel(log_level)

    if logger.handlers:
        return logger

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(log_level)
    if colored_console and sys.stdout.isatty():
        console.setFormatter(ColorFormatter())
    else:
        console.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        ))
    logger.addHandler(console)

    # File handler (rotating)
    if log_file:
        log_path = LOGS_DIR / f"jarvis_{time.strftime('%Y-%m-%d')}.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-8s [%(name)s] %(message)s %(filename)s:%(lineno)d",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def get_logger(module: str) -> logging.Logger:
    return logging.getLogger(f"JARVIS.{module}")


# Initialize on import
_root_logger = setup_logger()