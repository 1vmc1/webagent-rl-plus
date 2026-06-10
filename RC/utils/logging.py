"""webagent_rl_plus/utils/logging.py
Централизованный логгер на базе Rich.
"""

import logging


def get_logger(name: str) -> logging.Logger:
    try:
        from rich.logging import RichHandler
        from rich.console import Console
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True)],
        )
    except ImportError:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    return logging.getLogger(name)
