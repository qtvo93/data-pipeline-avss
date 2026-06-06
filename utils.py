import logging
from pathlib import Path


CLASS_8 = {
    "whale": 0,
    "fish": 1,
    "unidentified": 2,
    "physical": 3,
    "ships": 4,
    "communications": 5,
    "sonar": 6,
    "torpedo": 7,
}


def setup_logging(level: int = logging.INFO) -> None:
    """Configure basic logging for scripts."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s: %(message)s")


def get_logger(name: str = __name__):
    return logging.getLogger(name)


def map_8class_to_binary(label: int, ship_class_id: int = 4) -> int:
    return 0 if int(label) == ship_class_id else 1
