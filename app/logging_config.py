
import json
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("car_price_api")


def log_event(event: str, data: dict | None = None):
    logger.info(
        json.dumps(
            {
                "event": event,
                "data": data or {},
            }
        )
    )