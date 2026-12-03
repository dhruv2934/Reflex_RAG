import logging

logger = logging.getLogger("reflex_rag")
logger.addHandler(logging.NullHandler())


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
