import logging
import os
import warnings

from rich.logging import RichHandler

# Suppress Hugging Face & Tokenizers noise
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")


def get_logger(name: str = "rag_system") -> logging.Logger:
    """
    Returns a configured logger with Rich formatting:
    colored levels, timestamps, and clickable file/line links in supported terminals.
    Silences noisy third-party loggers (httpx, huggingface, transformers, urllib3).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
        force=True,
    )

    # Silence third-party library verbose output
    for noisy_logger in [
        "httpx",
        "httpcore",
        "huggingface_hub",
        "transformers",
        "sentence_transformers",
        "urllib3",
        "chromadb",
        "chromadb.telemetry",
    ]:
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logging.getLogger(name)
