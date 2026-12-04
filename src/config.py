import os

from pathlib import Path
from dataclasses import dataclass, field
from urllib.parse import urlparse

from dotenv import load_dotenv

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuration file
ENV_PATH = PROJECT_ROOT / ".env"

# Data directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_RESPONSE_DIR = DATA_DIR / "raw_responses"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results"

SYSTEM_RESULTS_DIR = RESULTS_DIR / "system_tests"

METRICS_DIR = RESULTS_DIR / "metrics"

FIGURES_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class RAGConfig:

    base_url: str = field(repr=False)

    api_key: str = field(repr=False)

    timeout_seconds: int = 120

    max_retries: int = 3

    retry_delay_seconds: float = 5.0

    max_requests: int = 950

    max_concurrent_requests: int = 2

    @property
    def chat_url(self) -> str:

        return f"{self.base_url}/v1/chat/completions"

    @property
    def context_url(self) -> str:

        return f"{self.base_url}/v1/context"


def load_rag_config() -> RAGConfig:

    # Load environment variables
    load_dotenv(
        dotenv_path=ENV_PATH,
        override=True
    )

    # Read credentials
    base_url = os.getenv(
        "RAG_BASE_URL", ""
    ).strip().rstrip("/")

    api_key = os.getenv(
        "RAG_API_KEY", ""
    ).strip()

    # Normalize the base URL
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    # Validate URL
    parsed_url = urlparse(base_url)

    if (
        parsed_url.scheme != "https"
        or not parsed_url.hostname
        or not parsed_url.hostname.endswith(".on.aws")
        or parsed_url.path
        or parsed_url.query
        or parsed_url.fragment
        or parsed_url.username is not None
        or any(char.isspace() for char in base_url)
    ):
        raise ValueError(
            "Invalid RAG_BASE_URL configuration."
        )

    # Validate API key format
    if len(api_key) <= 20 or not api_key.isalnum():
        raise ValueError(
            "Invalid RAG_API_KEY configuration."
        )

    # Load request settings
    timeout = int(
        os.getenv("RAG_TIMEOUT_SECONDS", "120")
    )

    max_retries = int(
        os.getenv("RAG_MAX_RETRIES", "3")
    )

    retry_delay = float(
        os.getenv("RAG_RETRY_DELAY_SECONDS", "5")
    )

    max_requests = int(
        os.getenv("RAG_MAX_REQUESTS", "950")
    )

    max_concurrent = int(
        os.getenv("RAG_MAX_CONCURRENT_REQUESTS", "2")
    )

    # Validate request settings
    if timeout <= 0:
        raise ValueError(
            "Timeout must be positive."
        )

    if max_retries < 0:
        raise ValueError(
            "Maximum retries cannot be negative."
        )

    if retry_delay < 5:
        raise ValueError(
            "Retry delay must be at least 5 seconds."
        )

    if not 1 <= max_requests <= 950:
        raise ValueError(
            "Request budget must be between 1 and 950."
        )

    if not 1 <= max_concurrent <= 3:
        raise ValueError(
            "Maximum concurrency must be between 1 and 3."
        )

    # Create validated configuration object
    return RAGConfig(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout,
        max_retries=max_retries,
        retry_delay_seconds=retry_delay,
        max_requests=max_requests,
        max_concurrent_requests=max_concurrent
    )