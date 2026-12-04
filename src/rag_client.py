
import hashlib
import json
import time
import threading
import requests

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import RAGConfig, RAW_RESPONSE_DIR


class RAGClient:
    """Reusable client for evaluating LiteratureExplorer."""

    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        config: RAGConfig,
        cache_dir: Path = RAW_RESPONSE_DIR,
        previous_requests: int = 0
    ):
        self.config = config

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.records_dir = self.cache_dir / "requests"
        self.records_dir.mkdir(exist_ok=True)

        self.cache_index_path = self.cache_dir / "cache_index.json"
        self.request_log_path = self.cache_dir / "request_log.jsonl"

        self.lock = threading.RLock()

        self.semaphore = threading.BoundedSemaphore(
            config.max_concurrent_requests
        )

        self.thread_local = threading.local()
        self.sessions = []

        self.previous_requests = previous_requests
        self.request_count = self._load_request_count()
        self.cache_index = self._load_cache_index()

        # Keep compatibility with our earlier notebook.
        self.session = self._get_session()

    def _get_session(self):

        if not hasattr(self.thread_local, "session"):

            session = requests.Session()

            session.headers.update({
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json"
            })

            self.thread_local.session = session

            with self.lock:
                self.sessions.append(session)

        return self.thread_local.session

    def _load_request_count(self) -> int:

        count = self.previous_requests

        if self.request_log_path.exists():

            with open(
                self.request_log_path,
                "r",
                encoding="utf-8"
            ) as file:

                for line in file:

                    if line.strip():
                        entry = json.loads(line)

                        if entry.get("event") == "request_started":
                            count += 1

        return count

    def _load_cache_index(self) -> dict:

        if not self.cache_index_path.exists():
            return {}

        with open(
            self.cache_index_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def _write_json(self, path: Path, data: dict):

        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

        temporary_path.replace(path)

    def _cache_key(
        self,
        endpoint: str,
        payload: dict
    ) -> str:

        identity = {
            "endpoint": endpoint,
            "payload": payload
        }

        serialized = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def _get_cached_response(self, cache_key: str):

        with self.lock:

            filename = self.cache_index.get(cache_key)

            if filename is None:
                return None

            path = self.records_dir / filename

            if not path.exists():
                return None

            with open(path, "r", encoding="utf-8") as file:
                record = json.load(file)

            record["cached"] = True

            return record

    def _save_record(
        self,
        record: dict,
        cache_key: str
    ):

        filename = f"{record['request_id']}.json"

        with self.lock:

            self._write_json(
                self.records_dir / filename,
                record
            )

            if record["success"]:

                self.cache_index[cache_key] = filename

                self._write_json(
                    self.cache_index_path,
                    self.cache_index
                )

    def _append_log(self, entry: dict):

        with self.lock:

            with open(
                self.request_log_path,
                "a",
                encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(
                        entry,
                        ensure_ascii=False
                    ) + "\n"
                )

    def _reserve_request(
        self,
        request_id: str,
        endpoint: str,
        attempt: int
    ):

        with self.lock:

            if self.request_count >= self.config.max_requests:

                raise RuntimeError(
                    "LiteratureExplorer request budget reached."
                )

            self._append_log({
                "event": "request_started",
                "request_id": request_id,
                "endpoint": endpoint,
                "attempt": attempt,
                "timestamp_utc": datetime.now(
                    timezone.utc
                ).isoformat()
            })

            self.request_count += 1

    def _validate_response(
        self,
        endpoint: str,
        data: Any
    ) -> bool:

        if not isinstance(data, dict):
            return False

        contexts = data.get("contexts")

        if not isinstance(contexts, list):
            return False

        for chunk in contexts:

            if not isinstance(chunk, dict):
                return False

            if not isinstance(chunk.get("text"), str):
                return False

        if endpoint == "/v1/chat/completions":

            try:
                answer = data["choices"][0]["message"]["content"]

                if not isinstance(answer, str):
                    return False

            except (KeyError, IndexError, TypeError):
                return False

        return True

    def _sanitize(self, value):

        """Remove credentials from stored responses and logs."""

        if isinstance(value, str):

            return (
                value
                .replace(self.config.api_key, "[REDACTED_KEY]")
                .replace(self.config.base_url, "[REDACTED_URL]")
            )

        if isinstance(value, list):
            return [self._sanitize(item) for item in value]

        if isinstance(value, dict):

            return {
                self._sanitize(key): self._sanitize(item)
                for key, item in value.items()
            }

        return value

    def _post(
        self,
        endpoint: str,
        payload: dict[str, Any],
        question: str,
        use_cache: bool = True
    ) -> dict[str, Any]:

        cache_key = self._cache_key(
            endpoint,
            payload
        )

        if use_cache:

            cached_record = self._get_cached_response(
                cache_key
            )

            if cached_record is not None:
                return cached_record

        request_id = str(uuid4())

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        attempts = []
        response_data = None
        response_text = None
        status_code = None
        error = None
        success = False

        retry_wait_seconds = 0.0

        total_start = time.perf_counter()

        for attempt in range(
            1,
            self.config.max_retries + 2
        ):

            status_code = None
            response_data = None
            response_text = None
            error = None
            retryable = False
            retry_after = 0.0

            with self.semaphore:

                self._reserve_request(
                    request_id,
                    endpoint,
                    attempt
                )

                start_time = time.perf_counter()

                try:

                    response = self._get_session().post(
                        url=f"{self.config.base_url}{endpoint}",
                        json=payload,
                        timeout=self.config.timeout_seconds,
                        allow_redirects=False
                    )

                    status_code = response.status_code
                    response_text = response.text

                    try:
                        response_data = response.json()

                    except ValueError:
                        response_data = None

                    success = (
                        status_code == 200
                        and self._validate_response(
                            endpoint,
                            response_data
                        )
                    )

                    if not success:
                        error = f"HTTP_{status_code}_OR_INVALID_RESPONSE"

                    retryable = (
                        status_code in self.RETRYABLE_STATUS_CODES
                    )

                    try:
                        retry_after = float(
                            response.headers.get("Retry-After", 0)
                        )

                    except (ValueError, TypeError):
                        retry_after = 0.0

                except requests.RequestException as exc:

                    error = type(exc).__name__

                    retryable = isinstance(
                        exc,
                        (
                            requests.Timeout,
                            requests.ConnectionError
                        )
                    )

                    success = False

                latency = time.perf_counter() - start_time

            attempt_record = {
                "attempt": attempt,
                "status_code": status_code,
                "latency_seconds": latency,
                "success": success,
                "error": error,
                "response_body": self._sanitize(response_text)
            }

            attempts.append(attempt_record)

            self._append_log({
                "event": "request_finished",
                "request_id": request_id,
                "endpoint": endpoint,
                **{
                    key: value
                    for key, value in attempt_record.items()
                    if key != "response_body"
                }
            })

            if success:
                break

            if not retryable:
                break

            if attempt <= self.config.max_retries:

                delay = max(
                    self.config.retry_delay_seconds
                    * (2 ** (attempt - 1)),
                    retry_after
                )

                time.sleep(delay)
                retry_wait_seconds += delay

        total_latency = time.perf_counter() - total_start

        record = {
            "request_id": request_id,
            "timestamp_utc": timestamp,
            "endpoint": endpoint,
            "question": self._sanitize(question),
            "payload": self._sanitize(payload),
            "status_code": status_code,
            "success": success,
            "cached": False,
            "latency_seconds": attempts[-1]["latency_seconds"],
            "total_elapsed_seconds": total_latency,
            "retry_wait_seconds": retry_wait_seconds,
            "attempt_count": len(attempts),
            "attempts": attempts,
            "error": error,
            "response": self._sanitize(response_data)
        }

        self._save_record(record, cache_key)

        return record

    @staticmethod
    def _validate_question(question: str):

        if not isinstance(question, str) or not question.strip():

            raise ValueError(
                "Question must be a non-empty string."
            )

    def chat(
        self,
        question: str,
        use_cache: bool = True
    ) -> dict[str, Any]:

        self._validate_question(question)

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": question
                }
            ]
        }

        return self._post(
            endpoint="/v1/chat/completions",
            payload=payload,
            question=question,
            use_cache=use_cache
        )

    def retrieve(
        self,
        question: str,
        use_cache: bool = True
    ) -> dict[str, Any]:

        self._validate_question(question)

        payload = {
            "query": question
        }

        return self._post(
            endpoint="/v1/context",
            payload=payload,
            question=question,
            use_cache=use_cache
        )

    def budget_summary(self) -> dict:

        with self.lock:

            return {
                "requests_used": self.request_count,
                "request_limit": self.config.max_requests,
                "requests_remaining": (
                    self.config.max_requests
                    - self.request_count
                )
            }

    def close(self):

        for session in self.sessions:
            session.close()
