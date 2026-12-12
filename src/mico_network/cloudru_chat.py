"""Budgeted, resumable GPT-OSS requests on the internal Cloud.ru endpoint."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Callable

from mico_network.cloudru_client import (
    DEFAULT_BASE_URL,
    CloudRuClient,
    CloudRuConnectionError,
    CloudRuHTTPError,
    UsageLedger,
    _token_upper_bound,
)

MODEL = "openai/gpt-oss-120b"
INPUT_RUB_PER_MILLION = 15.86
OUTPUT_RUB_PER_MILLION = 61.00
MAX_BUDGET_RUB = 100.0
ATTEMPTS = 2


def generation_attempts(record: dict) -> int:
    return sum(attempt.get("status") not in {401, 403} for attempt in record["attempts"])


def cost_rub(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * INPUT_RUB_PER_MILLION + completion_tokens * OUTPUT_RUB_PER_MILLION) / 1e6


def chat_usage(response: dict) -> dict:
    usage = response["usage"]
    prompt, completion, total = (usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
    if any(type(n) is not int or n < 0 for n in (prompt, completion, total)) or total != prompt + completion:
        raise ValueError("Invalid chat usage")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= completion):
        raise ValueError("Invalid reasoning usage")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "visible_completion_tokens": None if reasoning is None else completion - reasoning,
        "total_tokens": total,
    }


def write_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class CloudRuChatClient(CloudRuClient):
    model = MODEL
    token_cost = staticmethod(cost_rub)

    def __init__(self, cache_dir: Path, budget_rub: float):
        if not 0 <= budget_rub <= MAX_BUDGET_RUB:
            raise ValueError("P5 budget must be between 0 and 100 RUB")
        super().__init__(base_url=DEFAULT_BASE_URL, max_retries=1, timeout_sec=60)
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = UsageLedger(cache_dir / "usage_log.jsonl", budget_rub)

    def _open(self, request):
        return urllib.request.build_opener(_NoRedirect()).open(request, timeout=self.timeout_sec)

    def _maximum(self, payload: dict) -> tuple[int, int, float]:
        if payload["model"] != self.model:
            raise ValueError(f"Only {self.model} is authorized for this client")
        input_max = _token_upper_bound(json.dumps(payload["messages"], ensure_ascii=False), overhead=256)
        output_max = payload["max_completion_tokens"]
        if type(output_max) is not int or not 1 <= output_max <= 2048:
            raise ValueError("Invalid max_completion_tokens")
        return input_max, output_max, self.token_cost(input_max, output_max)

    def _path(self, payload: dict, version: str) -> Path:
        identity = {"prompt_version": version, "payload": payload, "base_url": self.base_url}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def read(self, payload: dict, version: str) -> dict | None:
        path = self._path(payload, version)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def preflight(self, payloads: list[dict], version: str) -> float:
        maximum = 0.0
        for payload in payloads:
            record = self.read(payload, version)
            if record and record["result"] is not None:
                continue
            used = generation_attempts(record) if record else 0
            maximum += self._maximum(payload)[2] * (ATTEMPTS - used)
        self.ledger.check(maximum)
        return maximum

    def classify(self, payload: dict, version: str, validate: Callable[[dict], dict]) -> dict:
        path = self._path(payload, version)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._classify_locked(payload, version, path, validate)

    def _classify_locked(self, payload: dict, version: str, path: Path, validate: Callable) -> dict:
        record = self.read(payload, version) or {
            "prompt_version": version, "payload": payload, "result": None, "attempts": [],
        }
        if record["result"] is not None:
            return record
        input_max, output_max, maximum = self._maximum(payload)
        for index in range(generation_attempts(record), ATTEMPTS):
            attempt = {}
            started = time.perf_counter()

            def reserve() -> str:
                request_id = self.ledger.reserve(maximum, model=self.model, cache_key=path.stem)
                attempt.update(request_id=request_id, state="started")
                record["attempts"].append(attempt)
                write_json(path, record)
                return request_id

            try:
                response, request_id = self._request_json("/chat/completions", payload, reserve=reserve)
            except CloudRuHTTPError as exc:
                attempt.update(state="http_error", status=exc.status)
                if not exc.retryable:
                    attempt["elapsed_sec"] = time.perf_counter() - started
                    write_json(path, record)
                    raise
            except (CloudRuConnectionError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not attempt:
                    raise
                attempt.update(state="transport_error", error=type(exc).__name__)
            else:
                attempt.update(response=response, state="invalid_usage")
                try:
                    usage = chat_usage(response)
                except (KeyError, TypeError, AttributeError, ValueError):
                    pass
                else:
                    cost = self.token_cost(usage["prompt_tokens"], usage["completion_tokens"])
                    attempt.update(usage=usage, cost_rub=cost)
                    self.ledger.settle(request_id, cost, model=self.model, cache_key=path.stem, **usage)
                    if usage["prompt_tokens"] > input_max or usage["completion_tokens"] > output_max:
                        attempt.update(state="usage_exceeds_bound", elapsed_sec=time.perf_counter() - started)
                        write_json(path, record)
                        raise RuntimeError("Chat usage exceeded the reserved token bound")
                    try:
                        record["result"] = validate(response)
                    except (KeyError, IndexError, TypeError, ValueError) as exc:
                        attempt.update(state="invalid_response", error=type(exc).__name__)
                    else:
                        attempt["state"] = "valid"
            attempt["elapsed_sec"] = time.perf_counter() - started
            write_json(path, record)
            if record["result"] is not None:
                break
            if index + 1 < ATTEMPTS:
                time.sleep(1.5)
        return record
