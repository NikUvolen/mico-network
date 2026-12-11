"""Cloud.ru Foundation Models HTTP, caching and budget tracking."""

from __future__ import annotations

import hashlib
import fcntl
import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
# Official Cloud.ru tariff with VAT for Qwen/Qwen3-Embedding-0.6B: 0.854 RUB per 1M input tokens
QWEN3_EMBEDDING_PRICE_PER_1M_RUB = 0.854


class BudgetExceeded(RuntimeError):
    """The next request would exceed the authorized budget."""


class CloudRuHTTPError(RuntimeError):
    def __init__(self, status: int, detail: str = ""):
        self.status = status
        super().__init__(f"Cloud.ru API HTTP {status}" + (f": {detail}" if detail else ""))

    @property
    def retryable(self) -> bool:
        return self.status in {429, 500, 502, 503, 504}


class CloudRuConnectionError(RuntimeError):
    pass


class UsageLedger:
    """Persist each reservation before transmission and charge it until settled."""

    def __init__(self, path: Path, limit_rub: float):
        if not math.isfinite(limit_rub) or limit_rub < 0:
            raise ValueError("Invalid Cloud.ru budget")
        self.path = path
        self.limit_rub = limit_rub

    @contextmanager
    def _locked(self):
        with self.path.open("a+", encoding="utf-8") as fp:
            fcntl.flock(fp, fcntl.LOCK_EX)
            fp.seek(0)
            legacy = []
            attempts = {}
            for line in fp:
                if not line.strip():
                    continue
                entry = json.loads(line)
                cost = entry["cost_rub"]
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError("Invalid cost in Cloud.ru ledger")
                if "request_id" in entry:
                    attempts[entry["request_id"]] = cost
                else:
                    legacy.append(cost)
            yield fp, math.fsum([*legacy, *attempts.values()])

    @staticmethod
    def _append(fp, entry: dict) -> None:
        fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fp.flush()
        os.fsync(fp.fileno())

    def _check(self, spent: float, maximum: float) -> None:
        if spent + maximum > self.limit_rub:
            raise BudgetExceeded(
                f"Cloud.ru budget: {spent:.6f} + {maximum:.6f} > {self.limit_rub:.2f} RUB."
            )

    def total(self) -> float:
        with self._locked() as (_, spent):
            return spent

    def check(self, maximum: float) -> None:
        with self._locked() as (_, spent):
            self._check(spent, maximum)

    def reserve(self, maximum: float, **fields) -> str:
        request_id = uuid.uuid4().hex
        with self._locked() as (fp, spent):
            self._check(spent, maximum)
            self._append(fp, dict(fields, request_id=request_id, state="reserved", cost_rub=maximum))
        return request_id

    def settle(self, request_id: str, cost: float, **fields) -> None:
        with self._locked() as (fp, _):
            self._append(fp, dict(fields, request_id=request_id, state="settled", cost_rub=cost))


def _token_upper_bound(text: str, overhead: int) -> int:
    return len(text.encode("utf-8")) + overhead


def load_env_file(env_path: Path = Path(".env")) -> None:
    """Populate os.environ from a local .env file without overriding existing vars."""
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class EmbeddingBatchResult:
    embeddings: np.ndarray
    model: str
    dimension: int
    prompt_tokens: int
    total_tokens: int
    cost_rub: float
    cached: bool
    elapsed_sec: float


class CloudRuClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        timeout_sec: int = 30,
    ) -> None:
        load_env_file()
        self.api_key = api_key or os.environ.get("CLOUDRU_API_KEY", "")
        self.base_url = (base_url or os.environ.get("CLOUDRU_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError("CLOUDRU_API_KEY is not configured in environment or .env.")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _open(self, request: urllib.request.Request):
        return urllib.request.urlopen(request, timeout=self.timeout_sec)

    def _request_json(self, path: str, payload: dict[str, object] | None = None,
                      *, reserve=None) -> tuple[dict, str | None]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        method = "POST" if payload is not None else "GET"
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
            request_id = reserve() if reserve is not None else None
            try:
                with self._open(req) as resp:
                    return json.loads(resp.read().decode("utf-8")), request_id
            except urllib.error.HTTPError as exc:
                last_err = exc
                detail = exc.read(2048).decode("utf-8", errors="replace")
                if self.api_key:
                    detail = detail.replace(self.api_key, "[redacted]")
                error = CloudRuHTTPError(exc.code, " ".join(detail.split())[:300])
                exc.close()
                if error.retryable and attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                raise error from None
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                raise CloudRuConnectionError(f"Cloud.ru API connection error: {exc}") from exc

        raise RuntimeError(f"Cloud.ru API failed after {self.max_retries} attempts: {last_err}")

    def check_model_available(self, model: str) -> bool:
        resp, _ = self._request_json("/models")
        ids = {item.get("id") for item in resp.get("data", []) if isinstance(item, dict)}
        return model in ids


class CloudRuEmbeddingClient(CloudRuClient):
    """OpenAI-compatible embeddings with persistent per-attempt budget tracking."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_dir: Path = Path("outputs/cache/cloudru_embeddings"),
        budget_limit_rub: float = 5.0,
        price_per_1m_rub: float = QWEN3_EMBEDDING_PRICE_PER_1M_RUB,
        max_retries: int = 3,
        timeout_sec: int = 30,
    ) -> None:
        super().__init__(api_key, base_url, max_retries, timeout_sec)
        if not math.isfinite(price_per_1m_rub) or price_per_1m_rub < 0:
            raise ValueError("Invalid embedding tariff")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.price_per_1m_rub = price_per_1m_rub
        self.usage_log_path = self.cache_dir / "usage_log.jsonl"
        self.ledger = UsageLedger(self.usage_log_path, budget_limit_rub)

    def total_spent_rub(self) -> float:
        return self.ledger.total()

    def _cost(self, tokens: int) -> float:
        return tokens * self.price_per_1m_rub / 1_000_000

    def _cache_key(self, model: str, texts: list[str], encoding_format: str) -> str:
        payload = json.dumps(
            {"model": model, "encoding_format": encoding_format, "texts": texts},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def embed_texts(
        self,
        texts: list[str],
        model: str = "Qwen/Qwen3-Embedding-0.6B",
        batch_size: int = 32,
        normalize: bool = True,
        tag: str = "default",
    ) -> EmbeddingBatchResult:
        if not texts:
            raise ValueError("Input texts must not be empty.")

        key = self._cache_key(model, texts, "float")
        cache_npz = self.cache_dir / f"{key}.npz"
        cache_meta = self.cache_dir / f"{key}.json"

        t0 = time.perf_counter()
        if cache_npz.is_file() and cache_meta.is_file():
            vectors = np.load(cache_npz)["embeddings"]
            meta = json.loads(cache_meta.read_text(encoding="utf-8"))
            if normalize:
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                vectors = vectors / np.clip(norms, 1e-12, None)
            return EmbeddingBatchResult(
                embeddings=vectors,
                model=model,
                dimension=int(vectors.shape[1]),
                prompt_tokens=int(meta["prompt_tokens"]),
                total_tokens=int(meta["total_tokens"]),
                cost_rub=float(meta["cost_rub"]),
                cached=True,
                elapsed_sec=time.perf_counter() - t0,
            )

        input_bounds = [_token_upper_bound(text, overhead=32) for text in texts]
        self.ledger.check(self._cost(sum(input_bounds)))

        all_vectors: list[list[float]] = []
        prompt_tokens_sum = 0
        total_tokens_sum = 0

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            maximum = self._cost(sum(input_bounds[start : start + batch_size]))
            resp, request_id = self._request_json(
                "/embeddings",
                payload={
                    "model": model,
                    "input": batch,
                    "encoding_format": "float",
                },
                reserve=lambda: self.ledger.reserve(maximum, model=model, tag=tag),
            )
            usage = resp["usage"]
            prompt_tokens = usage["prompt_tokens"]
            total_tokens = usage.get("total_tokens", prompt_tokens)
            if type(prompt_tokens) is not int or prompt_tokens < 0:
                raise ValueError("Invalid embedding prompt_tokens")
            cost = self._cost(prompt_tokens)
            self.ledger.settle(request_id, cost, model=model, tag=tag,
                               prompt_tokens=prompt_tokens, total_tokens=total_tokens)
            if cost > maximum:
                raise RuntimeError("Embedding usage exceeded the reserved bound")
            data_items = sorted(resp["data"], key=lambda x: int(x["index"]))
            all_vectors.extend(item["embedding"] for item in data_items)
            prompt_tokens_sum += prompt_tokens
            total_tokens_sum += total_tokens

        raw_vectors = np.asarray(all_vectors, dtype=np.float32)
        cost_rub = self._cost(prompt_tokens_sum)

        np.savez_compressed(cache_npz, embeddings=raw_vectors)
        meta = {
            "model": model,
            "tag": tag,
            "count": len(texts),
            "dimension": int(raw_vectors.shape[1]),
            "prompt_tokens": prompt_tokens_sum,
            "total_tokens": total_tokens_sum,
            "cost_rub": cost_rub,
            "normalized_on_return": normalize,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        cache_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        out_vectors = raw_vectors
        if normalize:
            norms = np.linalg.norm(out_vectors, axis=1, keepdims=True)
            out_vectors = out_vectors / np.clip(norms, 1e-12, None)

        return EmbeddingBatchResult(
            embeddings=out_vectors,
            model=model,
            dimension=int(out_vectors.shape[1]),
            prompt_tokens=prompt_tokens_sum,
            total_tokens=total_tokens_sum,
            cost_rub=cost_rub,
            cached=False,
            elapsed_sec=time.perf_counter() - t0,
        )
