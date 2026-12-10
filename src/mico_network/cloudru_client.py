"""Cloud.ru Foundation Models API client for embeddings with caching and budget guards."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
# Official Cloud.ru tariff with VAT for Qwen/Qwen3-Embedding-0.6B: 0.854 RUB per 1M input tokens
QWEN3_EMBEDDING_PRICE_PER_1M_RUB = 0.854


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


class CloudRuEmbeddingClient:
    """OpenAI-compatible HTTP client for Cloud.ru embeddings with cache & cost cap."""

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
        load_env_file()
        self.api_key = api_key or os.environ.get("CLOUDRU_API_KEY", "")
        self.base_url = (base_url or os.environ.get("CLOUDRU_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget_limit_rub = budget_limit_rub
        self.price_per_1m_rub = price_per_1m_rub
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self.usage_log_path = self.cache_dir / "usage_log.jsonl"

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError("CLOUDRU_API_KEY is not configured in environment or .env.")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def total_spent_rub(self) -> float:
        if not self.usage_log_path.is_file():
            return 0.0
        total = 0.0
        for line in self.usage_log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                total += float(json.loads(line).get("cost_rub", 0.0))
        return total

    def _request_json(self, path: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        method = "POST" if payload is not None else "GET"
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                body = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"Cloud.ru API HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * attempt)
                    continue
                raise RuntimeError(f"Cloud.ru API connection error: {exc}") from exc

        raise RuntimeError(f"Cloud.ru API failed after {self.max_retries} attempts: {last_err}")

    def check_model_available(self, model: str) -> bool:
        resp = self._request_json("/models")
        ids = {item.get("id") for item in resp.get("data", []) if isinstance(item, dict)}
        return model in ids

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

        spent_before = self.total_spent_rub()
        if spent_before >= self.budget_limit_rub:
            raise RuntimeError(
                f"Cloud.ru budget limit reached ({spent_before:.4f} >= {self.budget_limit_rub:.2f} RUB)."
            )

        all_vectors: list[list[float]] = []
        prompt_tokens_sum = 0
        total_tokens_sum = 0

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self._request_json(
                "/embeddings",
                payload={
                    "model": model,
                    "input": batch,
                    "encoding_format": "float",
                },
            )
            data_items = sorted(resp["data"], key=lambda x: int(x["index"]))
            all_vectors.extend(item["embedding"] for item in data_items)
            usage = resp.get("usage", {})
            prompt_tokens_sum += int(usage.get("prompt_tokens", 0))
            total_tokens_sum += int(usage.get("total_tokens", 0))

        raw_vectors = np.asarray(all_vectors, dtype=np.float32)
        cost_rub = (prompt_tokens_sum / 1_000_000.0) * self.price_per_1m_rub

        if spent_before + cost_rub > self.budget_limit_rub:
            raise RuntimeError(
                f"Cloud.ru budget limit exceeded after batch: {spent_before + cost_rub:.4f} RUB."
            )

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
        with self.usage_log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(meta, ensure_ascii=False) + "\n")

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
