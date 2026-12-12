"""Cloud.ru GigaChat. Count every transmission, including model checks."""

import json
import uuid

from mico_network.cloudru_chat import CloudRuChatClient
from mico_network.cloudru_client import BudgetExceeded, UsageLedger

MODEL = "GigaChat/GigaChat-4-708B-A41"
LIMIT = 300


class AttemptLedger(UsageLedger):
    attempt_limit: int | None = None

    def reserve(self, maximum, **fields):
        with self._locked() as (fp, spent):
            self._check(spent, maximum)
            fp.seek(0)
            limit = LIMIT if self.attempt_limit is None else self.attempt_limit
            if sum(json.loads(line)["state"] == "reserved" for line in fp) >= limit:
                raise BudgetExceeded("GigaChat attempt limit reached")
            request_id = uuid.uuid4().hex
            self._append(fp, dict(fields, request_id=request_id, state="reserved", cost_rub=maximum))
            return request_id


class GigaChatClient(CloudRuChatClient):
    model = MODEL

    def __init__(self, cache_dir, log):
        super().__init__(cache_dir, 0)
        self.ledger = AttemptLedger(log, 0)
        self.verified = False

    def verify_tariff(self):
        self.verified = False
        fields = dict(model=MODEL, tag="GET /models")
        response, rid = self._request_json("/models", reserve=lambda: self.ledger.reserve(0, **fields))
        self.ledger.settle(rid, 0, **fields)
        item, = [item for item in response["data"] if item.get("id") == MODEL]
        meta = item["metadata"]
        for key in ("prompt_tokens_cost", "generated_tokens_cost"):
            if type(meta.get(key)) not in (int, float) or meta[key] != 0:
                raise BudgetExceeded("No confirmed zero tariff for GigaChat")
        self.verified = True
        return item

    def token_cost(self, prompt, completion):
        if not self.verified:
            raise BudgetExceeded("Check GigaChat tariff first")
        return 0
