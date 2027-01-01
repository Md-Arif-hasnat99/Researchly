from unittest.mock import patch

import pytest

from app.core.errors import log_gemini_rate_limit
from app.rag.embeddings.gemini import _with_retry


class QuotaError(RuntimeError):
    code = 429


@pytest.mark.parametrize(
    "operation",
    ["document_embedding", "query_embedding", "answer_generation", "answer_stream"],
)
def test_rate_limit_log_identifies_operation_and_model(caplog, operation):
    log_gemini_rate_limit(QuotaError("retry in 12s"), operation=operation, model="configured-model")
    assert f"operation={operation}" in caplog.text
    assert "model=configured-model" in caplog.text
    assert "retry_after_seconds=13" in caplog.text


def test_embedding_does_not_retry_quota_error():
    with patch("app.core.retry.time.sleep") as sleep:
        calls = []

        def fail():
            calls.append(1)
            raise QuotaError("retry in 30s")

        with pytest.raises(QuotaError):
            _with_retry(fail)
        assert len(calls) == 1
        sleep.assert_not_called()
