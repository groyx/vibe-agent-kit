"""Разбор и классификация ошибок.

Главное, что здесь проверяется: три состояния с одинаковым HTTP 429
получают разные решения. Клиент, который смотрит только на код ответа,
будет ретраить дневной лимит до полуночи.
"""

import pytest

from vibekit import Action, classify, from_payload


@pytest.mark.parametrize(
    "code,expected",
    [
        ("rate_limit_exceeded", Action.RETRY),
        ("already_running", Action.RETRY),
        ("key_cooling_down", Action.RETRY),
        ("daily_spend_limit_exceeded", Action.WAIT_FOR_RESET),
    ],
)
def test_four_different_meanings_behind_http_429(code, expected):
    assert classify(code, 429).action is expected


def test_only_one_of_the_429s_is_worth_retrying_forever():
    retryable = [
        c
        for c in ("rate_limit_exceeded", "already_running", "key_cooling_down",
                  "daily_spend_limit_exceeded")
        if classify(c, 429).action is Action.RETRY
    ]
    assert "daily_spend_limit_exceeded" not in retryable


@pytest.mark.parametrize(
    "code,expected",
    [
        ("validation_failed", Action.FIX_REQUEST),
        ("model_not_supported", Action.FIX_REQUEST),
        ("invalid_url", Action.FIX_REQUEST),
        # 422, но чинится повтором: чужой URL мог не отдаться разово
        ("media_validation_failed", Action.RETRY),
    ],
)
def test_not_every_422_is_the_same(code, expected):
    assert classify(code, 422).action is expected


@pytest.mark.parametrize(
    "code",
    ["missing_token", "invalid_token", "insufficient_scope", "ip_not_allowed",
     "insufficient_balance"],
)
def test_money_and_access_need_a_human(code):
    assert classify(code).action is Action.NEEDS_HUMAN


@pytest.mark.parametrize("code", ["generation_failed", "tool_failed", "ai_unavailable",
                                  "internal_error", "wordstat_upstream_unavailable"])
def test_upstream_failures_are_retryable(code):
    rule = classify(code)
    assert rule.action is Action.RETRY
    assert rule.retry_after and rule.retry_after > 0


def test_unknown_code_is_not_retried():
    """Незнакомый код скорее означает смену контракта, чем разовый сбой.

    Тихие повторы в такой ситуации тратят деньги и квоту, поэтому
    дефолт осознанно консервативный.
    """
    assert classify("totally_new_code").action is Action.FIX_REQUEST


def test_unknown_code_still_falls_back_to_status_when_it_is_known():
    assert classify("some_new_5xx", 503).action is Action.RETRY


def test_standard_error_payload_is_parsed():
    error = from_payload(
        {
            "status": "error",
            "error": "validation_failed",
            "message": "поле duration обязательно",
            "details": {"duration": ["required"]},
            "request_id": "uuid-1",
        },
        422,
    )
    assert error.code == "validation_failed"
    assert error.action is Action.FIX_REQUEST
    assert error.request_id == "uuid-1"
    assert error.details["duration"] == ["required"]
    assert not error.retryable


def test_strict_rejection_payload_has_a_different_shape_and_still_parses():
    """У ответа strict=true нет message, зато есть rejected и valid_params."""
    error = from_payload(
        {
            "error": "unknown_or_incompatible_params",
            "model": "veo3_fast",
            "rejected": ["image_input"],
            "hint": "поле не поддерживается",
            "valid_params": ["type", "model", "prompt"],
        },
        422,
    )
    assert error.action is Action.FIX_REQUEST
    assert error.details["rejected"] == ["image_input"]
    assert error.details["model"] == "veo3_fast"
    assert "image_input" in str(error) or "не поддерживается" in str(error)


def test_error_without_a_code_does_not_crash_the_parser():
    error = from_payload({}, 500)
    assert error.code == "internal_error"
    assert error.retryable
