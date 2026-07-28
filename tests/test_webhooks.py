"""Приём вебхуков: подпись, повторы платформы, защита от переигрывания."""

import json
from datetime import datetime

import pytest

from vibekit import BadSignature, Replay, WebhookReceiver, legacy_secret, sign

SECRET = "whsec_test"


def payload(generation_id=5811, attempt=1, completed_at="2026-07-28T12:00:00+00:00"):
    return {
        "event": "generation.complete",
        "generation_id": generation_id,
        "task_id": f"task_{generation_id}",
        "type": "video",
        "status": "complete",
        "result_url": "https://provider.example/5811.mp4",
        "cost": 196.0,
        "attempt": attempt,
        "completed_at": completed_at,
    }


def delivery(body_dict, secret=SECRET):
    body = json.dumps(body_dict).encode("utf-8")
    return body, {
        "X-Vibe-Signature": sign(body, secret),
        "X-Vibe-Event": body_dict["event"],
        "X-Vibe-Generation": str(body_dict["generation_id"]),
    }


SENT_AT = datetime.fromisoformat("2026-07-28T12:00:00+00:00").timestamp()


def receiver(now=None):
    clock = now or (lambda: SENT_AT)
    return WebhookReceiver(secret=SECRET, now=clock)


def test_valid_webhook_is_accepted():
    body, headers = delivery(payload())
    event = receiver().handle(body, headers)

    assert event.name == "generation.complete"
    assert event.generation_id == 5811
    assert event.ok


def test_wrong_signature_is_rejected():
    body, headers = delivery(payload(), secret="не-тот-секрет")
    with pytest.raises(BadSignature):
        receiver().handle(body, headers)


def test_tampered_body_is_rejected():
    body, headers = delivery(payload())
    tampered = body.replace(b'"cost": 196.0', b'"cost": 1.0')

    with pytest.raises(BadSignature):
        receiver().handle(tampered, headers)


def test_header_case_does_not_matter():
    """Разные фреймворки отдают заголовки в разном регистре."""
    body, headers = delivery(payload())
    lowered = {k.lower(): v for k, v in headers.items()}

    assert receiver().handle(body, lowered).generation_id == 5811


def test_platform_retry_of_the_same_event_is_not_processed_twice():
    """Платформа сама шлёт до трёх раз с паузами 30с, 120с и 600с.

    Обработчик обязан быть идемпотентным, иначе клиент получит готовое
    видео трижды.
    """
    rec = receiver()
    body, headers = delivery(payload(attempt=1))
    rec.handle(body, headers)

    retry_body, retry_headers = delivery(payload(attempt=2))
    with pytest.raises(Replay):
        rec.handle(retry_body, retry_headers)


def test_different_generations_are_independent():
    rec = receiver()
    for gid in (1, 2, 3):
        body, headers = delivery(payload(generation_id=gid))
        assert rec.handle(body, headers).generation_id == gid


def test_old_capture_cannot_be_replayed_later():
    """Подпись считается только от тела и времени не содержит.

    Значит перехваченный вебхук валиден бессрочно. Здесь это закрыто
    окном свежести на приёме, но по-настоящему чинится на стороне
    платформы включением метки времени в подписываемую строку.
    """
    body, headers = delivery(payload(completed_at="2026-07-28T12:00:00+00:00"))

    # тот же самый байт-в-байт запрос, но пришёл через сутки
    a_day_later = receiver(now=lambda: SENT_AT + 86_400)

    with pytest.raises(Replay):
        a_day_later.handle(body, headers)


def test_window_is_wide_enough_for_the_third_legitimate_retry():
    """Паузы ретраев 30 + 120 + 600 секунд. Окно должно их пережить."""
    body, headers = delivery(payload())
    late = receiver(now=lambda: SENT_AT + 750)

    assert late.handle(body, headers).generation_id == 5811


def test_error_event_is_delivered_as_not_ok():
    data = payload()
    data |= {"event": "generation.error", "status": "error",
             "error_message": "провайдер отказал", "refunded": True}
    body, headers = delivery(data)

    event = receiver().handle(body, headers)

    assert not event.ok
    assert event.payload["refunded"] is True


def test_broken_json_is_rejected_after_signature_check():
    body = "{ это не json".encode("utf-8")
    headers = {"X-Vibe-Signature": sign(body, SECRET)}

    with pytest.raises(Exception) as caught:
        receiver().handle(body, headers)
    assert "JSON" in str(caught.value)


def test_legacy_secret_matches_the_documented_formula():
    """Для токенов до 2026-07-09 секрет это SHA256 от самого ключа."""
    import hashlib

    token = "oc_legacy_token"
    assert legacy_secret(token) == hashlib.sha256(token.encode()).hexdigest()


def test_seen_cache_does_not_grow_without_bound():
    rec = WebhookReceiver(secret=SECRET, remember=100, now=lambda: SENT_AT)
    for gid in range(300):
        body, headers = delivery(payload(generation_id=gid))
        rec.handle(body, headers)

    assert len(rec._seen) <= 100
