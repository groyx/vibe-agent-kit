"""Приём вебхуков: проверка подписи, защита от повтора, дедупликация.

Две вещи, которые легко упустить.

Первое. Платформа сама повторяет доставку три раза с паузами 30с, 120с
и 600с, и кладёт номер попытки в поле `attempt`. То есть одно и то же
событие штатно приходит несколько раз, и обработчик обязан быть
идемпотентным. Иначе агент трижды отправит клиенту готовое видео.

Второе. Подпись считается как HMAC-SHA256 от тела запроса, и в неё не
входит время. Значит перехваченный вебхук остаётся валидным навсегда:
его можно переиграть через месяц, и проверка подписи это пропустит.
Здесь это закрыто окном по времени приёма и памятью уже виденных
событий, но полноценно чинится только на стороне платформы, включением
метки времени в подписываемую строку. Предложение с конкретной схемой
лежит в FINDINGS.md.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from typing import Callable

SIGNATURE_HEADER = "X-Vibe-Signature"
EVENT_HEADER = "X-Vibe-Event"
TOKEN_HEADER = "X-Vibe-Token-Id"
GENERATION_HEADER = "X-Vibe-Generation"


class WebhookRejected(Exception):
    """Вебхук не принят. Обрабатывать его нельзя."""


class BadSignature(WebhookRejected):
    pass


class Replay(WebhookRejected):
    """Событие уже обрабатывалось. Не ошибка, но и не повод делать работу дважды."""


def sign(body: bytes, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify_signature(body: bytes, secret: str, signature: str) -> bool:
    """Сравнение постоянное по времени: обычное == утекает подпись по таймингу."""
    return hmac.compare_digest(sign(body, secret), signature or "")


def legacy_secret(api_token: str) -> str:
    """Для токенов, выпущенных до 2026-07-09, секрет это SHA256 от ключа."""
    return hashlib.sha256(api_token.encode("utf-8")).hexdigest()


@dataclass
class Event:
    name: str
    generation_id: int | None
    payload: dict
    attempt: int = 1

    @property
    def is_retry(self) -> bool:
        return self.attempt > 1

    @property
    def ok(self) -> bool:
        return self.payload.get("status") == "complete"


@dataclass
class WebhookReceiver:
    secret: str
    max_age: float = 900.0
    """Сколько секунд событие считается свежим после completed_at.

    Платформа повторяет до 600 секунд, поэтому окно должно быть заметно
    больше суммы пауз, иначе штатный третий ретрай будет отбракован.
    """

    remember: int = 10_000
    now: Callable[[], float] = time.time
    _seen: dict[str, float] = field(default_factory=dict)

    def handle(self, body: bytes, headers: dict) -> Event:
        """Проверяет и разбирает вебхук.

        Бросает BadSignature на неверной подписи и Replay на повторе.
        Вызывающий ловит Replay и просто отвечает 200: платформе нужно
        подтверждение, а работу второй раз делать нельзя.
        """
        signature = _header(headers, SIGNATURE_HEADER)
        if not verify_signature(body, self.secret, signature):
            raise BadSignature("подпись не совпала")

        payload = _parse(body)
        name = _header(headers, EVENT_HEADER) or str(payload.get("event", ""))
        generation_id = payload.get("generation_id")
        attempt = int(payload.get("attempt", 1) or 1)

        self._check_age(payload)

        key = self._key(name, payload)
        self._forget_old()
        if key in self._seen:
            raise Replay(f"событие {key} уже обработано")
        self._seen[key] = self.now()

        return Event(
            name=name,
            generation_id=int(generation_id) if generation_id is not None else None,
            payload=payload,
            attempt=attempt,
        )

    def _check_age(self, payload: dict) -> None:
        stamp = payload.get("completed_at") or payload.get("created_at")
        if not stamp:
            return
        moment = _parse_iso(str(stamp))
        if moment is None:
            return
        age = self.now() - moment
        if age > self.max_age:
            raise Replay(f"событие старше {self.max_age:.0f}с (возраст {age:.0f}с)")

    def _key(self, name: str, payload: dict) -> str:
        """Ключ без номера попытки: три ретрая одного события должны совпасть."""
        parts = [name, str(payload.get("generation_id") or payload.get("task_id") or "")]
        return "|".join(parts)

    def _forget_old(self) -> None:
        if len(self._seen) <= self.remember:
            return
        keep = sorted(self._seen.items(), key=lambda kv: kv[1])[-self.remember // 2 :]
        self._seen = dict(keep)


def _header(headers: dict, name: str) -> str:
    """Заголовки в разных фреймворках приходят в разном регистре."""
    lowered = {str(k).lower(): v for k, v in headers.items()}
    return str(lowered.get(name.lower(), "") or "")


def _parse(body: bytes) -> dict:
    import json

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WebhookRejected(f"тело не разобралось как JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise WebhookRejected("тело вебхука не является объектом")
    return payload


def _parse_iso(value: str) -> float | None:
    from datetime import datetime

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
