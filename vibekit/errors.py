"""Классификация ошибок Agent API.

Главная причина, по которой этот модуль существует: три разных состояния
приходят с одним и тем же HTTP 429.

    rate_limit_exceeded         слишком часто     -> ждать секунды, повторить
    already_running             инструмент занят  -> ждать секунды, повторить
    key_cooling_down            ключ на паузе     -> ждать, повторить
    daily_spend_limit_exceeded  деньги на сегодня -> повтор бесполезен до завтра

Клиент, который ретраит любой 429 с экспоненциальным backoff, в четвёртом
случае будет долбиться в стену до полуночи, жечь квоту чтения и держать
агента в работе. Решение принимается по строке `error`, а не по коду ответа.

То же самое с 422: `validation_failed` чинится только правкой запроса,
а `media_validation_failed` означает, что внешний URL временно не отдался,
и вот это повторить как раз имеет смысл.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    """Что клиенту делать с ошибкой."""

    RETRY = "retry"
    """Временно. Повторить с задержкой."""

    FIX_REQUEST = "fix_request"
    """Запрос неверен. Повтор без изменений бессмыслен."""

    NEEDS_HUMAN = "needs_human"
    """Нужно вмешательство: деньги, права, доступы. Агент сам не починит."""

    WAIT_FOR_RESET = "wait_for_reset"
    """Исчерпан суточный лимит. Повторять сегодня бесполезно."""


@dataclass(frozen=True)
class Rule:
    action: Action
    """Что делать."""

    retry_after: float | None = None
    """Разумная пауза в секундах, если повтор имеет смысл."""

    note: str = ""


# Ключ -> правило. Источник: раздел "Коды ошибок" документации Agent API.
RULES: dict[str, Rule] = {
    # --- аутентификация и права: агент не починит сам ---
    "missing_token": Rule(Action.NEEDS_HUMAN, note="заголовок Authorization не передан"),
    "invalid_token": Rule(Action.NEEDS_HUMAN, note="ключ недействителен или отозван"),
    "insufficient_scope": Rule(Action.NEEDS_HUMAN, note="у токена нет нужного права"),
    "ip_not_allowed": Rule(Action.NEEDS_HUMAN, note="адрес не в белом списке токена"),
    # --- деньги ---
    "insufficient_balance": Rule(Action.NEEDS_HUMAN, note="не хватает рублей на балансе"),
    "daily_spend_limit_exceeded": Rule(
        Action.WAIT_FOR_RESET, note="суточный лимит трат исчерпан"
    ),
    # --- частота и занятость: ждать и повторять ---
    "rate_limit_exceeded": Rule(Action.RETRY, retry_after=5.0),
    "already_running": Rule(Action.RETRY, retry_after=3.0, note="инструмент уже занят"),
    "key_cooling_down": Rule(Action.RETRY, retry_after=30.0, note="ключ на паузе"),
    # --- запрос: чинится только правкой ---
    "validation_failed": Rule(Action.FIX_REQUEST, note="поля не прошли проверку"),
    "unknown_or_incompatible_params": Rule(
        Action.FIX_REQUEST, note="ответ strict=true, поля несовместимы с моделью"
    ),
    "model_not_supported": Rule(Action.FIX_REQUEST),
    "invalid_url": Rule(Action.FIX_REQUEST, note="ссылка внутренняя или недоступная"),
    "unsupported_media_type": Rule(Action.FIX_REQUEST),
    "file_too_large": Rule(Action.FIX_REQUEST),
    "method_not_allowed": Rule(Action.FIX_REQUEST),
    "session_expired": Rule(Action.FIX_REQUEST, note="запрос ушёл не на тот эндпоинт"),
    "not_found": Rule(Action.FIX_REQUEST),
    # media_validation_failed отличается от остальных 422: чужой URL мог
    # не отдаться разово, и это как раз повторяемо
    "media_validation_failed": Rule(
        Action.RETRY, retry_after=5.0, note="внешний media URL не открылся"
    ),
    # --- временные отказы на стороне платформы и провайдеров ---
    "generation_failed": Rule(Action.RETRY, retry_after=10.0),
    "tool_failed": Rule(Action.RETRY, retry_after=10.0),
    "ai_unavailable": Rule(Action.RETRY, retry_after=20.0, note="модель недоступна"),
    "wordstat_upstream_unavailable": Rule(Action.RETRY, retry_after=30.0),
    "internal_error": Rule(Action.RETRY, retry_after=10.0),
}

_BY_STATUS_FALLBACK: dict[int, Rule] = {
    401: Rule(Action.NEEDS_HUMAN),
    402: Rule(Action.NEEDS_HUMAN),
    403: Rule(Action.NEEDS_HUMAN),
    404: Rule(Action.FIX_REQUEST),
    405: Rule(Action.FIX_REQUEST),
    413: Rule(Action.FIX_REQUEST),
    415: Rule(Action.FIX_REQUEST),
    419: Rule(Action.FIX_REQUEST),
    422: Rule(Action.FIX_REQUEST),
    429: Rule(Action.RETRY, retry_after=10.0),
    500: Rule(Action.RETRY, retry_after=10.0),
    502: Rule(Action.RETRY, retry_after=10.0),
    503: Rule(Action.RETRY, retry_after=30.0),
}

# Осознанно консервативный дефолт: незнакомую ошибку не повторяем.
# Неизвестный код с большей вероятностью означает изменение контракта,
# чем разовый сбой, а тихие повторы тратят деньги и квоту.
_UNKNOWN = Rule(Action.FIX_REQUEST, note="код ошибки не описан в справочнике")


@dataclass
class ApiError(Exception):
    """Ошибка Agent API с уже принятым решением, что с ней делать."""

    code: str
    message: str = ""
    status: int | None = None
    request_id: str | None = None
    details: dict = field(default_factory=dict)
    rule: Rule = _UNKNOWN

    def __post_init__(self) -> None:
        super().__init__(self.message or self.code)

    @property
    def action(self) -> Action:
        return self.rule.action

    @property
    def retryable(self) -> bool:
        return self.rule.action is Action.RETRY

    @property
    def retry_after(self) -> float | None:
        return self.rule.retry_after

    def __str__(self) -> str:
        parts = [f"{self.code}"]
        if self.status:
            parts.append(f"HTTP {self.status}")
        parts.append(self.rule.action.value)
        head = " / ".join(parts)
        tail = self.message or self.rule.note
        return f"[{head}] {tail}" if tail else f"[{head}]"


def classify(code: str, status: int | None = None) -> Rule:
    rule = RULES.get(code)
    if rule is not None:
        return rule
    if status is not None and status in _BY_STATUS_FALLBACK:
        return _BY_STATUS_FALLBACK[status]
    return _UNKNOWN


def from_payload(payload: dict, status: int | None = None) -> ApiError:
    """Собирает ApiError из тела ответа платформы.

    Единый формат ошибки описан в документации так:
        {"status": "error", "error": "...", "message": "...",
         "details": {...}, "request_id": "uuid"}

    Ответ strict=true устроен иначе: там нет поля message, зато есть
    rejected, hint и valid_params. Оба варианта сводятся к одному типу.
    """
    code = str(payload.get("error") or "internal_error")

    message = payload.get("message") or payload.get("hint") or ""
    details = dict(payload.get("details") or {})

    for key in ("rejected", "valid_params", "model"):
        if key in payload:
            details[key] = payload[key]

    if not message and "rejected" in payload:
        rejected = ", ".join(map(str, payload["rejected"]))
        message = f"модель отклонила поля: {rejected}"

    return ApiError(
        code=code,
        message=message,
        status=status,
        request_id=payload.get("request_id"),
        details=details,
        rule=classify(code, status),
    )
