"""Асинхронный клиент Agent API.

Транспорт инжектится, поэтому клиент одинаково работает поверх настоящего
HTTP и поверх встроенного мока. Из-за этого агента можно отлаживать, не
тратя рубли, а в прод уходит тот же код с заменой одной строки.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

from .errors import Action, ApiError, from_payload

BASE_URL = "https://lk.vibemarketolog.ru/api/agent"

# Документация: throttle по умолчанию 120 req/min на чтение.
# Держим свой потолок чуть ниже, чтобы не упираться в чужой счётчик.
READ_LIMIT_PER_MIN = 110
WRITE_LIMIT_PER_MIN = 28


class Response(Protocol):
    status: int
    body: dict


@dataclass
class HttpResponse:
    status: int
    body: dict


Transport = Callable[[str, str, dict | None, dict], Awaitable[HttpResponse]]
"""(method, url, json_body, headers) -> HttpResponse"""


async def urllib_transport(
    method: str, url: str, body: dict | None, headers: dict
) -> HttpResponse:
    def call() -> HttpResponse:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body else None
        request = urllib.request.Request(url, data=data, method=method)
        for key, value in headers.items():
            request.add_header(key, value)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read().decode("utf-8")
                return HttpResponse(response.status, json.loads(raw) if raw else {})
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                parsed = {"error": "internal_error", "message": raw[:500]}
            return HttpResponse(exc.code, parsed)

    return await asyncio.to_thread(call)


@dataclass
class Throttle:
    """Скользящее окно на минуту, раздельно для чтения и записи.

    Общий на все конкурентные задачи: десять параллельных генераций,
    которые опрашивают статус независимо, иначе сложатся и выбьют лимит.
    """

    read_per_min: int = READ_LIMIT_PER_MIN
    write_per_min: int = WRITE_LIMIT_PER_MIN
    now: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    _reads: list[float] = field(default_factory=list)
    _writes: list[float] = field(default_factory=list)

    async def acquire(self, write: bool) -> None:
        window = self._writes if write else self._reads
        limit = self.write_per_min if write else self.read_per_min

        while True:
            current = self.now()
            window[:] = [t for t in window if current - t < 60.0]
            if len(window) < limit:
                window.append(current)
                return
            await self.sleep(min(window) + 60.0 - current)


class VibeClient:
    def __init__(
        self,
        token: str,
        *,
        base_url: str = BASE_URL,
        transport: Transport | None = None,
        throttle: Throttle | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.token = token
        self.base_url = base_url.rstrip("/")
        self._transport = transport or urllib_transport
        self.throttle = throttle if throttle is not None else Throttle()
        self.max_retries = max_retries
        self._sleep = sleep
        self.spent: float = 0.0
        """Сколько рублей списано за время жизни клиента, по ответам платформы."""

    # ---------------------------------------------------------------- core

    async def request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> dict:
        write = method.upper() != "GET"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        if idempotency_key:
            headers["X-Idempotency-Key"] = idempotency_key

        url = f"{self.base_url}{path}"
        attempt = 0

        while True:
            await self.throttle.acquire(write=write)
            response = await self._transport(method.upper(), url, body, headers)

            # Различать два разных смысла status="error" важно.
            # Конверт ошибки API несёт код в поле `error`:
            #     {"status": "error", "error": "validation_failed", ...}
            # А упавшая генерация это штатный ответ 200 с текстом причины:
            #     {"status": "error", "error_message": "...", "refunded": true}
            # Если ориентироваться на status, второй случай превращается
            # в исключение, и вызывающий теряет и причину, и признак
            # возврата денег.
            is_api_error = response.status >= 400 or "error" in response.body

            if not is_api_error:
                cost = response.body.get("cost")
                if isinstance(cost, (int, float)):
                    self.spent += float(cost)
                return response.body

            error = from_payload(response.body, response.status)

            # Повторяем только то, что осмысленно повторять. Деньги, права
            # и битый запрос пробрасываем сразу: повтор их не чинит, а
            # съедает квоту и время агента.
            if error.action is not Action.RETRY or attempt >= self.max_retries:
                raise error

            delay = (error.retry_after or 5.0) * (2**attempt)
            await self._sleep(delay)
            attempt += 1

    # ------------------------------------------------------------- reading

    async def me(self) -> dict:
        return await self.request("GET", "/me")

    async def balance(self) -> float:
        payload = await self.request("GET", "/balance")
        return float(payload.get("balance", 0.0))

    async def prices(self) -> dict:
        return await self.request("GET", "/prices")

    async def capabilities(self) -> dict:
        return await self.request("GET", "/capabilities")

    async def health(self) -> dict:
        return await self.request("GET", "/health")

    async def generations(self) -> dict:
        return await self.request("GET", "/generations")

    async def voices(self, **filters: Any) -> dict:
        query = "&".join(f"{k}={v}" for k, v in filters.items() if v is not None)
        return await self.request("GET", f"/voices{'?' + query if query else ''}")

    async def status(self, generation_id: int) -> dict:
        return await self.request("GET", f"/generation/{generation_id}/status")

    async def long_voiceover_status(self, voiceover_id: int) -> dict:
        return await self.request("GET", f"/voiceover/long/{voiceover_id}")

    # ------------------------------------------------------------- writing

    async def estimate(self, **payload: Any) -> dict:
        """Смета без списания. Дешевле любой ошибки в проде."""
        return await self.request("POST", "/generate/estimate", payload)

    async def safety_check(self, **payload: Any) -> dict:
        return await self.request("POST", "/safety-check", payload)

    async def generate(
        self, *, strict: bool = True, idempotency_key: str | None = None, **payload: Any
    ) -> dict:
        """Запуск генерации.

        strict=True по умолчанию осознанно: платформа отклонит несовместимые
        поля до списания. Значение по умолчанию должно защищать деньги,
        а не прощать опечатки.

        Ключ идемпотентности проставляется сам, если не задан: сетевой
        таймаут на ответе не должен превращаться во вторую оплаченную
        генерацию при повторе.
        """
        key = idempotency_key or str(uuid.uuid4())
        return await self.request(
            "POST",
            "/generate",
            {**payload, "strict": strict, "idempotency_key": key},
            idempotency_key=key,
        )

    async def upload_media(self, url: str) -> dict:
        return await self.request("POST", "/upload-media", {"url": url})

    async def webhook_test(self, callback_url: str) -> dict:
        return await self.request("POST", "/webhook-test", {"callback_url": callback_url})

    async def set_webhook_url(self, url: str) -> dict:
        return await self.request("POST", "/webhook-url", {"url": url})

    async def inbox(self, wait: int = 20, limit: int = 10) -> dict:
        return await self.request("GET", f"/inbox?wait={wait}&limit={limit}")

    async def reply(self, message_id: int, text: str) -> dict:
        return await self.request("POST", f"/inbox/{message_id}/reply", {"reply": text})

    async def identify(self, **payload: Any) -> dict:
        """Представиться владельцу.

        Здесь же отключается авто-ответчик: платформа отвечает за агента,
        если он молчит около четырёх секунд, и берёт за это 10 рублей.
        Агент, который между сообщением и ответом ходит в инструменты,
        в четыре секунды не укладывается почти никогда.
        """
        return await self.request("POST", "/identify", payload)
