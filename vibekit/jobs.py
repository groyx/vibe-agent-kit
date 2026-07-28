"""Единая работа поверх двух разных форм ответа.

Обычная генерация возвращает `generation_id` и опрашивается по
`/generation/{id}/status`. Но если текст на озвучку длиннее 5000 символов,
платформа отвечает другой формой: `long_voiceover: true`, `voiceover_id`
и отдельный `status_url`.

Клиент, который жёстко читает `generation_id`, работает ровно до того дня,
когда текст перевалит за порог. Ломается это не на тестах, а в проде на
живом сценарии, потому что в тестах текст обычно короткий.

Job прячет расхождение: снаружи и то и другое ждётся одинаково.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .client import VibeClient
from .errors import ApiError

GENERATION = "generation"
LONG_VOICEOVER = "long_voiceover"


class JobFailed(Exception):
    """Генерация завершилась ошибкой на стороне платформы."""

    def __init__(self, message: str, *, refunded: bool = False, raw: dict | None = None):
        super().__init__(message)
        self.refunded = refunded
        self.raw = raw or {}


class JobTimeout(Exception):
    """Не дождались за отведённое время. Работа при этом могла продолжаться."""


# Опрос устроен по-разному, потому что времена генерации отличаются
# на два порядка. Изображение готово за полминуты, видео может делаться
# полчаса. Одинаковый интервал в 15 секунд для видео даёт 120 запросов
# на одну генерацию и в одиночку съедает лимит чтения.
@dataclass(frozen=True)
class PollProfile:
    first_delay: float
    """Сколько ждать до первого опроса: раньше этого готово не бывает."""

    interval: float
    """Базовый интервал между опросами."""

    max_interval: float
    """Потолок после нарастания."""

    timeout: float


PROFILES: dict[str, PollProfile] = {
    "image": PollProfile(first_delay=8.0, interval=5.0, max_interval=15.0, timeout=300.0),
    "text": PollProfile(first_delay=3.0, interval=3.0, max_interval=10.0, timeout=180.0),
    "voice": PollProfile(first_delay=5.0, interval=5.0, max_interval=20.0, timeout=900.0),
    "music": PollProfile(first_delay=15.0, interval=10.0, max_interval=30.0, timeout=900.0),
    "video": PollProfile(first_delay=60.0, interval=20.0, max_interval=60.0, timeout=2100.0),
}
DEFAULT_PROFILE = PollProfile(first_delay=10.0, interval=10.0, max_interval=30.0, timeout=1800.0)


@dataclass
class Progress:
    state: str
    done: int | None = None
    total: int | None = None
    elapsed: float = 0.0

    @property
    def fraction(self) -> float | None:
        if self.done is None or not self.total:
            return None
        return self.done / self.total


@dataclass
class Result:
    id: int
    kind: str
    status: str
    url: str | None = None
    urls: list[str] = field(default_factory=list)
    cost: float = 0.0
    duration: Any = None
    refunded: bool = False
    raw: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "complete"


@dataclass
class Job:
    client: VibeClient
    id: int
    kind: str
    type: str = ""
    cost: float = 0.0
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_response(cls, client: VibeClient, payload: dict, *, type: str = "") -> "Job":
        """Разбирает ответ /generate, какой бы формы он ни был."""
        if payload.get("long_voiceover"):
            return cls(
                client=client,
                id=int(payload["voiceover_id"]),
                kind=LONG_VOICEOVER,
                type="voice",
                cost=float(payload.get("cost", 0.0)),
                raw=payload,
            )
        return cls(
            client=client,
            id=int(payload["generation_id"]),
            kind=GENERATION,
            type=type or str(payload.get("type", "")),
            cost=float(payload.get("cost", 0.0)),
            raw=payload,
        )

    async def poll_once(self) -> dict:
        if self.kind == LONG_VOICEOVER:
            return await self.client.long_voiceover_status(self.id)
        return await self.client.status(self.id)

    async def wait(
        self,
        *,
        profile: PollProfile | None = None,
        on_progress: Callable[[Progress], None] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] | None = None,
    ) -> Result:
        profile = profile or PROFILES.get(self.type, DEFAULT_PROFILE)
        clock = clock or asyncio.get_event_loop().time

        started = clock()
        delay = profile.first_delay
        interval = profile.interval

        while True:
            await sleep(delay)
            payload = await self.poll_once()
            state = str(payload.get("status", "processing"))
            elapsed = clock() - started

            if on_progress is not None:
                on_progress(
                    Progress(
                        state=state,
                        done=payload.get("chunks_done"),
                        total=payload.get("chunks_total"),
                        elapsed=elapsed,
                    )
                )

            if state == "complete":
                return self._result(payload, state)

            if state == "error":
                raise JobFailed(
                    payload.get("error_message") or "генерация завершилась ошибкой",
                    refunded=bool(payload.get("refunded")),
                    raw=payload,
                )

            if elapsed >= profile.timeout:
                raise JobTimeout(
                    f"{self.kind} {self.id}: не завершилась за {profile.timeout:.0f}с "
                    f"(последний статус: {state})"
                )

            delay = interval
            interval = min(interval * 1.5, profile.max_interval)

    def _result(self, payload: dict, state: str) -> Result:
        urls = list(payload.get("result_urls") or [])
        # display_url подписан и живёт 7 дней, result_url ведёт к провайдеру
        # и протухает раньше. Для сохранения в свою базу предпочитаем первый.
        url = payload.get("display_url") or payload.get("result_url")
        if url and not urls:
            urls = [url]

        # длинная озвучка на финише отдаёт настоящий generation_id,
        # он отличается от voiceover_id, по которому шёл опрос
        final_id = payload.get("generation_id", self.id)

        return Result(
            id=int(final_id),
            kind=self.kind,
            status=state,
            url=url,
            urls=urls,
            cost=float(payload.get("cost", self.cost) or self.cost),
            duration=payload.get("duration"),
            refunded=bool(payload.get("refunded")),
            raw=payload,
        )


async def submit(client: VibeClient, **payload: Any) -> Job:
    """Запускает генерацию и возвращает работу, не дожидаясь результата."""
    response = await client.generate(**payload)
    return Job.from_response(client, response, type=str(payload.get("type", "")))


async def run(
    client: VibeClient,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] | None = None,
    **payload: Any,
) -> Result:
    """Запускает и дожидается. Удобно, когда параллелить нечего."""
    job = await submit(client, **payload)
    return await job.wait(sleep=sleep, clock=clock)


async def run_many(
    client: VibeClient,
    requests: list[dict],
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] | None = None,
) -> list[Result | Exception]:
    """Запускает пачку и ждёт все.

    Сначала отправляются все запросы, потом ожидание идёт параллельно.
    Троттлинг общий на клиенте, поэтому лимит чтения не выбивается даже
    когда работ много. Упавшая работа не роняет остальные: её исключение
    возвращается в общем списке.

    sleep и clock прокидываются наружу, иначе поверх мока с виртуальным
    временем ожидание уходит в реальный сон и тест висит.
    """
    jobs: list[Job | Exception] = []
    for request in requests:
        try:
            jobs.append(await submit(client, **request))
        except ApiError as exc:
            jobs.append(exc)

    async def settle(item: Job | Exception) -> Result | Exception:
        if isinstance(item, Exception):
            return item
        try:
            return await item.wait(sleep=sleep, clock=clock)
        except Exception as exc:
            return exc

    return list(await asyncio.gather(*(settle(j) for j in jobs)))
