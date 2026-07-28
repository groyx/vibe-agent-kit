"""Клиент: троттлинг, повторы и границы между ними."""

import pytest

from vibekit import Action, ApiError, HttpResponse, MockPlatform, Throttle, VibeClient


def clocked():
    """Виртуальные часы и sleep, который их двигает."""
    now = [0.0]
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    return now, slept, sleep


def test_throttle_lets_requests_through_until_the_limit():
    now, slept, sleep = clocked()
    throttle = Throttle(read_per_min=3, now=lambda: now[0], sleep=sleep)

    import asyncio

    async def run():
        for _ in range(3):
            await throttle.acquire(write=False)

    asyncio.run(run())
    assert slept == []


@pytest.mark.asyncio
async def test_throttle_waits_when_the_minute_window_is_full():
    now, slept, sleep = clocked()
    throttle = Throttle(read_per_min=3, now=lambda: now[0], sleep=sleep)

    for _ in range(4):
        await throttle.acquire(write=False)

    assert len(slept) == 1
    assert slept[0] == pytest.approx(60.0)


@pytest.mark.asyncio
async def test_read_and_write_budgets_are_separate():
    """Документация даёт разные потолки на чтение и запись.

    Общий счётчик на оба вида означал бы, что опрос статусов съедает
    возможность запускать генерации.
    """
    now, slept, sleep = clocked()
    throttle = Throttle(read_per_min=2, write_per_min=2, now=lambda: now[0], sleep=sleep)

    await throttle.acquire(write=False)
    await throttle.acquire(write=False)
    await throttle.acquire(write=True)
    await throttle.acquire(write=True)

    assert slept == [], "запись не должна упираться в исчерпанное чтение"


@pytest.mark.asyncio
async def test_client_retries_a_transient_failure():
    platform = MockPlatform()
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)

    client = VibeClient(
        "t",
        transport=platform.transport,
        sleep=sleep,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )
    platform.fail_next("ai_unavailable", times=2)

    result = await client.generate(type="image", model="z-image", prompt="кот")

    assert result["generation_id"]
    assert len(slept) == 2, "две неудачи, две паузы"
    assert slept[1] > slept[0], "пауза должна расти"


@pytest.mark.asyncio
async def test_client_does_not_retry_the_daily_limit():
    """Ключевая развилка.

    daily_spend_limit_exceeded приходит с тем же HTTP 429, что и
    обычный троттлинг. Повторять его бессмысленно до завтра, поэтому
    ошибка пробрасывается сразу, без единой паузы.
    """
    platform = MockPlatform()
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)

    client = VibeClient(
        "t",
        transport=platform.transport,
        sleep=sleep,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )
    platform.fail_next("daily_spend_limit_exceeded", times=5)

    with pytest.raises(ApiError) as caught:
        await client.generate(type="image", model="z-image", prompt="кот")

    assert caught.value.action is Action.WAIT_FOR_RESET
    assert slept == [], "ни одной попытки повтора"


@pytest.mark.asyncio
async def test_client_does_not_retry_a_broken_request():
    platform = MockPlatform()
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)

    client = VibeClient(
        "t",
        transport=platform.transport,
        sleep=sleep,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )

    with pytest.raises(ApiError):
        await client.generate(type="image", model="нет-такой", prompt="кот")

    assert slept == []


@pytest.mark.asyncio
async def test_client_gives_up_after_max_retries():
    platform = MockPlatform()

    async def sleep(_seconds):
        return None

    client = VibeClient(
        "t",
        transport=platform.transport,
        sleep=sleep,
        max_retries=2,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )
    platform.fail_next("internal_error", times=10)

    with pytest.raises(ApiError) as caught:
        await client.balance()

    assert caught.value.code == "internal_error"


@pytest.mark.asyncio
async def test_missing_token_is_reported_not_retried():
    platform = MockPlatform()

    async def transport(method, url, body, headers):
        return await platform.transport(method, url, body, {})

    client = VibeClient(
        "t", transport=transport, throttle=Throttle(read_per_min=10**6)
    )

    with pytest.raises(ApiError) as caught:
        await client.balance()

    assert caught.value.code == "missing_token"
    assert caught.value.action is Action.NEEDS_HUMAN


@pytest.mark.asyncio
async def test_spent_tracks_what_the_platform_charged():
    platform = MockPlatform()
    client = VibeClient(
        "t",
        transport=platform.transport,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )

    await client.generate(type="image", model="z-image", prompt="раз")
    await client.generate(type="image", model="nano-banana-pro-2k", prompt="два")

    assert client.spent == pytest.approx(1.2 + 16.5)


@pytest.mark.asyncio
async def test_generate_defaults_to_strict():
    """Значение по умолчанию должно защищать деньги, а не прощать опечатки."""
    platform = MockPlatform()
    client = VibeClient(
        "t",
        transport=platform.transport,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )

    with pytest.raises(ApiError) as caught:
        await client.generate(
            type="video", model="veo3_fast", prompt="ролик", image_input="x.png"
        )

    assert caught.value.code == "unknown_or_incompatible_params"
    assert platform.balance == 5000.0


@pytest.mark.asyncio
async def test_generate_sets_an_idempotency_key_even_when_caller_forgets():
    platform = MockPlatform()
    seen = {}

    async def transport(method, url, body, headers):
        seen.update(headers)
        return await platform.transport(method, url, body, headers)

    client = VibeClient(
        "t",
        transport=transport,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )
    await client.generate(type="image", model="z-image", prompt="кот")

    assert seen.get("X-Idempotency-Key"), "ключ должен проставляться сам"


@pytest.mark.asyncio
async def test_generation_error_is_a_normal_response_not_an_exception():
    """У платформы status="error" значит две разные вещи.

    Конверт ошибки API несёт код в поле error. Упавшая генерация это
    штатный ответ с error_message и признаком возврата денег, и терять
    его в исключении нельзя.
    """
    calls = []

    async def transport(method, url, body, headers):
        calls.append(url)
        return HttpResponse(
            200,
            {
                "status": "error",
                "generation_id": 1,
                "error_message": "провайдер отказал",
                "refunded": True,
            },
        )

    client = VibeClient(
        "t", transport=transport, throttle=Throttle(read_per_min=10**6)
    )
    payload = await client.status(1)

    assert payload["refunded"] is True
    assert payload["error_message"] == "провайдер отказал"
