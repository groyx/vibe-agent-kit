"""Жизненный цикл генерации на моке платформы, включая длинную озвучку."""

import pytest

from vibekit import (
    LONG_VOICEOVER,
    ApiError,
    Job,
    JobFailed,
    JobTimeout,
    MockPlatform,
    Progress,
    Throttle,
    VibeClient,
    run_many,
    submit,
)


def build(**kwargs):
    platform = MockPlatform(**kwargs)
    client = VibeClient(
        "test-token",
        transport=platform.transport,
        sleep=_no_sleep,
        # троттл проверяется отдельно; здесь он не должен усыплять тесты
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )
    return platform, client


async def _no_sleep(_seconds):
    return None


def virtual(platform: MockPlatform):
    """sleep и часы, привязанные к виртуальному времени мока.

    Получасовая генерация видео проверяется мгновенно, потому что
    ожидание двигает часы платформы, а не реальные.
    """

    async def sleep(seconds):
        platform.advance(seconds)

    return sleep, lambda: platform.clock


@pytest.mark.asyncio
async def test_image_generation_runs_to_completion():
    platform, client = build()
    sleep, clock = virtual(platform)

    job = await submit(client, type="image", model="z-image", prompt="кот в шляпе")
    result = await job.wait(sleep=sleep, clock=clock)

    assert result.ok
    assert result.cost == 1.2
    assert result.url.startswith("https://lk.vibemarketolog.ru/files/generation/")


@pytest.mark.asyncio
async def test_long_voiceover_returns_a_different_shape_and_still_just_works():
    """Больше 5000 знаков: вместо generation_id приходит voiceover_id.

    Клиент, который жёстко читает generation_id, ломается ровно здесь,
    и только в проде, потому что в тестах текст обычно короткий.
    """
    platform, client = build()
    sleep, clock = virtual(platform)

    job = await submit(
        client, type="voice", model="el-tts-turbo", prompt="а" * 14_920
    )

    assert job.kind == LONG_VOICEOVER
    assert job.raw["chunks"] == 4
    assert job.raw["voiceover_id"] == job.id

    seen: list[Progress] = []
    result = await job.wait(sleep=sleep, clock=clock, on_progress=seen.append)

    assert result.ok
    # на финише платформа отдаёт настоящий generation_id, он же и в результате
    assert result.id == job.id
    assert any(p.total == 4 for p in seen), "прогресс по чанкам должен быть виден"


@pytest.mark.asyncio
async def test_short_voiceover_stays_on_the_normal_path():
    platform, client = build()
    sleep, clock = virtual(platform)

    job = await submit(client, type="voice", model="el-tts-turbo", prompt="привет")

    assert job.kind == "generation"
    result = await job.wait(sleep=sleep, clock=clock)
    assert result.ok


@pytest.mark.asyncio
async def test_video_is_not_polled_before_it_could_possibly_be_ready():
    """Видео делается сотни секунд, опрашивать его через 5 секунд бессмысленно.

    Профиль опроса для видео начинается с минуты и растёт, иначе одна
    генерация в одиночку съедает лимит чтения.
    """
    platform, client = build()
    sleep, clock = virtual(platform)

    job = await submit(client, type="video", model="veo3_fast", prompt="реклама")
    await job.wait(sleep=sleep, clock=clock)

    polls = [c for c in platform.calls if c[0] == "GET" and "status" in c[1]]
    assert len(polls) < 12, f"слишком частый опрос: {len(polls)} запросов"


@pytest.mark.asyncio
async def test_failed_generation_raises_with_refund_flag():
    platform, client = build()
    sleep, clock = virtual(platform)

    job = await submit(client, type="image", model="z-image", prompt="что-то")
    platform.fail_generation(job.id, "провайдер отказал")

    with pytest.raises(JobFailed) as caught:
        await job.wait(sleep=sleep, clock=clock)

    assert caught.value.refunded


@pytest.mark.asyncio
async def test_timeout_is_reported_not_hung_forever():
    platform, client = build()

    async def frozen_sleep(_seconds):
        return None  # часы не двигаются, генерация никогда не готова

    job = await submit(client, type="image", model="z-image", prompt="что-то")
    clock = iter(range(0, 10_000, 30))

    with pytest.raises(JobTimeout):
        await job.wait(sleep=frozen_sleep, clock=lambda: next(clock))


@pytest.mark.asyncio
async def test_batch_keeps_going_when_one_item_fails():
    platform, client = build()
    sleep, clock = virtual(platform)

    jobs = []
    for prompt in ("первый", "второй", "третий"):
        jobs.append(await submit(client, type="image", model="z-image", prompt=prompt))
    platform.fail_generation(jobs[1].id)

    results = []
    for job in jobs:
        try:
            results.append(await job.wait(sleep=sleep, clock=clock))
        except JobFailed as exc:
            results.append(exc)

    assert results[0].ok and results[2].ok
    assert isinstance(results[1], JobFailed)


@pytest.mark.asyncio
async def test_unknown_model_is_reported_before_anything_is_spent():
    platform, client = build()
    balance_before = platform.balance

    with pytest.raises(ApiError) as caught:
        await submit(client, type="image", model="не-существует", prompt="что-то")

    assert caught.value.code == "model_not_supported"
    assert platform.balance == balance_before


@pytest.mark.asyncio
async def test_strict_rejects_incompatible_field_before_charging():
    platform, client = build()
    balance_before = platform.balance

    with pytest.raises(ApiError) as caught:
        await submit(
            client, type="video", model="veo3_fast", prompt="ролик", image_input="x.png"
        )

    assert caught.value.code == "unknown_or_incompatible_params"
    assert caught.value.details["rejected"] == ["image_input"]
    assert platform.balance == balance_before, "strict должен спасти деньги"


@pytest.mark.asyncio
async def test_repeated_request_with_same_idempotency_key_charges_once():
    """Сетевой таймаут на ответе не должен превращаться во вторую оплату."""
    platform, client = build()

    first = await client.generate(
        type="image", model="z-image", prompt="кот", idempotency_key="key-1"
    )
    balance_after_first = platform.balance
    second = await client.generate(
        type="image", model="z-image", prompt="кот", idempotency_key="key-1"
    )

    assert first["generation_id"] == second["generation_id"]
    assert platform.balance == balance_after_first


@pytest.mark.asyncio
async def test_same_key_with_different_body_is_a_conflict():
    platform, client = build()

    await client.generate(type="image", model="z-image", prompt="кот", idempotency_key="k")
    with pytest.raises(ApiError) as caught:
        await client.generate(
            type="image", model="z-image", prompt="собака", idempotency_key="k"
        )

    assert caught.value.code == "idempotency_key_conflict"


@pytest.mark.asyncio
async def test_run_many_returns_failures_inline_instead_of_exploding():
    platform, client = build()
    sleep, _ = virtual(platform)

    # деньги кончатся на третьей позиции: z-image стоит 1.2₽
    platform.balance = 2.5

    results = await run_many(
        client,
        [
            {"type": "image", "model": "z-image", "prompt": "раз"},
            {"type": "image", "model": "z-image", "prompt": "два"},
            {"type": "image", "model": "z-image", "prompt": "три"},
        ],
        sleep=sleep,
        clock=lambda: platform.clock,
    )

    assert isinstance(results[2], ApiError)
    assert results[2].code == "insufficient_balance"
