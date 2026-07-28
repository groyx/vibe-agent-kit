"""Предполётная смета: не начинать то, что не доедет до конца."""

import pytest

from vibekit import (
    MockPlatform,
    Planner,
    Step,
    Throttle,
    VibeClient,
    batching_savings,
    run_if_affordable,
    tts_cost,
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


def virtual(platform):
    async def sleep(seconds):
        platform.advance(seconds)

    return sleep, lambda: platform.clock


def ad_scenario():
    return [
        Step("сценарий", {"type": "text", "model": "z-image", "prompt": "текст ролика"}),
        Step("озвучка", {"type": "voice", "model": "el-tts-turbo", "prompt": "а" * 900}),
        Step("видео", {"type": "video", "model": "veo3_fast", "prompt": "видеоряд"}),
        Step("музыка", {"type": "music", "model": "suno-v5", "prompt": "фон"}),
    ]


@pytest.mark.parametrize(
    "text_len,expected",
    [
        (1, 8),        # начатая тысяча тарифицируется целиком
        (999, 8),
        (1000, 8),
        (1001, 16),    # 1001 символ это уже две тысячи
        (4800, 40),
    ],
)
def test_tts_is_charged_per_started_thousand(text_len, expected):
    """Ставка замерена на боевом API: 900 знаков 8₽, 1001 знак 16₽.

    Публикуемые цифры другие: /prices отдаёт 29, а описание модели
    в /capabilities говорит про 6₽ за блок.
    """
    assert tts_cost("el-tts-turbo", "а" * text_len) == expected


def test_ten_short_lines_cost_ten_times_more_than_one_batched_call():
    """Разница не из выбора модели, а из округления вверх на каждом вызове."""
    lines = ["короткая реплика"] * 10
    separate, together = batching_savings("el-tts-turbo", lines)

    assert separate == 80
    assert together == 8


@pytest.mark.asyncio
async def test_planner_sums_the_whole_scenario_without_spending():
    platform, client = build()
    balance_before = platform.balance

    plan = await Planner(client).estimate(ad_scenario())

    assert plan.total == pytest.approx(1.2 + 8 + 120 + 89)
    assert platform.balance == balance_before, "смета не должна списывать"
    assert all(s.estimated_by == "платформа" for s in plan.steps)


@pytest.mark.asyncio
async def test_scenario_that_does_not_fit_the_daily_limit_is_refused_whole():
    """Суть модуля.

    Без предполётной проверки агент потратил бы деньги на первые шаги
    и упёрся в лимит на середине: результата нет, деньги списаны,
    повторить сегодня нельзя.
    """
    platform, client = build(daily_limit=100.0)

    plan, results = await run_if_affordable(client, ad_scenario())

    assert not plan.ok
    assert results == []
    assert platform.balance == 5000.0, "не потрачено ни рубля"
    assert platform.daily_spent == 0.0
    assert "суточного лимита" in plan.reason()


@pytest.mark.asyncio
async def test_shortfall_says_exactly_how_much_is_missing():
    platform, client = build(balance=100.0)

    plan = await Planner(client).estimate(ad_scenario())

    assert plan.shortfall() == pytest.approx(plan.total - 100.0)
    assert "не хватает баланса" in plan.reason()


@pytest.mark.asyncio
async def test_affordable_scenario_runs_every_step():
    platform, client = build(daily_limit=1000.0)
    sleep, clock = virtual(platform)

    plan, results = await run_if_affordable(
        client, ad_scenario(), sleep=sleep, clock=clock
    )

    assert plan.ok
    assert len(results) == 4
    assert all(r.ok for r in results)
    assert platform.daily_spent == plan.total


@pytest.mark.asyncio
async def test_planner_warns_about_unbatched_voiceovers():
    platform, client = build()
    steps = [
        Step(f"реплика {i}", {"type": "voice", "model": "el-tts-turbo", "prompt": "коротко"})
        for i in range(5)
    ]

    plan = await Planner(client).estimate(steps)

    assert any("одним запросом" in w for w in plan.warnings)


@pytest.mark.asyncio
async def test_unpriceable_step_is_flagged_not_silently_zeroed():
    """Ноль вместо неизвестной цены это худший вариант: смета сойдётся,
    а деньги кончатся на середине."""
    platform, client = build()
    steps = [Step("странный", {"type": "image", "model": "нет-такой", "prompt": "x"})]

    plan = await Planner(client).estimate(steps)

    assert plan.steps[0].cost is None
    # боевая смета на несуществующую модель отвечает 200 с valid=false
    # и текстовым предупреждением, а не ошибкой
    assert any("Unknown model" in w or "NOT available" in w for w in plan.warnings)

    _, results = await run_if_affordable(client, steps)
    assert results == [], "сценарий с неизвестной ценой не запускается"


@pytest.mark.asyncio
async def test_daily_left_is_taken_from_me_endpoint():
    platform, client = build(daily_limit=500.0, daily_spent=430.0)

    plan = await Planner(client).estimate(
        [Step("видео", {"type": "video", "model": "veo3_fast", "prompt": "ролик"})]
    )

    assert plan.daily_left == 70.0
    assert plan.fits_balance
    assert not plan.fits_daily, "120₽ не помещаются в остаток 70₽"


@pytest.mark.asyncio
async def test_explain_is_readable():
    platform, client = build()
    plan = await Planner(client).estimate(ad_scenario())

    text = plan.explain()
    assert "Сценарий из 4 шагов" in text
    assert "Баланс:" in text
