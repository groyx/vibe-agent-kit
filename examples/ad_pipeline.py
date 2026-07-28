"""Рекламный ролик из четырёх шагов, целиком на моке. Бесплатно.

Запуск:
    python examples/ad_pipeline.py

Показывает то, ради чего написан пакет:

1. Стоимость всего сценария считается до первого списания.
2. Сценарий, который не помещается в суточный лимит, не начинается вовсе,
   вместо того чтобы сгореть на середине.
3. Планировщик замечает, что несколько коротких озвучек выгоднее слить
   в один запрос, потому что тариф идёт за начатую тысячу символов.
4. Длинная озвучка отвечает другой формой, и Job это скрывает.

Чтобы прогнать против боевого API, замените transport на настоящий
и подставьте свой токен:

    client = VibeClient(os.environ["VIBE_TOKEN"])
"""

import asyncio

from vibekit import (
    MockPlatform,
    Planner,
    Step,
    Throttle,
    VibeClient,
    batching_savings,
    run_if_affordable,
    submit,
)


def scenario() -> list[Step]:
    return [
        Step("раскадровка", {"type": "image", "model": "z-image",
                             "prompt": "кадр: новостройка на закате"}),
        Step("озвучка", {"type": "voice", "model": "el-tts-turbo",
                         "prompt": "Ваш новый дом уже построен. " * 20,
                         "voice_id": "Anton"}),
        Step("видео", {"type": "video", "model": "veo3_fast",
                       "prompt": "пролёт камеры вдоль фасада"}),
        Step("музыка", {"type": "music", "model": "suno-v5",
                        "prompt": "спокойный фон, пианино"}),
    ]


def build(**kwargs):
    platform = MockPlatform(**kwargs)
    client = VibeClient(
        "demo-token",
        transport=platform.transport,
        throttle=Throttle(read_per_min=10**6, write_per_min=10**6),
    )

    async def sleep(seconds):
        platform.advance(seconds)

    return platform, client, sleep


async def demo_refuses_what_does_not_fit():
    print("=" * 64)
    print("1. Сценарий не помещается в суточный лимит")
    print("=" * 64)

    platform, client, sleep = build(daily_limit=150.0)
    plan, results = await run_if_affordable(client, scenario(), sleep=sleep)

    print(plan.explain())
    print()
    print(f"Запущено шагов: {len(results)}")
    print(f"Потрачено: {5000.0 - platform.balance:.0f}₽")
    print("Без предполётной проверки первые два шага были бы оплачены,")
    print("а ролика всё равно бы не было.")
    print()


async def demo_runs_when_it_fits():
    print("=" * 64)
    print("2. Тот же сценарий при достаточном лимите")
    print("=" * 64)

    platform, client, sleep = build(daily_limit=1000.0)
    plan, results = await run_if_affordable(
        client, scenario(), sleep=sleep, clock=lambda: platform.clock
    )

    print(plan.explain())
    print()
    for step, result in zip(plan.steps, results):
        print(f"  {step.name}: {result.status}, {result.cost:.0f}₽")
    print(f"\nИтого списано: {platform.daily_spent:.0f}₽")
    print()


async def demo_batching():
    print("=" * 64)
    print("3. Тариф за начатую тысячу символов")
    print("=" * 64)

    lines = ["Реплика диктора номер один."] * 12
    separate, together = batching_savings("el-tts-turbo", lines)

    print(f"12 отдельных коротких озвучек: {separate:.0f}₽")
    print(f"тот же текст одним запросом:   {together:.0f}₽")
    print(f"переплата на ровном месте:     {separate - together:.0f}₽")
    print()


async def demo_long_voiceover():
    print("=" * 64)
    print("4. Длинная озвучка отвечает другой формой")
    print("=" * 64)

    platform, client, sleep = build()
    job = await submit(
        client, type="voice", model="el-tts-turbo", prompt="Текст рекламы. " * 700
    )

    print(f"вид работы: {job.kind}")
    print(f"в ответе нет generation_id, есть voiceover_id: {job.raw.get('voiceover_id')}")
    print(f"чанков: {job.raw.get('chunks')}")

    def show(progress):
        if progress.fraction is not None:
            print(f"  прогресс: {progress.done}/{progress.total}")

    result = await job.wait(sleep=sleep, clock=lambda: platform.clock, on_progress=show)
    print(f"готово: {result.status}, {result.cost:.0f}₽")
    print("Снаружи обе формы ждутся одинаково.")
    print()


async def main():
    await demo_refuses_what_does_not_fit()
    await demo_runs_when_it_fits()
    await demo_batching()
    await demo_long_voiceover()
    print("Всё выше выполнено без единого обращения к боевому API.")


if __name__ == "__main__":
    asyncio.run(main())
