"""Точечные пробы боевого API там, где сверка дала неоднозначный ответ.

Только чтение и dry-run, денег не тратит.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vibekit import ApiError, Throttle, VibeClient  # noqa: E402
from verify_live import _token_from_env_file  # noqa: E402


def show(title: str, payload) -> None:
    print(f"\n{'-' * 68}\n{title}\n{'-' * 68}")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str)[:2500])


async def main() -> None:
    token = os.environ.get("VIBE_TOKEN") or _token_from_env_file()
    client = VibeClient(token, throttle=Throttle())

    # 1. Что происходит с заведомо несуществующей моделью
    try:
        payload = await client.estimate(type="image", model="заведомо-нет-такой", prompt="x")
        show("1. estimate с несуществующей моделью (исключения НЕ было)", payload)
    except ApiError as exc:
        show("1. estimate с несуществующей моделью -> ApiError",
             {"code": exc.code, "status": exc.status, "message": exc.message})

    # 2. Смета длинной озвучки: есть ли предупреждение о смене формы ответа
    for n in (1, 900, 5200, 14920):
        try:
            payload = await client.estimate(
                type="voice", model="el-tts-turbo", prompt="а" * n
            )
            show(f"2. estimate озвучки, {n} символов", payload)
        except ApiError as exc:
            show(f"2. estimate озвучки, {n} символов -> ApiError",
                 {"code": exc.code, "message": exc.message})

    # 3. Настоящая структура capabilities для одной модели
    caps = await client.capabilities()
    if isinstance(caps, dict):
        show("3. capabilities: ключи верхнего уровня", list(caps)[:30])
        for key in ("models", "items", "data"):
            if isinstance(caps.get(key), (dict, list)):
                node = caps[key]
                sample = (list(node.items())[:1] if isinstance(node, dict) else node[:1])
                show(f"3b. capabilities['{key}'] — первый элемент", sample)
                break

    # 4. Настоящий прайс
    prices = await client.prices()
    show("4. prices: ключи верхнего уровня", list(prices)[:30] if isinstance(prices, dict) else prices)
    for key in ("models", "items", "data", "prices"):
        if isinstance(prices, dict) and isinstance(prices.get(key), (dict, list)):
            node = prices[key]
            sample = (dict(list(node.items())[:6]) if isinstance(node, dict) else node[:6])
            show(f"4b. prices['{key}'] — фрагмент", sample)
            break

    # 5. strict с полем, которого у модели точно нет
    for extra in ({"image_input": ["https://example.com/a.png"]},
                  {"совсем_левое_поле": 1}):
        try:
            payload = await client.generate(
                type="video", model="veo3_fast", prompt="проба", **extra
            )
            show(f"5. generate veo3_fast + {list(extra)} — ПРОШЛО (деньги списаны!)", payload)
        except ApiError as exc:
            show(f"5. generate veo3_fast + {list(extra)} -> ApiError",
                 {"code": exc.code, "status": exc.status,
                  "message": exc.message, "details": exc.details})

    # 6. Поля /me целиком
    show("6. /me", await client.me())

    # 7. Один голос целиком
    voices = await client.voices()
    items = voices.get("voices") or voices.get("items") or []
    show("7. первый голос из каталога", items[0] if items else voices)

    print(f"\nБаланс после проб: {await client.balance()}₽")


if __name__ == "__main__":
    asyncio.run(main())
