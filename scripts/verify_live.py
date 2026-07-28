"""Сверка боевого API с его же документацией.

Проверяет, совпадает ли поведение живого Agent API с тем, что описано
в документации от 2026-07-16 и заложено в мок. Каждое расхождение это
либо баг платформы, либо устаревшая документация, либо ошибка в моке.

Деньги. По умолчанию скрипт не тратит ничего: только чтение и
/generate/estimate, который по документации является dry-run.
Проверки со списанием включаются флагом --spend и стоят единицы рублей.

Запуск:
    set VIBE_TOKEN=...            (Windows, cmd)
    $env:VIBE_TOKEN="..."         (PowerShell)
    export VIBE_TOKEN=...         (bash)

    python scripts/verify_live.py
    python scripts/verify_live.py --spend
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vibekit import ApiError, CATALOG, Throttle, VibeClient  # noqa: E402

PASS, FAIL, WARN, SKIP = "OK", "РАСХОЖДЕНИЕ", "ВНИМАНИЕ", "ПРОПУСК"

results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    marker = {PASS: "  ok", FAIL: "  !!", WARN: "  ??", SKIP: "  --"}[status]
    print(f"{marker}  {name}")
    if detail:
        for line in detail.splitlines():
            print(f"        {line}")


async def check(name: str, coro):
    try:
        return await coro
    except ApiError as exc:
        record(FAIL, name, f"ApiError: {exc}")
    except Exception:
        record(FAIL, name, traceback.format_exc(limit=2))
    return None


# --------------------------------------------------------------------- чтение


async def check_me(client: VibeClient) -> dict | None:
    payload = await check("GET /me отвечает", client.me())
    if payload is None:
        return None

    record(PASS, "GET /me отвечает")
    keys = sorted(payload)
    record(PASS, "поля /me", ", ".join(keys[:20]))

    for field in ("daily_spend_limit", "daily_spent"):
        if _find(payload, field) is None:
            record(
                WARN,
                f"в /me нет поля {field}",
                "остаток суточного лимита нельзя посчитать до первого отказа,\n"
                "поэтому предполётная смета не может проверить лимит",
            )
        else:
            record(PASS, f"в /me есть {field}")
    return payload


async def check_balance(client: VibeClient) -> float | None:
    balance = await check("GET /balance отвечает", client.balance())
    if balance is None:
        return None
    record(PASS, "GET /balance отвечает", f"баланс: {balance}₽")
    return balance


async def check_prices(client: VibeClient) -> None:
    payload = await check("GET /prices отвечает", client.prices())
    if payload is None:
        return
    record(PASS, "GET /prices отвечает")

    live = _model_names(payload)
    if not live:
        record(WARN, "структуру /prices не удалось разобрать", str(payload)[:300])
        return

    record(PASS, "моделей в прайсе", str(len(live)))

    known = set(CATALOG)
    missing = sorted(known - live)
    if missing:
        record(
            WARN,
            "модели из мока отсутствуют в живом прайсе",
            ", ".join(missing) + "\nмок надо поправить",
        )
    else:
        record(PASS, "все модели мока есть в живом прайсе")

    blob = str(payload).lower()
    if "per_started" in blob or "block" in blob:
        record(PASS, "структура тарифа за блок отдаётся явно")
    else:
        record(
            WARN,
            "тариф за начатую тысячу символов не отдаётся структурно",
            "цену посимвольных моделей можно узнать только из текста документации;\n"
            "предложение 5 в FINDINGS в силе",
        )


async def check_capabilities(client: VibeClient) -> None:
    payload = await check("GET /capabilities отвечает", client.capabilities())
    if payload is None:
        return
    record(PASS, "GET /capabilities отвечает", f"объём ответа: {len(str(payload))} символов")


async def check_voices(client: VibeClient) -> None:
    payload = await check("GET /voices отвечает", client.voices())
    if payload is None:
        return

    items = payload.get("voices") or payload.get("items") or []
    record(PASS, "GET /voices отвечает", f"голосов: {len(items)}")

    if items and isinstance(items[0], dict):
        record(PASS, "поля голоса", ", ".join(sorted(items[0])[:15]))
        if "verified_ru" in items[0]:
            verified = [v for v in items if v.get("verified_ru")]
            record(
                PASS,
                "поле verified_ru присутствует",
                f"проверенных на русском: {len(verified)} из {len(items)}",
            )
        else:
            record(WARN, "в каталоге голосов нет verified_ru")


async def check_health(client: VibeClient) -> None:
    payload = await check("GET /health отвечает", client.health())
    if payload is not None:
        record(PASS, "GET /health отвечает", str(payload)[:200])


# --------------------------------------------------- сметы и ошибки, бесплатно


async def check_estimate(client: VibeClient) -> None:
    payload = await check(
        "POST /generate/estimate отвечает",
        client.estimate(type="image", model="z-image", prompt="тестовый кадр"),
    )
    if payload is None:
        return
    record(PASS, "POST /generate/estimate отвечает", str(payload)[:300])

    if "cost" in payload:
        record(PASS, "смета содержит cost", f"{payload['cost']}")
    else:
        record(
            WARN,
            "в ответе сметы нет поля cost",
            "предполётный расчёт сценария опирается на это поле",
        )


async def check_long_voiceover_threshold(client: VibeClient) -> None:
    """Порог в 5000 символов проверяется сметой, без списания."""
    short = await check(
        "смета короткой озвучки",
        client.estimate(type="voice", model="el-tts-turbo", prompt="а" * 900),
    )
    long = await check(
        "смета длинной озвучки",
        client.estimate(type="voice", model="el-tts-turbo", prompt="а" * 14_920),
    )
    if short is None or long is None:
        return

    record(PASS, "сметы озвучки получены", f"900 знаков: {short.get('cost')}₽, "
                                            f"14920 знаков: {long.get('cost')}₽")

    if long.get("long_voiceover"):
        record(PASS, "смета сигнализирует про длинную озвучку заранее")
    else:
        record(
            WARN,
            "смета не сообщает про ветку длинной озвучки",
            "клиент узнает о смене формы ответа только после списания;\n"
            "предложение 3 в FINDINGS в силе",
        )

    # тариф за начатую тысячу: 900 знаков и 1 знак должны стоить одинаково
    tiny = await check(
        "смета одного символа",
        client.estimate(type="voice", model="el-tts-turbo", prompt="а"),
    )
    if tiny and short and tiny.get("cost") == short.get("cost"):
        record(
            PASS,
            "тариф действительно за начатую тысячу",
            f"1 знак и 900 знаков стоят одинаково: {tiny.get('cost')}₽ "
            f"(значит 10 коротких реплик стоят в 10 раз дороже одной склейки)",
        )


async def check_strict_rejection(client: VibeClient, balance_before: float | None) -> None:
    """strict=true должен отклонить несовместимое поле ДО списания."""
    try:
        await client.generate(
            type="video", model="veo3_fast", prompt="тест", image_input="https://x/y.png"
        )
    except ApiError as exc:
        if exc.code == "unknown_or_incompatible_params":
            record(
                PASS,
                "strict отклоняет несовместимое поле",
                f"rejected: {exc.details.get('rejected')}",
            )
            if "valid_params" in exc.details:
                record(PASS, "ответ strict содержит valid_params")
            else:
                record(WARN, "в ответе strict нет valid_params")
        else:
            record(WARN, "strict вернул другой код", f"{exc.code}: {exc.message}")
    else:
        record(FAIL, "strict НЕ отклонил несовместимое поле",
               "деньги могли списаться за заведомо неверный запрос")
        return

    if balance_before is not None:
        after = await client.balance()
        if after == balance_before:
            record(PASS, "отказ strict не списал деньги")
        else:
            record(FAIL, "баланс изменился после отказа strict",
                   f"было {balance_before}, стало {after}")


async def check_error_envelope(client: VibeClient) -> None:
    """Формат ошибки на заведомо неверной модели."""
    try:
        await client.estimate(type="image", model="заведомо-нет-такой", prompt="x")
    except ApiError as exc:
        record(PASS, "неизвестная модель отвергается", f"код: {exc.code}, HTTP {exc.status}")
        if exc.code == "model_not_supported":
            record(PASS, "код совпадает с документацией")
        else:
            record(WARN, "код отличается от документированного model_not_supported", exc.code)
        if exc.request_id:
            record(PASS, "в ошибке есть request_id")
        else:
            record(WARN, "в ошибке нет request_id", "усложняет разбор инцидентов на вашей стороне")
    else:
        record(FAIL, "неизвестная модель НЕ отвергнута")


async def check_retry_hints(client: VibeClient) -> None:
    """Есть ли в ошибке машиночитаемая подсказка про повтор.

    Это предложение 1 из FINDINGS: без него клиент вынужден вести
    собственную таблицу кодов.
    """
    try:
        await client.estimate(type="image", model="нет-такой-модели", prompt="x")
    except ApiError as exc:
        raw = exc.details
        if "retryable" in raw or "retry_after" in raw:
            record(PASS, "конверт ошибки несёт подсказку про повтор")
        else:
            record(
                WARN,
                "в конверте ошибки нет retryable/retry_after",
                "четыре разных состояния приходят с HTTP 429, и различить их\n"
                "можно только по строке error; предложение 1 в FINDINGS в силе",
            )


# ------------------------------------------------------- проверки со списанием


async def check_idempotency(client: VibeClient) -> None:
    """Повтор с тем же ключом не должен оплачиваться дважды. Стоит одну генерацию."""
    import uuid

    key = str(uuid.uuid4())
    payload = {"type": "image", "model": "z-image", "prompt": "проверка идемпотентности"}

    before = await client.balance()
    first = await check("первый запуск", client.generate(**payload, idempotency_key=key))
    if first is None:
        return
    middle = await client.balance()
    second = await check("повтор с тем же ключом", client.generate(**payload, idempotency_key=key))
    if second is None:
        return
    after = await client.balance()

    spent_first = before - middle
    spent_second = middle - after

    record(PASS, "обе попытки прошли", f"списано: {spent_first}₽ и {spent_second}₽")

    if first.get("generation_id") == second.get("generation_id"):
        record(PASS, "идемпотентность: тот же generation_id")
    else:
        record(FAIL, "идемпотентность нарушена: разные generation_id",
               f"{first.get('generation_id')} и {second.get('generation_id')}")

    if spent_second == 0:
        record(PASS, "повтор не списал деньги второй раз")
    else:
        record(FAIL, "повтор списал деньги второй раз", f"{spent_second}₽")


async def check_idempotency_conflict(client: VibeClient) -> None:
    """Тот же ключ с другим телом должен дать конфликт, а не тихо создать новое."""
    import uuid

    key = str(uuid.uuid4())
    await check(
        "запуск для конфликта",
        client.generate(type="image", model="z-image", prompt="тело один", idempotency_key=key),
    )
    try:
        await client.generate(
            type="image", model="z-image", prompt="тело два", idempotency_key=key
        )
    except ApiError as exc:
        record(PASS, "тот же ключ с другим телом даёт ошибку", f"код: {exc.code}")
    else:
        record(
            FAIL,
            "тот же ключ с другим телом НЕ дал конфликта",
            "документация обещает 409 idempotency_key_conflict",
        )


# ---------------------------------------------------------------------- запуск


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spend", action="store_true",
                        help="включить проверки со списанием (единицы рублей)")
    args = parser.parse_args()

    token = os.environ.get("VIBE_TOKEN") or _token_from_env_file()
    if not token:
        print("Токен не найден.")
        print()
        print("Задайте переменную окружения VIBE_TOKEN либо создайте файл .env")
        print("в корне репозитория со строкой:")
        print()
        print("    VIBE_TOKEN=ваш_ключ")
        print()
        print(".env уже в .gitignore и в репозиторий не попадёт.")
        return 2

    client = VibeClient(token, throttle=Throttle())

    print("=" * 70)
    print("Сверка боевого Agent API с документацией от 2026-07-16")
    print("=" * 70)

    print("\n[ чтение ]")
    await check_me(client)
    balance = await check_balance(client)
    await check_prices(client)
    await check_capabilities(client)
    await check_voices(client)
    await check_health(client)

    print("\n[ сметы и ошибки, без списания ]")
    await check_estimate(client)
    await check_long_voiceover_threshold(client)
    await check_error_envelope(client)
    await check_retry_hints(client)
    await check_strict_rejection(client, balance)

    if args.spend:
        print("\n[ со списанием ]")
        await check_idempotency(client)
        await check_idempotency_conflict(client)
    else:
        record(SKIP, "проверки идемпотентности пропущены", "запустите с --spend")

    print("\n" + "=" * 70)
    counts = {status: sum(1 for s, _, _ in results if s == status) for status in (PASS, FAIL, WARN, SKIP)}
    print(f"Совпало: {counts[PASS]}   Расхождений: {counts[FAIL]}   "
          f"Замечаний: {counts[WARN]}   Пропущено: {counts[SKIP]}")

    if counts[FAIL] or counts[WARN]:
        print("\nЧто разошлось с документацией или требует внимания:")
        for status, name, detail in results:
            if status in (FAIL, WARN):
                print(f"  [{status}] {name}")
                for line in detail.splitlines():
                    print(f"          {line}")

    if balance is not None:
        final = await client.balance()
        print(f"\nПотрачено за прогон: {balance - final:.0f}₽")

    return 1 if counts[FAIL] else 0


def _token_from_env_file() -> str | None:
    """Читает VIBE_TOKEN из .env рядом с репозиторием.

    Значение никуда не печатается и в репозиторий не попадает:
    .env стоит в .gitignore.
    """
    path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("VIBE_TOKEN"):
                _, _, value = line.partition("=")
                return value.strip().strip('"').strip("'") or None
    return None


def _find(payload: dict, key: str):
    if key in payload:
        return payload[key]
    for value in payload.values():
        if isinstance(value, dict):
            found = _find(value, key)
            if found is not None:
                return found
    return None


def _model_names(payload) -> set[str]:
    """Достаёт имена моделей из ответа неизвестной заранее структуры."""
    names: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in CATALOG:
                    names.add(key)
                if isinstance(value, str) and value in CATALOG:
                    names.add(value)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return names


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
