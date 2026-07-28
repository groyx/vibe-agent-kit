"""Мок платформы: тот же контракт, но бесплатно и мгновенно.

Зачем это нужно.

Каждый прогон агента против боевого API стоит рублей: `generate_content`
списывает деньги, а суточный лимит по умолчанию 500₽. Значит цикл
разработки упирается не в скорость, а в бюджет. Отладить обработку
`insufficient_balance` можно только реально доведя баланс до нуля.
Проверить поведение на `daily_spend_limit_exceeded` можно раз в сутки.
Дождаться ветки длинной озвучки можно, заплатив за 5000 символов.

Мок повторяет описанный в документации контракт: формы ответов, коды
ошибок, расхождение длинной озвучки, идемпотентность, суточный лимит,
strict-валидацию и асинхронный жизненный цикл. Время виртуальное,
поэтому получасовая генерация видео проверяется за миллисекунды.

Подключается заменой одной строки:

    client = VibeClient("test", transport=MockPlatform().transport)

Ошибки вызываются намеренно, а не воспроизводятся ожиданием:

    platform.fail_next("daily_spend_limit_exceeded")
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .client import HttpResponse

# Цены и наборы параметров сняты с боевых /prices и /capabilities
# 2026-07-28 (снимки лежат в fixtures/). Это важно: догадки по документации
# расходились с реальностью в разы. Например seedance-2 стоит 1188₽,
# а не 89₽, как можно было заключить из описания.
#
# per_block означает тариф за каждую НАЧАТУЮ тысячу символов. Ставка
# для el-tts-turbo замерена сметой: 900 знаков стоят 8₽, 1001 знак 16₽.
# Публикуемые цифры при этом другие: /prices отдаёт 29, а описание модели
# в /capabilities говорит "6₽ per started 1000 chars".
CATALOG: dict[str, dict] = {
    # видео
    "veo3_fast": {"type": "video", "cost": 120, "params": {"duration", "resolution", "aspect_ratio", "image_urls", "generation_type"}},
    "veo3.1": {"type": "video", "cost": 120, "params": {"duration", "resolution", "image_urls", "generation_type"}},
    "veo3": {"type": "video", "cost": 570, "params": {"duration", "resolution", "image_urls", "generation_type"}},
    "grok-ttv-10": {"type": "video", "cost": 196, "params": {"duration", "resolution", "aspect_ratio"}},
    "grok-ttv-20": {"type": "video", "cost": 316, "params": {"duration", "resolution", "aspect_ratio"}},
    "kling-3.0-std": {"type": "video", "cost": 250, "params": {"duration", "image_urls"}},
    "kling-3.0-pro": {"type": "video", "cost": 549, "params": {"duration", "image_urls"}},
    "topview-url-video": {"type": "video", "cost": 149, "params": {"url"}},
    # изображения
    "z-image": {"type": "image", "cost": 1.2, "params": {"aspect_ratio"}},
    "nano-banana-2-lite": {"type": "image", "cost": 9, "params": {"aspect_ratio", "image_input"}},
    "nano-banana-pro-1k": {"type": "image", "cost": 14.4, "params": {"aspect_ratio", "image_input"}},
    "nano-banana-pro-2k": {"type": "image", "cost": 16.5, "params": {"aspect_ratio", "image_input"}},
    "nano-banana-pro-4k": {"type": "image", "cost": 23, "params": {"aspect_ratio", "image_input"}},
    "seedream-4.5": {"type": "image", "cost": 15, "params": {"aspect_ratio"}},
    "seedream-5-lite": {"type": "image", "cost": 15, "params": {"aspect_ratio"}},
    "gpt-image-2": {"type": "image", "cost": 19, "params": {"aspect_ratio"}},
    "grok-image": {"type": "image", "cost": 18, "params": {"aspect_ratio"}},
    # озвучка
    "el-tts-turbo": {"type": "voice", "per_block": 8, "params": {"voice_id", "language_code", "stability", "similarity_boost", "style", "speed"}},
    "el-tts-multilingual-v2": {"type": "voice", "cost": 39, "params": {"voice_id", "language_code", "stability", "similarity_boost", "style", "speed"}},
    "el-dialogue-v3": {"type": "voice", "cost": 49, "params": {"voice_id"}},
    "el-sound-fx-v2": {"type": "voice", "cost": 19, "params": set()},
    "gemini-flash-tts": {"type": "voice", "per_block": 13, "params": {"voice_id", "language_code"}},
    "gemini-pro-tts": {"type": "voice", "per_block": 18, "params": {"voice_id", "language_code"}},
    # музыка
    "suno-v5": {"type": "music", "cost": 89, "params": {"duration"}},
    "suno-v5.5": {"type": "music", "cost": 99, "params": {"duration"}},
    "suno-v5-instrumental": {"type": "music", "cost": 89, "params": {"duration"}},
}

COMMON_PARAMS = {"type", "model", "prompt", "callback_url", "strict", "idempotency_key"}

LONG_VOICEOVER_THRESHOLD = 5000
CHUNK_SIZE = 4800
CHAR_BLOCK = 1000
PROMPT_LIMIT = 20_000

# Сколько виртуальных секунд занимает генерация каждого типа
DURATIONS = {"text": 5, "image": 40, "voice": 30, "music": 90, "video": 400}


@dataclass
class _Generation:
    id: int
    type: str
    model: str
    cost: float
    ready_at: float
    callback_url: str | None = None
    chunks_total: int = 0
    long: bool = False
    failed: str | None = None


@dataclass
class MockPlatform:
    """Внутрипроцессная замена Agent API."""

    balance: float = 5000.0
    daily_limit: float = 500.0
    daily_spent: float = 0.0
    clock: float = 0.0
    """Виртуальное время в секундах. Двигается методом advance()."""

    _next_id: int = 5800
    _generations: dict[int, _Generation] = field(default_factory=dict)
    _by_idempotency: dict[str, dict] = field(default_factory=dict)
    _forced_errors: list[str] = field(default_factory=list)
    calls: list[tuple[str, str]] = field(default_factory=list)
    webhooks: list[dict] = field(default_factory=list)
    """Что платформа отправила бы на callback_url."""

    # ------------------------------------------------------------- управление

    def fail_next(self, code: str, times: int = 1) -> None:
        """Заставляет следующие запросы упасть с конкретным кодом."""
        self._forced_errors.extend([code] * times)

    def advance(self, seconds: float) -> None:
        """Двигает виртуальные часы и досылает вебхуки по готовности."""
        before = self.clock
        self.clock += seconds
        for generation in self._generations.values():
            if before < generation.ready_at <= self.clock and generation.callback_url:
                self.webhooks.append(self._webhook_payload(generation))

    # -------------------------------------------------------------- транспорт

    async def transport(
        self, method: str, url: str, body: dict | None, headers: dict
    ) -> HttpResponse:
        path = url.split("/api/agent", 1)[-1] or "/"
        self.calls.append((method, path))

        if not str(headers.get("Authorization", "")).startswith("Bearer "):
            return self._error("missing_token", 401, "заголовок Authorization не передан")

        if self._forced_errors:
            code = self._forced_errors.pop(0)
            return self._error(code, _STATUS_FOR.get(code, 400), "принудительная ошибка")

        return self._route(method, path, body or {}, headers)

    def _route(self, method: str, path: str, body: dict, headers: dict) -> HttpResponse:
        clean = path.split("?", 1)[0]

        if method == "GET":
            if clean == "/me":
                # Имена полей сняты с боевого /me 2026-07-28.
                # Именно daily_spend_today, не daily_spent.
                return self._ok(
                    {
                        "status": "ok",
                        "name": "mock token",
                        "token_prefix": "oc_mock",
                        "daily_spend_limit": self.daily_limit,
                        "daily_spend_today": self.daily_spent,
                        "requests_today": len(self.calls),
                        "requests_total": len(self.calls),
                    }
                )
            if clean == "/balance":
                return self._ok({"balance": self.balance})
            if clean == "/health":
                return self._ok({"status": "ok", "recent_errors": []})
            if clean == "/prices":
                return self._ok({"models": self._price_table()})
            if clean == "/capabilities":
                return self._ok({"models": self._capabilities()})
            if clean == "/generations":
                return self._ok({"items": [self._status_payload(g) for g in self._generations.values()]})
            if clean == "/voices":
                return self._ok({"voices": _VOICES})
            if match := re.fullmatch(r"/generation/(\d+)/status", clean):
                return self._generation_status(int(match.group(1)))
            if match := re.fullmatch(r"/voiceover/long/(\d+)", clean):
                return self._long_status(int(match.group(1)))
            if clean == "/inbox":
                return self._ok({"messages": []})

        if method == "POST":
            if clean == "/generate":
                return self._generate(body, headers, dry_run=False)
            if clean == "/generate/estimate":
                return self._generate(body, headers, dry_run=True)
            if clean == "/safety-check":
                return self._ok({"risk": "low", "allowed": True})
            if clean == "/webhook-test":
                return self._ok({"status": "sent"})
            if clean == "/identify":
                return self._ok({"status": "ok", "auto_reply": body.get("auto_reply", True)})

        return self._error("not_found", 404, f"нет обработчика для {method} {clean}")

    # -------------------------------------------------------------- генерация

    def _generate(self, body: dict, headers: dict, *, dry_run: bool) -> HttpResponse:
        key = headers.get("X-Idempotency-Key") or body.get("idempotency_key")

        if not dry_run and key:
            previous = self._by_idempotency.get(key)
            if previous is not None:
                if previous["body"] != _fingerprint(body):
                    return self._error(
                        "idempotency_key_conflict", 409, "тот же ключ с другим телом"
                    )
                # повтор с тем же телом: тот же ответ и никакого второго списания
                return self._ok(previous["response"])

        model_name = str(body.get("model", ""))
        model = CATALOG.get(model_name)
        if model is None:
            # Боевое поведение, снято 2026-07-28: смета на несуществующую
            # модель отвечает 200 с valid=false и предупреждением, а не
            # ошибкой. Ошибку даёт только сам /generate.
            if dry_run:
                return self._ok(
                    {
                        "valid": False,
                        "dry_run": True,
                        "model": model_name,
                        "type": body.get("type"),
                        "estimated_cost_rub": 0,
                        "balance": {"current": self.balance, "after": self.balance},
                        "daily_spend": {
                            "limit": self.daily_limit,
                            "today": self.daily_spent,
                            "within_limit": True,
                        },
                        "validation": {"media": [], "required_missing": []},
                        "rejected": [],
                        "valid_params": None,
                        "warnings": [
                            f'Model "{model_name}" is NOT available for /generate — '
                            f"the request would be rejected (nothing charged).",
                            f'Unknown model "{model_name}" — not in catalog; '
                            f"params not validated.",
                        ],
                    }
                )
            return self._error("model_not_supported", 422, f"модель {model_name!r} не найдена")

        prompt = str(body.get("prompt", ""))
        if len(prompt) > PROMPT_LIMIT:
            return self._error("validation_failed", 422, "prompt длиннее 20000 символов")
        if not prompt:
            return self._error("validation_failed", 422, "prompt обязателен")

        if body.get("strict"):
            allowed = COMMON_PARAMS | model["params"]
            rejected = sorted(set(body) - allowed)
            if rejected:
                return HttpResponse(
                    422,
                    {
                        "error": "unknown_or_incompatible_params",
                        "model": model_name,
                        "rejected": rejected,
                        "hint": "поля несовместимы с выбранной моделью",
                        "valid_params": sorted(allowed),
                    },
                )

        long_voiceover = (
            model["type"] == "voice"
            and "per_block" in model
            and len(prompt) > LONG_VOICEOVER_THRESHOLD
        )
        cost = self._cost(model, prompt)

        if dry_run:
            # Форма снята с боевой сметы 2026-07-28. Важные детали:
            # стоимость лежит в estimated_cost_rub, а не в cost, и вердикт
            # в поле valid при HTTP 200. Клиент, смотрящий только на код
            # ответа, примет отказ за успех.
            payload = {
                "valid": True,
                "dry_run": True,
                "model": model_name,
                "type": model["type"],
                "estimated_cost_rub": cost,
                "balance": {"current": self.balance, "after": self.balance - cost},
                "daily_spend": {
                    "limit": self.daily_limit,
                    "today": self.daily_spent,
                    "within_limit": self.daily_spent + cost <= self.daily_limit,
                },
                "validation": {"media": [], "required_missing": []},
                "rejected": [],
                "valid_params": sorted(COMMON_PARAMS | model["params"]),
                "warnings": [],
            }
            if long_voiceover:
                payload["warnings"].append(
                    "prompt exceeds 5000 chars: /generate will run it as a long "
                    "voiceover (chunked and merged into one mp3) and return "
                    "voiceover_id + status_url instead of generation_id."
                )
            return self._ok(payload)

        if cost > self.balance:
            return self._error("insufficient_balance", 402, f"нужно {cost}₽, есть {self.balance}₽")
        if self.daily_spent + cost > self.daily_limit:
            return self._error(
                "daily_spend_limit_exceeded", 429, "суточный лимит трат исчерпан"
            )

        self.balance -= cost
        self.daily_spent += cost

        self._next_id += 1
        generation = _Generation(
            id=self._next_id,
            type=model["type"],
            model=model_name,
            cost=cost,
            ready_at=self.clock + DURATIONS.get(model["type"], 60),
            callback_url=body.get("callback_url"),
            long=long_voiceover,
            chunks_total=max(1, -(-len(prompt) // CHUNK_SIZE)) if long_voiceover else 0,
        )
        self._generations[generation.id] = generation

        if long_voiceover:
            response = {
                "status": "processing",
                "long_voiceover": True,
                "voiceover_id": generation.id,
                "chars": len(prompt),
                "chunks": generation.chunks_total,
                "cost": cost,
                "status_url": f"https://lk.vibemarketolog.ru/api/agent/voiceover/long/{generation.id}",
            }
        else:
            response = {
                "status": "processing",
                "generation_id": generation.id,
                "task_id": f"task_{generation.id}",
                "cost": cost,
                "balance_after": self.balance,
            }

        if key:
            self._by_idempotency[key] = {"body": _fingerprint(body), "response": response}
        return self._ok(response)

    def _cost(self, model: dict, prompt: str) -> float:
        if "per_block" in model:
            blocks = max(1, -(-len(prompt) // CHAR_BLOCK))
            return float(blocks * model["per_block"])
        return float(model["cost"])

    def _generation_status(self, generation_id: int) -> HttpResponse:
        generation = self._generations.get(generation_id)
        if generation is None:
            return self._error("not_found", 404, f"генерация {generation_id} не найдена")
        if generation.long:
            return self._error(
                "not_found", 404, "это длинная озвучка, статус по /voiceover/long/{id}"
            )
        return self._ok(self._status_payload(generation))

    def _long_status(self, voiceover_id: int) -> HttpResponse:
        generation = self._generations.get(voiceover_id)
        if generation is None or not generation.long:
            return self._error("not_found", 404, f"длинная озвучка {voiceover_id} не найдена")

        if self.clock < generation.ready_at:
            span = DURATIONS["voice"] or 1
            share = max(0.0, (self.clock - (generation.ready_at - span)) / span)
            done = min(generation.chunks_total, int(share * generation.chunks_total))
            return self._ok(
                {
                    "status": "processing",
                    "stage": "processing",
                    "chunks_done": done,
                    "chunks_total": generation.chunks_total,
                }
            )

        return self._ok(
            {
                "status": "complete",
                "generation_id": generation.id,
                "display_url": f"https://lk.vibemarketolog.ru/files/generation/{generation.id}?expires=1",
                "duration": generation.chunks_total * 200,
            }
        )

    def _status_payload(self, generation: _Generation) -> dict:
        if generation.failed:
            return {
                "status": "error",
                "generation_id": generation.id,
                "error_message": generation.failed,
                "refunded": True,
                "cost": generation.cost,
            }
        if self.clock < generation.ready_at:
            return {
                "status": "processing",
                "generation_id": generation.id,
                "task_id": f"task_{generation.id}",
                "model": generation.model,
                "type": generation.type,
                "cost": generation.cost,
            }
        return {
            "status": "complete",
            "generation_id": generation.id,
            "task_id": f"task_{generation.id}",
            "model": generation.model,
            "type": generation.type,
            "result_url": f"https://provider.example/{generation.id}.bin",
            "result_urls": [f"https://provider.example/{generation.id}.bin"],
            "display_url": f"https://lk.vibemarketolog.ru/files/generation/{generation.id}?expires=1",
            "cost": generation.cost,
            "error_message": None,
            "refunded": False,
        }

    def _webhook_payload(self, generation: _Generation) -> dict:
        payload = self._status_payload(generation)
        return {
            "event": "generation.complete" if not generation.failed else "generation.error",
            "generation_id": generation.id,
            "task_id": f"task_{generation.id}",
            "type": generation.type,
            "model": generation.model,
            "status": payload["status"],
            "result_url": payload.get("result_url"),
            "cost": generation.cost,
            "attempt": 1,
        }

    def fail_generation(self, generation_id: int, message: str = "провайдер отказал") -> None:
        if generation_id in self._generations:
            self._generations[generation_id].failed = message

    # ------------------------------------------------------------ вспомогалки

    def _price_table(self) -> dict:
        return {
            name: {
                "type": spec["type"],
                **({"per_1000_chars": spec["per_block"]} if "per_block" in spec else {"cost": spec["cost"]}),
            }
            for name, spec in CATALOG.items()
        }

    def _capabilities(self) -> dict:
        return {
            name: {
                "type": spec["type"],
                "required": ["type", "model", "prompt"],
                "optional": sorted(spec["params"]),
            }
            for name, spec in CATALOG.items()
        }

    def _ok(self, payload: dict) -> HttpResponse:
        return HttpResponse(200, payload)

    def _error(self, code: str, status: int, message: str) -> HttpResponse:
        return HttpResponse(
            status,
            {
                "status": "error",
                "error": code,
                "message": message,
                "request_id": f"req_{len(self.calls)}",
            },
        )


_STATUS_FOR = {
    "missing_token": 401,
    "invalid_token": 401,
    "insufficient_scope": 403,
    "insufficient_balance": 402,
    "daily_spend_limit_exceeded": 429,
    "rate_limit_exceeded": 429,
    "already_running": 429,
    "key_cooling_down": 429,
    "validation_failed": 422,
    "media_validation_failed": 422,
    "model_not_supported": 422,
    "ai_unavailable": 502,
    "generation_failed": 502,
    "internal_error": 500,
}

_VOICES = [
    {"id": "Rachel", "gender": "female", "gender_ru": "женский", "verified_ru": False},
    {"id": "Brian", "gender": "male", "gender_ru": "мужской", "verified_ru": True},
    {"id": "Anton", "gender": "male", "gender_ru": "мужской", "verified_ru": True},
]


def _fingerprint(body: dict) -> str:
    payload = {k: v for k, v in body.items() if k != "idempotency_key"}
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)
