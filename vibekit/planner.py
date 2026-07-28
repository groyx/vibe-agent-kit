"""Предполётная проверка сценария целиком.

Проблема, ради которой это написано.

Агент делает рекламный ролик за четыре шага: сценарий текстом, озвучка,
видео, музыка. Он запускает шаг за шагом, потому что каждый следующий
зависит от предыдущего. На третьем шаге приходит `insufficient_balance`
или `daily_spend_limit_exceeded`.

Итог: за первые два шага деньги списаны, готового результата нет,
и повторить сценарий сегодня уже нельзя. Деньги сожжены полностью.

При дневном лимите по умолчанию 500 рублей и видео от 89 до 149 рублей
это не редкий случай, а обычный вторник.

Лечится тем, что стоимость всего сценария считается до первого списания:
если целиком не помещается в баланс и остаток суточного лимита, не
начинаем вовсе. Лучше честно сказать "не хватает 120 рублей", чем
остановиться на середине.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .client import VibeClient
from .errors import ApiError

# Тарификация ElevenLabs turbo и Gemini TTS считается за каждую НАЧАТУЮ
# тысячу символов. Из-за этого десять отдельных озвучек по 100 знаков
# стоят как десять тысяч знаков, а не как одна тысяча.
CHAR_BLOCK = 1000

# Ставки замерены на боевом API 2026-07-28 через /generate/estimate,
# а не взяты из публикуемых цифр, потому что цифры расходятся.
# Для el-tts-turbo: /prices отдаёт 29, описание в /capabilities говорит
# "6₽ per started 1000 chars", а фактическая смета даёт 8₽ за блок
# (900 знаков -> 8₽, 1001 знак -> 16₽).
#
# Поэтому эти ставки только запасной вариант: источник истины это
# /generate/estimate, и планировщик спрашивает сначала его.
PER_BLOCK_RATES: dict[str, float] = {
    "el-tts-turbo": 8.0,
    "gemini-flash-tts": 13.0,
    "gemini-pro-tts": 18.0,
}


def _estimated_cost(payload: dict) -> float | None:
    """Достаёт стоимость из ответа сметы.

    Боевой API кладёт её в estimated_cost_rub. Поле cost встречается
    в ответе /generate, поэтому проверяются оба.
    """
    for key in ("estimated_cost_rub", "cost", "estimated_cost"):
        value = payload.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


@dataclass
class Step:
    """Один шаг сценария в терминах запроса к /generate."""

    name: str
    payload: dict
    cost: float | None = None
    """Проставляется после сметы."""

    estimated_by: str = ""
    """Откуда взялась цифра: платформа или локальный расчёт."""


@dataclass
class Plan:
    steps: list[Step]
    balance: float
    daily_left: float | None
    warnings: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(s.cost or 0.0 for s in self.steps)

    @property
    def fits_balance(self) -> bool:
        return self.total <= self.balance

    @property
    def fits_daily(self) -> bool:
        return self.daily_left is None or self.total <= self.daily_left

    @property
    def ok(self) -> bool:
        return self.fits_balance and self.fits_daily

    def shortfall(self) -> float:
        """Сколько рублей не хватает, чтобы сценарий прошёл целиком."""
        gaps = [self.total - self.balance]
        if self.daily_left is not None:
            gaps.append(self.total - self.daily_left)
        return max(0.0, max(gaps))

    def reason(self) -> str:
        if self.ok:
            return "сценарий помещается"
        if not self.fits_balance:
            return (
                f"не хватает баланса: нужно {self.total:.0f}₽, "
                f"есть {self.balance:.0f}₽"
            )
        return (
            f"не хватает суточного лимита: нужно {self.total:.0f}₽, "
            f"остаток на сегодня {self.daily_left:.0f}₽"
        )

    def explain(self) -> str:
        lines = [f"Сценарий из {len(self.steps)} шагов, итого {self.total:.0f}₽"]
        for step in self.steps:
            mark = "?" if step.cost is None else f"{step.cost:.0f}₽"
            source = f" ({step.estimated_by})" if step.estimated_by else ""
            lines.append(f"  {step.name}: {mark}{source}")
        lines.append(f"Баланс: {self.balance:.0f}₽")
        if self.daily_left is not None:
            lines.append(f"Остаток суточного лимита: {self.daily_left:.0f}₽")
        lines.append(self.reason())
        lines.extend(f"! {w}" for w in self.warnings)
        return "\n".join(lines)


def tts_cost(model: str, text: str) -> float | None:
    """Локальный расчёт стоимости озвучки по посимвольному тарифу."""
    rate = PER_BLOCK_RATES.get(model)
    if rate is None:
        return None
    blocks = max(1, -(-len(text) // CHAR_BLOCK))  # округление вверх
    return blocks * rate


def batching_savings(model: str, texts: list[str]) -> tuple[float, float]:
    """Во сколько обойдутся реплики по отдельности и одним запросом.

    Разница возникает не из выбора модели, а из округления вверх до
    начатой тысячи символов на каждом вызове.
    """
    separate = sum(tts_cost(model, t) or 0.0 for t in texts)
    together = tts_cost(model, "".join(texts)) or 0.0
    return separate, together


class Planner:
    def __init__(self, client: VibeClient):
        self.client = client

    async def estimate(self, steps: list[Step]) -> Plan:
        """Считает стоимость каждого шага, ничего не списывая.

        Сначала спрашиваем платформу через /generate/estimate: это
        источник истины. Если шаг не удалось оценить, пробуем посчитать
        локально по известному тарифу, а если и это не вышло, честно
        помечаем шаг вопросом и пишем предупреждение, вместо того чтобы
        подставить ноль и сделать вид, что всё сходится.
        """
        warnings: list[str] = []

        for step in steps:
            cost = await self._estimate_step(step, warnings)
            step.cost = cost

        balance = await self.client.balance()
        daily_left = await self._daily_left(warnings)

        plan = Plan(steps=steps, balance=balance, daily_left=daily_left, warnings=warnings)
        self._add_batching_hint(plan)
        return plan

    async def _estimate_step(self, step: Step, warnings: list[str]) -> float | None:
        try:
            payload = await self.client.estimate(**step.payload)
        except ApiError as exc:
            warnings.append(f"{step.name}: смета не получена ({exc.code})")
        else:
            # Смета отвечает 200 даже на заведомо неверный запрос, а вердикт
            # кладёт в поле valid. Клиент, который смотрит только на HTTP-код,
            # примет "valid": false за успех и посчитает нулевую стоимость
            # настоящей.
            if payload.get("valid") is False:
                for text in payload.get("warnings") or []:
                    warnings.append(f"{step.name}: {text}")
                if not payload.get("warnings"):
                    warnings.append(f"{step.name}: смета вернула valid=false без пояснений")
                return None

            for text in payload.get("warnings") or []:
                warnings.append(f"{step.name}: {text}")

            cost = _estimated_cost(payload)
            if cost is not None:
                step.estimated_by = "платформа"
                return cost
            warnings.append(f"{step.name}: в ответе сметы нет стоимости")

        local = tts_cost(str(step.payload.get("model", "")), str(step.payload.get("prompt", "")))
        if local is not None:
            step.estimated_by = "локальный тариф (приблизительно)"
            return local

        warnings.append(f"{step.name}: стоимость неизвестна, считаем сценарий неполным")
        return None

    async def _daily_left(self, warnings: list[str]) -> float | None:
        try:
            me = await self.client.me()
        except ApiError as exc:
            warnings.append(f"остаток суточного лимита неизвестен ({exc.code})")
            return None

        # Боевой /me отдаёт daily_spend_today. Остальные имена оставлены
        # на случай, если контракт поменяется.
        limit = _first_number(me, ("daily_spend_limit", "daily_limit"))
        spent = _first_number(me, ("daily_spend_today", "daily_spent", "spent_today"))
        if limit is None:
            return None
        return max(0.0, limit - (spent or 0.0))

    def _add_batching_hint(self, plan: Plan) -> None:
        """Подсказывает, если в сценарии несколько коротких озвучек подряд."""
        by_model: dict[str, list[str]] = {}
        for step in plan.steps:
            model = str(step.payload.get("model", ""))
            if model in PER_BLOCK_RATES:
                by_model.setdefault(model, []).append(str(step.payload.get("prompt", "")))

        for model, texts in by_model.items():
            if len(texts) < 2:
                continue
            separate, together = batching_savings(model, texts)
            if separate > together:
                plan.warnings.append(
                    f"{model}: {len(texts)} отдельных озвучек стоят {separate:.0f}₽, "
                    f"а тем же объёмом одним запросом {together:.0f}₽. "
                    f"Тариф считается за каждую начатую 1000 символов."
                )


def _first_number(payload: dict, keys: tuple[str, ...]) -> float | None:
    """Достаёт первое числовое значение по списку ключей, в том числе вложенных."""
    for key in keys:
        if key in payload and isinstance(payload[key], (int, float)):
            return float(payload[key])
    for value in payload.values():
        if isinstance(value, dict):
            found = _first_number(value, keys)
            if found is not None:
                return found
    return None


async def run_if_affordable(
    client: VibeClient, steps: list[Step], **wait_options: Any
) -> tuple[Plan, list[Any]]:
    """Считает смету и выполняет сценарий только целиком.

    Возвращает план и результаты. Если сценарий не помещается, результаты
    пустые, а причина лежит в плане: ни одного рубля не потрачено.

    wait_options прокидываются в ожидание (sleep, clock).
    """
    from .jobs import run

    plan = await Planner(client).estimate(steps)
    if not plan.ok or any(s.cost is None for s in plan.steps):
        return plan, []

    results = []
    for step in plan.steps:
        results.append(await run(client, **wait_options, **step.payload))
    return plan, results
