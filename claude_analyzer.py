import json
import logging
import os
import re
import time
from typing import Any, Optional

import anthropic

logger = logging.getLogger(__name__)

DEFAULT_FAST_MODEL = "claude-haiku-5-5"
DEFAULT_BALANCED_MODEL = "claude-sonnet-5-5"

TOPIC_NAMES: dict[str, str] = {
    "politics": "Политика",
    "sports": "Спорт",
    "technology": "Технологии",
    "entertainment": "Развлечения",
    "economics": "Экономика",
    "science": "Наука",
    "health": "Здоровье",
    "culture": "Культура",
    "incidents": "Происшествия",
    "travel": "Путешествия",
    "food": "Еда",
    "fashion": "Мода",
    "education": "Образование",
    "other": "Другое",
}

VALID_SENTIMENTS = {"positive", "negative", "neutral"}
EMOJI_MAP = {"positive": "😊", "negative": "😠", "neutral": "😐"}


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Извлекает и парсит JSON-объект из ответа модели, включая markdown-блоки."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Ответ модели не является JSON-объектом")
    return parsed


def _clamp_confidence(value: Any, default: float = 0.7) -> float:
    try:
        num = float(value)
        return max(0.0, min(1.0, num))
    except (TypeError, ValueError):
        return default


class ClaudeAnalyzer:
    """Анализатор текста с использованием Claude API, повторными попытками и разбором JSON."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_backoff_sec: float = 1.0,
    ):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = (
            model
            or os.getenv("CLAUDE_MODEL")
            or os.getenv("CLAUDE_CLASSIFIER_MODEL")
            or DEFAULT_FAST_MODEL
        )
        self.max_retries = max(1, max_retries)
        self.retry_backoff_sec = max(0.2, retry_backoff_sec)
        self.client: Optional[anthropic.Anthropic] = None

        if self.api_key:
            try:
                self.client = anthropic.Anthropic(api_key=self.api_key)
                logger.info("Claude API инициализирован (модель по умолчанию: %s)", self.model)
            except Exception as exc:
                logger.warning("Ошибка инициализации клиента Claude: %s", exc)
                self.client = None
        else:
            logger.info("API ключ Claude не найден (ANTHROPIC_API_KEY не задан)")

    def _call_with_retries(self, prompt: str, max_tokens: int = 250, model_override: Optional[str] = None) -> str:
        if not self.client:
            raise RuntimeError("Claude API не инициализирован")

        target_model = model_override or self.model
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.messages.create(
                    model=target_model,
                    max_tokens=max_tokens,
                    temperature=0.1,
                    messages=[{"role": "user", "content": prompt}],
                )
                chunks = [
                    getattr(block, "text", "")
                    for block in getattr(response, "content", [])
                    if getattr(block, "type", None) == "text"
                ]
                text_out = "".join(chunks).strip()
                if not text_out:
                    raise ValueError("Пустой текстовый ответ от Claude API")
                return text_out
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Попытка %d/%d запроса к Claude (%s) завершилась ошибкой: %s",
                    attempt,
                    self.max_retries,
                    target_model,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2 ** (attempt - 1)))

        assert last_exc is not None
        raise last_exc

    def analyze_sentiment(self, text: str) -> dict[str, Any]:
        if not self.client:
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "error": "Claude API не инициализирован",
                "model": f"Claude ({self.model})",
            }

        if not text or len(text.strip()) < 5:
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "error": "Текст слишком короткий",
                "model": self.model,
            }

        prompt = (
            "Проанализируй тональность следующего текста на русском языке.\n"
            f'Текст: "{text[:1000]}"\n\n'
            "Ответь строго в формате JSON:\n"
            "{\n"
            '  "sentiment": "positive" | "negative" | "neutral",\n'
            '  "confidence": число от 0 до 1,\n'
            '  "reason": "краткое объяснение"\n'
            "}\n"
            "Только валидный JSON без лишнего текста."
        )

        try:
            raw_text = self._call_with_retries(prompt=prompt, max_tokens=200)
            payload = _extract_json_payload(raw_text)
            sentiment = str(payload.get("sentiment", "neutral")).strip().lower()
            if sentiment not in VALID_SENTIMENTS:
                sentiment = "neutral"

            return {
                "sentiment": sentiment,
                "confidence": _clamp_confidence(payload.get("confidence"), default=0.7),
                "reason": str(payload.get("reason", "")),
                "model": self.model,
                "raw_response": payload,
            }
        except Exception as exc:
            logger.error("Ошибка анализа тональности через Claude: %s", exc)
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "error": str(exc),
                "model": self.model,
            }

    def classify_topic(self, text: str) -> dict[str, Any]:
        if not self.client:
            return {
                "topic": "other",
                "topic_name": TOPIC_NAMES["other"],
                "confidence": 0.5,
                "error": "Claude API не инициализирован",
                "model": f"Claude ({self.model})",
            }

        if not text or len(text.strip()) < 5:
            return {
                "topic": "other",
                "topic_name": TOPIC_NAMES["other"],
                "confidence": 0.5,
                "model": self.model,
            }

        topics_list = list(TOPIC_NAMES.keys())
        prompt = (
            "Определи основную тему следующего текста на русском языке.\n"
            f'Текст: "{text[:1000]}"\n\n'
            f"Выбери ровно одну тему из списка: {', '.join(topics_list)}\n\n"
            "Ответь строго в формате JSON:\n"
            "{\n"
            '  "topic": "выбранная_тема",\n'
            '  "confidence": число от 0 до 1,\n'
            '  "reason": "краткое объяснение"\n'
            "}\n"
            "Только валидный JSON без лишнего текста."
        )

        try:
            raw_text = self._call_with_retries(prompt=prompt, max_tokens=200)
            payload = _extract_json_payload(raw_text)
            topic = str(payload.get("topic", "other")).strip().lower()
            if topic not in TOPIC_NAMES:
                topic = "other"

            return {
                "topic": topic,
                "topic_name": TOPIC_NAMES[topic],
                "confidence": _clamp_confidence(payload.get("confidence"), default=0.7),
                "reason": str(payload.get("reason", "")),
                "model": self.model,
                "raw_response": payload,
            }
        except Exception as exc:
            logger.error("Ошибка классификации темы через Claude: %s", exc)
            return {
                "topic": "other",
                "topic_name": TOPIC_NAMES["other"],
                "confidence": 0.5,
                "error": str(exc),
                "model": self.model,
            }

    def analyze_full(self, text: str) -> dict[str, Any]:
        if not self.client:
            return {
                "sentiment": {"label": "neutral", "confidence": 0.5, "model": self.model},
                "topic": {"label": "other", "name": TOPIC_NAMES["other"], "confidence": 0.5, "model": self.model},
                "model_used": self.model,
            }

        if not text or len(text.strip()) < 5:
            return {
                "sentiment": {"label": "neutral", "confidence": 0.5, "emoji": EMOJI_MAP["neutral"], "model": self.model},
                "topic": {"label": "other", "name": TOPIC_NAMES["other"], "confidence": 0.5, "model": self.model},
                "model_used": self.model,
            }

        topics_list = list(TOPIC_NAMES.keys())
        prompt = (
            "Проанализируй следующий текст на русском языке и определи его тональность и тему.\n"
            f'Текст: "{text[:800]}"\n\n'
            f"Допустимые темы (topic.label): {', '.join(topics_list)}\n\n"
            "Ответь строго в формате JSON:\n"
            "{\n"
            '  "sentiment": {"label": "positive" | "negative" | "neutral", "confidence": число от 0 до 1},\n'
            '  "topic": {"label": "одна_тема_из_списка", "confidence": число от 0 до 1}\n'
            "}\n"
            "Только валидный JSON без пояснений."
        )

        try:
            raw_text = self._call_with_retries(prompt=prompt, max_tokens=250)
            payload = _extract_json_payload(raw_text)

            sent_raw = payload.get("sentiment") if isinstance(payload.get("sentiment"), dict) else {}
            topic_raw = payload.get("topic") if isinstance(payload.get("topic"), dict) else {}

            s_label = str(sent_raw.get("label", "neutral")).strip().lower()
            if s_label not in VALID_SENTIMENTS:
                s_label = "neutral"

            t_label = str(topic_raw.get("label", "other")).strip().lower()
            if t_label not in TOPIC_NAMES:
                t_label = "other"

            return {
                "sentiment": {
                    "label": s_label,
                    "confidence": _clamp_confidence(sent_raw.get("confidence"), default=0.7),
                    "emoji": EMOJI_MAP.get(s_label, "😐"),
                    "model": self.model,
                },
                "topic": {
                    "label": t_label,
                    "name": TOPIC_NAMES[t_label],
                    "confidence": _clamp_confidence(topic_raw.get("confidence"), default=0.7),
                    "model": self.model,
                },
                "model_used": self.model,
            }
        except Exception as exc:
            logger.error("Ошибка полного анализа через Claude: %s", exc)
            return {
                "sentiment": {
                    "label": "neutral",
                    "confidence": 0.5,
                    "emoji": EMOJI_MAP["neutral"],
                    "model": self.model,
                    "error": str(exc),
                },
                "topic": {
                    "label": "other",
                    "name": TOPIC_NAMES["other"],
                    "confidence": 0.5,
                    "model": self.model,
                    "error": str(exc),
                },
                "model_used": self.model,
            }

    def analyze_batch(self, texts: list[str], progress_callback=None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        total = len(texts)
        for idx, text in enumerate(texts):
            result = self.analyze_full(text)
            results.append(result)
            if progress_callback:
                progress_callback(idx + 1, total)
            if idx + 1 < total:
                time.sleep(0.3)
        return results


class ClaudeBatchAnalyzer:
    """Адаптер для использования Claude в пакетном анализе."""

    def __init__(self, claude_analyzer: ClaudeAnalyzer):
        self.claude = claude_analyzer

    def analyze_batch(self, texts: list[str], progress_callback=None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        total = len(texts)
        for idx, text in enumerate(texts):
            res = self.claude.analyze_full(text)
            results.append({
                "sentiment": res["sentiment"]["label"],
                "sentiment_confidence": res["sentiment"]["confidence"],
                "topic_name": res["topic"]["name"],
                "topic_confidence": res["topic"]["confidence"],
                "model_used": self.claude.model,
            })
            if progress_callback:
                progress_callback(idx + 1, total)
        return results


def get_claude_analyzer(api_key: Optional[str] = None, model: Optional[str] = None) -> Optional[ClaudeAnalyzer]:
    """Фабричная функция для создания анализатора Claude."""
    try:
        return ClaudeAnalyzer(api_key=api_key, model=model)
    except Exception as exc:
        logger.error("Не удалось создать анализатор Claude: %s", exc)
        return None