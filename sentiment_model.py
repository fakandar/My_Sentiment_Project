import logging
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)


class BertSentimentAnalyzer:
    """Анализатор тональности русских текстов на базе BERT (работает на CPU для стабильности)."""

    def __init__(self, model_name: str = "blanchefort/rubert-base-cased-sentiment"):
        logger.info("Загрузка модели тональности BERT: %s...", model_name)
        self.model_name = model_name
        self.device = torch.device("cpu")
        self.model = None
        self.tokenizer = None
        self.classifier = None
        self.label_map = {
            "POSITIVE": "positive",
            "NEGATIVE": "negative",
            "NEUTRAL": "neutral",
        }

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()

            self.classifier = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1,
            )
            logger.info("Модель тональности %s загружена на CPU", self.model_name)
        except Exception as exc:
            logger.error("Ошибка загрузки модели тональности %s: %s", self.model_name, exc)
            self.model = None
            self.tokenizer = None
            self.classifier = None

    def analyze(self, text: str) -> dict[str, Any]:
        """Анализирует тональность текста и возвращает метку, уверенность и вероятности."""
        if not text or len(text.strip()) < 3:
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "probabilities": {},
                "error": "Текст слишком короткий",
            }

        if self.classifier is None or self.model is None or self.tokenizer is None:
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "probabilities": {},
                "error": "Модель тональности не инициализирована",
            }

        try:
            result = self.classifier(text[:512])[0]
            label = str(result["label"])
            score = float(result["score"])

            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

            id2label = getattr(self.model.config, "id2label", {}) or {}
            probabilities: dict[str, float] = {}
            for idx, prob in enumerate(probs[0]):
                class_name = str(id2label.get(idx, f"LABEL_{idx}"))
                mapped_name = self.label_map.get(class_name.upper(), class_name.lower())
                probabilities[mapped_name] = float(prob)

            mapped_label = self.label_map.get(label.upper(), label.lower())
            return {
                "sentiment": mapped_label,
                "confidence": score,
                "probabilities": probabilities,
                "model": "ruBERT",
                "raw_label": label,
            }
        except Exception as exc:
            logger.error("Ошибка анализа тональности: %s", exc)
            return {
                "sentiment": "neutral",
                "confidence": 0.5,
                "probabilities": {},
                "error": str(exc),
            }


class TinyBertSentimentAnalyzer(BertSentimentAnalyzer):
    """Облегчённая версия анализатора тональности на базе rubert-tiny-sentiment-balanced."""

    def __init__(self):
        super().__init__(model_name="cointegrated/rubert-tiny-sentiment-balanced")