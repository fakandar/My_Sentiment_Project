import logging
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

CANONICAL_TOPICS: list[dict[str, Any]] = [
    {
        "id": "sports",
        "name": "Спорт",
        "description": "Футбол, хоккей, соревнования, матчи, турниры, спортсмены",
        "keywords": ["футбол", "хоккей", "матч", "гол", "турнир", "чемпионат", "спортсмен", "олимпиад", "сборн"],
    },
    {
        "id": "technology",
        "name": "Технологии",
        "description": "IT, гаджеты, смартфоны, искусственный интеллект, программы, интернет",
        "keywords": ["компьютер", "смартфон", "айфон", "приложение", "гаджет", "интернет", "сайт", "программ", "нейросет", "ии"],
    },
    {
        "id": "politics",
        "name": "Политика",
        "description": "Выборы, законы, парламент, правительство, международная политика, власть",
        "keywords": ["выбор", "президент", "правительство", "депутат", "госдум", "закон", "политик", "власть", "санкц"],
    },
    {
        "id": "entertainment",
        "name": "Развлечения",
        "description": "Кино, фильмы, сериалы, музыка, шоу-бизнес, игры, стримы",
        "keywords": ["фильм", "кино", "сериал", "музык", "песн", "актер", "актёр", "режиссер", "режиссёр", "шоу", "игр"],
    },
    {
        "id": "economics",
        "name": "Экономика",
        "description": "Бизнес, финансы, рынки, валюта, цены, инвестиции, компании",
        "keywords": ["бизнес", "компани", "рынок", "цена", "деньг", "финанс", "инвестиц", "рубль", "валют", "налог"],
    },
    {
        "id": "science",
        "name": "Наука",
        "description": "Научные исследования, открытия, лаборатории, космос, эксперименты",
        "keywords": ["наук", "исследован", "учен", "учён", "открыт", "лаборатор", "эксперимент", "космос", "экзопланет"],
    },
    {
        "id": "health",
        "name": "Здоровье",
        "description": "Медицина, врачи, лечение, профилактика, тренировки, самочувствие",
        "keywords": ["здоров", "врач", "болезн", "лечен", "медицин", "больниц", "симптом", "витамин", "трениров"],
    },
    {
        "id": "culture",
        "name": "Культура",
        "description": "Литература, театр, музеи, выставки, история, искусство, традиции",
        "keywords": ["книг", "роман", "писател", "поэт", "театр", "выставк", "музей", "искусств", "истори"],
    },
    {
        "id": "incidents",
        "name": "Происшествия",
        "description": "ДТП, аварии, пожары, чрезвычайные ситуации, криминал, полиция",
        "keywords": ["дтп", "авари", "пожар", "криминал", "полици", "чп", "спасател", "эвакуац"],
    },
    {
        "id": "travel",
        "name": "Путешествия",
        "description": "Туризм, поездки, страны, города, отели, маршруты, достопримечательности",
        "keywords": ["путешеств", "туризм", "отель", "гостиниц", "страна", "город", "экскурс", "перелет", "перелёт", "отпуск"],
    },
    {
        "id": "food",
        "name": "Еда",
        "description": "Рецепты, блюда, готовка, рестораны, кафе, продукты, напитки",
        "keywords": ["еда", "рецепт", "блюд", "готов", "ресторан", "кафе", "вкусн", "кофе", "продукт"],
    },
    {
        "id": "fashion",
        "name": "Мода",
        "description": "Одежда, обувь, стиль, бренды, коллекции, тренды",
        "keywords": ["мод", "одежд", "стиль", "бренд", "тренд", "коллекц", "образ"],
    },
    {
        "id": "education",
        "name": "Образование",
        "description": "Учёба, вузы, школы, экзамены, курсы, лекции, студенты",
        "keywords": ["учеб", "вуз", "университет", "школ", "экзамен", "огэ", "егэ", "студент", "курс", "лекц"],
    },
    {
        "id": "other",
        "name": "Другое",
        "description": "Тексты, не относящиеся к основным категориям или требующие дополнительного уточнения",
        "keywords": [],
    },
]

_TOPICS_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in CANONICAL_TOPICS}

_RAW_LABEL_ALIASES: dict[str, str] = {
    "0": "sports",
    "1": "technology",
    "2": "politics",
    "3": "entertainment",
    "4": "economics",
    "5": "science",
    "6": "health",
    "7": "culture",
    "8": "incidents",
    "9": "travel",
    "10": "food",
    "11": "fashion",
    "12": "education",
    "13": "other",
    "sport": "sports",
    "sports": "sports",
    "спорт": "sports",
    "technology": "technology",
    "tech": "technology",
    "технологии": "technology",
    "politics": "politics",
    "политика": "politics",
    "entertainment": "entertainment",
    "развлечения": "entertainment",
    "economics": "economics",
    "economy": "economics",
    "экономика": "economics",
    "science": "science",
    "наука": "science",
    "health": "health",
    "здоровье": "health",
    "culture": "culture",
    "культура": "culture",
    "incidents": "incidents",
    "происшествия": "incidents",
    "travel": "travel",
    "путешествия": "travel",
    "food": "food",
    "еда": "food",
    "fashion": "fashion",
    "мода": "fashion",
    "education": "education",
    "образование": "education",
    "other": "other",
    "другое": "other",
}


class BertTopicClassifier:
    """Классификатор тематики текста на базе BERT с чтением id2label и работой на CPU."""

    def __init__(self, model_name: str = "Den4ikAI/ruBert-base-finetuned-russian-topic-classification"):
        self.model_name = model_name
        self.device = torch.device("cpu")
        self.topics: dict[str, dict[str, Any]] = {
            str(idx): dict(item) for idx, item in enumerate(CANONICAL_TOPICS)
        }
        self.id2label: dict[int, str] = {}
        self.model = None
        self.tokenizer = None
        self.classifier = None
        self.use_embedding_similarity = False
        self._topic_embeddings: dict[str, torch.Tensor] = {}

        try:
            logger.info("Загрузка модели тематики %s...", self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            self._load_model_id2label()

            self.classifier = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1,
                top_k=5,
                truncation=True,
                max_length=512,
            )
            logger.info("Модель тематики %s загружена. Метки id2label: %s", self.model_name, self.id2label)
        except Exception as exc:
            logger.warning(
                "Ошибка загрузки основной модели тематики %s: %s. Переключаюсь на запасную модель",
                self.model_name,
                exc,
            )
            self._init_fallback_model()

    def _load_model_id2label(self) -> None:
        raw_id2label = getattr(self.model.config, "id2label", None) or {}
        parsed: dict[int, str] = {}
        for k, v in raw_id2label.items():
            try:
                parsed[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        self.id2label = parsed
        if self.id2label:
            self.topics = {}
            for idx in sorted(self.id2label.keys()):
                raw_label = self.id2label[idx]
                mapped_id = self._map_label_to_id(raw_label)
                base_info = _TOPICS_BY_ID.get(mapped_id, _TOPICS_BY_ID["other"])
                self.topics[str(idx)] = {
                    "id": base_info["id"],
                    "name": base_info["name"],
                    "description": base_info["description"],
                    "model_label": raw_label,
                }

    def _init_fallback_model(self) -> None:
        """Запасной классификатор на эмбеддингах (без случайного выбора)."""
        fallback_name = "cointegrated/rubert-tiny2"
        try:
            self.model_name = fallback_name
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(fallback_name)
            self.model.to(self.device)
            self.model.eval()
            self.classifier = None
            self.use_embedding_similarity = True
            self._topic_embeddings = self._compute_topic_embeddings()
            logger.info("Загружена запасная модель эмбеддингов %s на CPU", fallback_name)
        except Exception as exc:
            logger.error("Не удалось загрузить запасную модель тематики: %s", exc)
            self.model = None
            self.tokenizer = None
            self.classifier = None
            self.use_embedding_similarity = False

    def _encode_mean_embedding(self, text: str) -> torch.Tensor:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * attention_mask, dim=1)
            sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            emb = sum_embeddings / sum_mask
            return torch.nn.functional.normalize(emb, p=2, dim=1)

    def _compute_topic_embeddings(self) -> dict[str, torch.Tensor]:
        embeddings: dict[str, torch.Tensor] = {}
        for item in CANONICAL_TOPICS:
            if item["id"] == "other":
                continue
            prompt_text = f"{item['name']}. {item['description']}"
            embeddings[item["id"]] = self._encode_mean_embedding(prompt_text)
        return embeddings

    def _classify_with_embeddings(self, text: str) -> list[dict[str, Any]]:
        if not self._topic_embeddings or self.model is None or self.tokenizer is None:
            return [{"label": "other", "score": 0.5}]

        text_emb = self._encode_mean_embedding(text)
        scored: list[tuple[str, float]] = []
        for topic_id, topic_emb in self._topic_embeddings.items():
            sim = float(torch.matmul(text_emb, topic_emb.T).squeeze().item())
            norm_score = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            scored.append((topic_id, norm_score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [{"label": topic_id, "score": score} for topic_id, score in scored[:5]]

    def classify(self, text: str) -> dict[str, Any]:
        if not text or len(text.strip()) < 5:
            return self._default_response()

        try:
            trimmed = text[:2000]
            if self.use_embedding_similarity:
                results = self._classify_with_embeddings(trimmed)
                model_label = f"Embeddings ({self.model_name})"
            elif self.classifier is not None:
                raw_out = self.classifier(trimmed)
                results = raw_out[0] if raw_out and isinstance(raw_out[0], list) else raw_out
                model_label = f"BERT ({self.model_name})"
            else:
                return self._default_response()

            if not results:
                return self._default_response()

            best = results[0]
            best_id = self._map_label_to_id(str(best.get("label", "other")))
            best_info = self._get_topic_info(best_id)
            best_score = float(best.get("score", 0.5))

            all_topics = []
            for item in results[:5]:
                item_id = self._map_label_to_id(str(item.get("label", "other")))
                item_info = self._get_topic_info(item_id)
                all_topics.append({
                    "topic": item_info["id"],
                    "name": item_info["name"],
                    "confidence": float(item.get("score", 0.0)),
                    "raw_label": str(item.get("label", "")),
                })

            return {
                "topic": best_info["id"],
                "topic_name": best_info["name"],
                "confidence": best_score,
                "all_topics": all_topics,
                "model": model_label,
                "raw_label": str(best.get("label", "")),
            }
        except Exception as exc:
            logger.error("Ошибка классификации тематики: %s", exc)
            return self._default_response()

    def _map_label_to_id(self, label: str) -> str:
        cleaned = label.strip().lower()
        if cleaned in _RAW_LABEL_ALIASES:
            return _RAW_LABEL_ALIASES[cleaned]

        if cleaned.startswith("label_"):
            suffix = cleaned.replace("label_", "", 1)
            if suffix.isdigit() and int(suffix) in self.id2label:
                return self._map_label_to_id(self.id2label[int(suffix)])
            if suffix in _RAW_LABEL_ALIASES:
                return _RAW_LABEL_ALIASES[suffix]

        for alias, topic_id in _RAW_LABEL_ALIASES.items():
            if alias and (alias in cleaned or cleaned in alias):
                return topic_id

        for item in CANONICAL_TOPICS:
            for kw in item["keywords"]:
                if kw in cleaned:
                    return item["id"]

        return "other"

    def _get_topic_info(self, topic_id: str) -> dict[str, Any]:
        info = _TOPICS_BY_ID.get(topic_id)
        if info:
            return {"id": info["id"], "name": info["name"], "description": info["description"]}
        other = _TOPICS_BY_ID["other"]
        return {"id": other["id"], "name": other["name"], "description": other["description"]}

    def _default_response(self) -> dict[str, Any]:
        other = _TOPICS_BY_ID["other"]
        return {
            "topic": other["id"],
            "topic_name": other["name"],
            "confidence": 0.5,
            "all_topics": [],
            "model": f"BERT ({self.model_name})",
            "error": "Не удалось определить тему",
        }

    def get_all_topics(self) -> list[dict[str, Any]]:
        return [
            {"id": item["id"], "name": item["name"], "description": item["description"]}
            for item in CANONICAL_TOPICS
        ]


class SimpleTopicClassifier:
    """Классификатор тематики на правилах с единым списком категорий."""

    def __init__(self):
        self.topics: dict[str, dict[str, Any]] = {
            item["id"]: {
                "name": item["name"],
                "description": item["description"],
                "keywords": item["keywords"],
            }
            for item in CANONICAL_TOPICS
            if item["id"] != "other"
        }

    def classify(self, text: str) -> dict[str, Any]:
        if not text or not text.strip():
            return {
                "topic": "other",
                "topic_name": "Другое",
                "confidence": 0.5,
                "all_topics": [],
                "model": "Keyword-based",
            }

        text_lower = text.lower()
        scored_topics: list[dict[str, Any]] = []

        for topic_id, info in self.topics.items():
            matches = sum(1 for kw in info["keywords"] if kw in text_lower)
            if matches > 0:
                confidence = min(matches / 4.0, 0.95)
                scored_topics.append({
                    "topic": topic_id,
                    "name": info["name"],
                    "confidence": confidence,
                    "matches": matches,
                })

        if scored_topics:
            scored_topics.sort(key=lambda x: (x["confidence"], x["matches"]), reverse=True)
            best = scored_topics[0]
            return {
                "topic": best["topic"],
                "topic_name": best["name"],
                "confidence": best["confidence"],
                "all_topics": scored_topics[:5],
                "model": "Keyword-based",
                "raw_label": best["topic"],
            }

        return {
            "topic": "other",
            "topic_name": "Другое",
            "confidence": 0.5,
            "all_topics": [],
            "model": "Keyword-based",
        }

    def get_all_topics(self) -> list[dict[str, Any]]:
        return [
            {"id": item["id"], "name": item["name"], "description": item["description"]}
            for item in CANONICAL_TOPICS
        ]