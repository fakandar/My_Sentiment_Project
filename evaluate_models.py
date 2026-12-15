import argparse
import importlib
import inspect
import logging
import os
import time
from typing import Any, Callable

# Защита от падений MPS на macOS и принудительный запуск на CPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _extract_label(raw: Any, preferred_keys: tuple[str, ...] = ()) -> str:
    """Достаёт строковую метку из ответа модели (строки, словаря или списка)."""
    if isinstance(raw, dict):
        for key in (*preferred_keys, "sentiment", "topic", "label", "category", "class", "prediction"):
            if key in raw and raw[key] is not None:
                return str(raw[key])
        return str(raw)
    if isinstance(raw, (list, tuple)) and raw:
        return _extract_label(raw[0], preferred_keys=preferred_keys)
    return str(raw)


def find_predictor(
    module_names: list[str],
    func_names: list[str],
    class_names: list[str],
    preferred_keys: tuple[str, ...] = (),
) -> Callable[[str], str] | None:
    """Ищет подходящую функцию или метод предсказания в модулях проекта."""
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue

        # 1. Ищем готовую функцию
        for fn_name in func_names:
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                sig = inspect.signature(fn)
                params = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
                if len(params) >= 1:
                    logger.info("Использую функцию %s.%s", mod_name, fn_name)
                    return lambda text, f=fn, keys=preferred_keys: _extract_label(f(text), preferred_keys=keys)

        # 2. Ищем класс и метод predict / classify / analyze
        for cls_name in class_names:
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                try:
                    inst = cls()
                except Exception:
                    continue
                for method_name in ("analyze", "predict", "classify", "__call__"):
                    m = getattr(inst, method_name, None)
                    if callable(m):
                        logger.info("Использую метод %s.%s().%s", mod_name, cls_name, method_name)
                        return lambda text, fn=m, keys=preferred_keys: _extract_label(fn(text), preferred_keys=keys)

    return None


def normalize_sentiment(val: str) -> str:
    s = str(val).strip().lower()
    if s in {"positive", "pos", "позитив", "положительная", "положительный", "label_2", "2"}:
        return "positive"
    if s in {"negative", "neg", "негатив", "отрицательная", "отрицательный", "label_0", "0"}:
        return "negative"
    return "neutral"


def normalize_topic(val: str) -> str:
    t = str(val).strip()
    mapping = {
        "политика": "Политика",
        "politics": "Политика",
        "спорт": "Спорт",
        "sports": "Спорт",
        "sport": "Спорт",
        "развлечения": "Развлечения",
        "entertainment": "Развлечения",
        "кино": "Развлечения",
        "музыка": "Развлечения",
        "мода": "Развлечения",
        "fashion": "Развлечения",
        "стиль": "Развлечения",
        "технологии": "Технологии",
        "technology": "Технологии",
        "tech": "Технологии",
        "ии": "Технологии",
        "it": "Технологии",
        "экономика": "Экономика",
        "economics": "Экономика",
        "economy": "Экономика",
        "бизнес": "Экономика",
        "финансы": "Экономика",
        "finance": "Экономика",
        "business": "Экономика",
        "наука": "Наука",
        "science": "Наука",
        "здоровье": "Здоровье",
        "health": "Здоровье",
        "медицина": "Здоровье",
        "происшествия": "Происшествия",
        "incidents": "Происшествия",
        "incident": "Происшествия",
        "чп": "Происшествия",
        "путешествия": "Путешествия",
        "travel": "Путешествия",
        "туризм": "Путешествия",
        "еда": "Еда",
        "food": "Еда",
        "культура": "Культура",
        "culture": "Культура",
        "образование": "Другое",
        "education": "Другое",
        "другое": "Другое",
        "other": "Другое",
    }
    return mapping.get(t.lower(), t if t else "Другое")


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Считает accuracy, precision/recall/f1 по классам и macro-F1."""
    labels = sorted(set(y_true) | set(y_pred))
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total if total else 0.0

    per_class = {}
    f1_scores = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = sum(1 for t in y_true if t == lbl)

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

        per_class[lbl] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return {
        "samples": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def print_confusion_pairs(y_true: list[str], y_pred: list[str], title: str) -> None:
    """Выводит пары ошибок (эталон -> предсказание) с количеством совпадений."""
    pairs: dict[tuple[str, str], int] = {}
    for t, p in zip(y_true, y_pred):
        if t != p:
            pairs[(t, p)] = pairs.get((t, p), 0) + 1
    print(f"\n--- Матрица ошибок / пары путаницы ({title}) ---")
    if not pairs:
        print("  Ошибок нет.")
        return
    for (t, p), cnt in sorted(pairs.items(), key=lambda x: (-x[1], x[0][0], x[0][1])):
        print(f"  {t:14s} -> {p:14s} : {cnt}")


def print_error_examples(df: pd.DataFrame, true_col: str, pred_col: str, title: str, limit: int = 5) -> None:
    errs = df[df[true_col] != df[pred_col]]
    print(f"\n--- Примеры ошибок ({title}): всего {len(errs)} из {len(df)} ---")
    for _, row in errs.head(limit).iterrows():
        snippet = str(row["text"]).replace("\n", " ")[:95]
        print(f"  эталон={row[true_col]} | модель={row[pred_col]} | {snippet}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка качества моделей тональности и тематики")
    parser.add_argument("--input", default="data/test-v2.csv", help="Путь к CSV с разметкой (data/val-v2.csv или data/test-v2.csv)")
    parser.add_argument("--out-csv", default="data/eval_predictions.csv", help="Куда сохранить предсказания рядом с эталоном")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Файл не найден: {args.input}")

    df = pd.read_csv(args.input)
    texts = df["text"].fillna("").astype(str).tolist()

    sent_predictor = find_predictor(
        module_names=["sentiment_model", "models.sentiment_model", "app"],
        func_names=["predict_sentiment", "analyze_sentiment", "get_sentiment"],
        class_names=["BertSentimentAnalyzer", "TinyBertSentimentAnalyzer", "SentimentClassifier", "SentimentModel"],
        preferred_keys=("sentiment",),
    )
    topic_predictor = find_predictor(
        module_names=["topic_model", "models.topic_model", "app"],
        func_names=["predict_topic", "classify_topic", "get_topic"],
        class_names=["BertTopicClassifier", "TopicClassifier", "SimpleTopicClassifier"],
        preferred_keys=("topic",),
    )

    if sent_predictor is None and topic_predictor is None:
        logger.warning("Не удалось найти предсказатели ни для тональности, ни для тематики.")

    pred_sents: list[str] = []
    pred_topics: list[str] = []

    t0 = time.perf_counter()
    for txt in texts:
        if sent_predictor is not None:
            try:
                pred_sents.append(normalize_sentiment(sent_predictor(txt)))
            except Exception as e:
                logger.debug("Ошибка предсказания тональности: %s", e)
                pred_sents.append("neutral")
        else:
            pred_sents.append("")

        if topic_predictor is not None:
            try:
                pred_topics.append(normalize_topic(topic_predictor(txt)))
            except Exception as e:
                logger.debug("Ошибка предсказания тематики: %s", e)
                pred_topics.append("Другое")
        else:
            pred_topics.append("")
    elapsed = time.perf_counter() - t0

    df["pred_sentiment"] = pred_sents
    df["pred_topic"] = pred_topics
    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    logger.info("Предсказания сохранены в %s (время на %d текстов: %.2f сек)", args.out_csv, len(texts), elapsed)

    if sent_predictor is not None and "true_sentiment" in df.columns and df["true_sentiment"].notna().any():
        y_true_s = df["true_sentiment"].astype(str).str.strip().apply(normalize_sentiment).tolist()
        df["_y_true_s"] = y_true_s
        m_sent = compute_metrics(y_true_s, pred_sents)
        print("\n=== ТОНАЛЬНОСТЬ (SENTIMENT) ===")
        print(f"Строк: {m_sent['samples']} | Accuracy: {m_sent['accuracy']} | Macro-F1: {m_sent['macro_f1']}")
        for cls_name, stats in m_sent["per_class"].items():
            print(
                f"  {cls_name:10s} | support={stats['support']:2d} | "
                f"P={stats['precision']:.3f} | R={stats['recall']:.3f} | F1={stats['f1']:.3f}"
            )
        print_confusion_pairs(y_true_s, pred_sents, "тональность")
        print_error_examples(df, "_y_true_s", "pred_sentiment", "тональность")

    if topic_predictor is not None and "true_topic" in df.columns and df["true_topic"].notna().any():
        y_true_t = df["true_topic"].astype(str).str.strip().apply(normalize_topic).tolist()
        df["_y_true_t"] = y_true_t
        m_top = compute_metrics(y_true_t, pred_topics)
        print("\n=== ТЕМАТИКА (TOPIC) ===")
        print(f"Строк: {m_top['samples']} | Accuracy: {m_top['accuracy']} | Macro-F1: {m_top['macro_f1']}")
        for cls_name, stats in m_top["per_class"].items():
            print(
                f"  {cls_name:14s} | support={stats['support']:2d} | "
                f"P={stats['precision']:.3f} | R={stats['recall']:.3f} | F1={stats['f1']:.3f}"
            )
        print_confusion_pairs(y_true_t, pred_topics, "тематика")
        print_error_examples(df, "_y_true_t", "pred_topic", "тематика")


if __name__ == "__main__":
    main()