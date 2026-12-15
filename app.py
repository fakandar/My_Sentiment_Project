import logging
import os
import threading
import time
import traceback
import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory, session
import pandas as pd
import torch
from werkzeug.utils import secure_filename

from claude_analyzer import ClaudeAnalyzer, get_claude_analyzer
from excel_processor import BatchAnalyzer, ExcelProcessor
from sentiment_model import BertSentimentAnalyzer
from topic_model import BertTopicClassifier, SimpleTopicClassifier
from vk_parser import VKAnalyzer, VKParser, get_default_sources

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(32).hex())
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_CONTENT_LENGTH_MB", "50")) * 1024 * 1024
app.config["UPLOAD_FOLDER"] = os.getenv("UPLOAD_FOLDER", "uploads")
app.config["DOWNLOAD_FOLDER"] = os.getenv("DOWNLOAD_FOLDER", "downloads")

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["DOWNLOAD_FOLDER"], exist_ok=True)

# Словарь для отслеживания флагов остановки
stop_flags: dict[str, bool] = {}

# Словарь для заданий ВК
vk_jobs: dict[str, dict] = {}


def _init_topic_classifier():
    try:
        classifier = BertTopicClassifier()
        test_result = classifier.classify("тестовое сообщение")
        if test_result.get("topic") == "other" and test_result.get("confidence", 0.0) < 0.6:
            logger.warning("Продвинутая модель тематики работает нестабильно, переключаюсь на SimpleTopicClassifier")
            return SimpleTopicClassifier()
        logger.info("Используется продвинутая BERT-модель для тематики")
        return classifier
    except Exception as exc:
        logger.warning("Ошибка загрузки BERT-модели тематики: %s. Использую SimpleTopicClassifier", exc)
        return SimpleTopicClassifier()


logger.info("Запуск BERT-анализатора и загрузка моделей...")
sentiment_analyzer = BertSentimentAnalyzer()
topic_classifier = _init_topic_classifier()

excel_processor = ExcelProcessor(sentiment_analyzer, topic_classifier)
batch_analyzer = BatchAnalyzer(excel_processor)

vk_parser = VKParser()
vk_analyzer = VKAnalyzer(vk_parser, sentiment_analyzer, topic_classifier)

claude_analyzer: ClaudeAnalyzer | None = get_claude_analyzer()
if claude_analyzer and getattr(claude_analyzer, "client", None):
    logger.info("Claude API готов к использованию")
else:
    logger.info("Claude API не настроен. Для использования задайте ключ в окружении или интерфейсе")


def _is_safe_path_inside_dir(base_dir: str, target_path: str) -> bool:
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(target_path)
    try:
        return os.path.commonpath([base_real, target_real]) == base_real
    except ValueError:
        return False


@app.route("/claude_status")
def claude_status():
    """Проверка доступности Claude API."""
    if claude_analyzer and getattr(claude_analyzer, "client", None):
        model_name = getattr(claude_analyzer, "model", "Claude")
        return jsonify({"available": True, "model": model_name})
    return jsonify({"available": False, "error": "API ключ не настроен"})


# ==================== ГЛАВНЫЕ СТРАНИЦЫ ====================


@app.route("/")
def index():
    """Главная страница с одиночным анализом."""
    topics = topic_classifier.get_all_topics()
    return render_template("index.html", topics=topics, model_type=type(topic_classifier).__name__)


@app.route("/upload")
def upload_page():
    """Страница загрузки Excel."""
    return render_template("upload.html")


@app.route("/vk")
def vk_page():
    """Страница парсера ВК."""
    return render_template("vk_parser.html")


# ==================== АНАЛИЗ ТЕКСТА ====================


@app.route("/analyze", methods=["POST"])
def analyze_text():
    """API для анализа текста с выбором модели."""
    data = request.get_json(silent=True) or {}

    if "text" not in data:
        return jsonify({"error": "Не указан текст"}), 400

    text = str(data["text"]).strip()
    model_choice = data.get("model", "bert")

    if not text:
        return jsonify({"error": "Пустой текст"}), 400

    start_time = time.time()

    if model_choice == "claude":
        if not claude_analyzer or not getattr(claude_analyzer, "client", None):
            return jsonify({
                "error": "Claude API недоступен. Пожалуйста, введите API ключ в настройках или используйте BERT.",
                "model_unavailable": True,
            }), 400

        result = claude_analyzer.analyze_full(text)
        model_label = getattr(claude_analyzer, "model", "Claude")
        sentiment_result = {
            "sentiment": result["sentiment"]["label"],
            "confidence": result["sentiment"]["confidence"],
            "model": model_label,
        }
        topic_result = {
            "topic": result["topic"]["label"],
            "topic_name": result["topic"]["name"],
            "confidence": result["topic"]["confidence"],
            "model": model_label,
        }
    else:
        sentiment_result = sentiment_analyzer.analyze(text)
        topic_result = topic_classifier.classify(text)

    process_time = time.time() - start_time
    emoji_map = {"positive": "😊", "negative": "😠", "neutral": "😐"}

    response = {
        "text": text,
        "sentiment": {
            "label": sentiment_result["sentiment"],
            "confidence": round(sentiment_result["confidence"], 4),
            "emoji": emoji_map.get(sentiment_result["sentiment"], "🤔"),
            "model": sentiment_result.get("model", "BERT"),
            "probabilities": sentiment_result.get("probabilities", {}),
        },
        "topic": {
            "label": topic_result.get("topic", "other"),
            "name": topic_result["topic_name"],
            "confidence": round(topic_result["confidence"], 4),
            "model": topic_result.get("model", "BERT"),
        },
        "processing_time": round(process_time, 3),
        "model_used": model_choice if model_choice == "claude" else "bert",
    }

    return jsonify(response)


# ==================== ПАКЕТНЫЙ АНАЛИЗ EXCEL ====================


def _build_column_letter(index: int) -> str:
    try:
        return excel_processor.get_column_letter(index)
    except (AttributeError, TypeError, ValueError):
        if index < 26:
            return chr(65 + index)
        first = chr(65 + (index // 26) - 1)
        second = chr(65 + (index % 26))
        return first + second


@app.route("/upload_excel", methods=["POST"])
def upload_excel():
    """Загрузка Excel или CSV файла."""
    try:
        if "file" not in request.files:
            return jsonify({"error": "Файл не найден"}), 400

        file = request.files["file"]
        if not file.filename:
            return jsonify({"error": "Файл не выбран"}), 400

        if not excel_processor.allowed_file(file.filename):
            return jsonify({"error": "Неподдерживаемый формат файла. Используйте .xlsx, .xls или .csv"}), 400

        filename = secure_filename(file.filename)
        if not filename:
            return jsonify({"error": "Некорректное имя файла"}), 400

        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        if not _is_safe_path_inside_dir(app.config["UPLOAD_FOLDER"], filepath):
            return jsonify({"error": "Недопустимый путь к файлу"}), 400

        file.save(filepath)
        file_size = os.path.getsize(filepath)
        logger.info("Файл сохранён: %s (%d байт)", filepath, file_size)

        try:
            if filename.lower().endswith(".csv"):
                df = pd.read_csv(filepath, encoding="utf-8")
            else:
                try:
                    df = pd.read_excel(filepath, engine="openpyxl")
                except Exception as openpyxl_exc:
                    logger.warning("openpyxl не сработал (%s), пробуем xlrd", openpyxl_exc)
                    df = pd.read_excel(filepath, engine="xlrd")
        except Exception as exc:
            logger.error("Ошибка чтения загруженного файла %s: %s", filename, exc)
            return jsonify({"error": f"Ошибка чтения файла: {exc}"}), 500

        session["current_file"] = filepath
        session["original_filename"] = filename

        columns_with_letters = []
        for i, col in enumerate(df.columns.tolist()):
            letter = _build_column_letter(i)
            columns_with_letters.append({
                "index": i,
                "letter": letter,
                "name": str(col),
                "display": f"Колонка {letter} - {col}",
            })

        preview_rows = []
        for i in range(min(5, len(df))):
            row = []
            for val in df.iloc[i].values:
                str_val = str(val) if pd.notna(val) else ""
                if len(str_val) > 50:
                    str_val = str_val[:50] + "..."
                row.append(str_val)
            preview_rows.append(row)

        return jsonify({
            "success": True,
            "columns": columns_with_letters,
            "total_rows": len(df),
            "preview": {
                "columns": df.columns.tolist(),
                "rows": preview_rows,
            },
        })

    except Exception as exc:
        logger.error("Критическая ошибка при загрузке файла: %s\n%s", exc, traceback.format_exc())
        return jsonify({"error": str(exc)}), 500


@app.route("/start_batch_analysis", methods=["POST"])
def start_batch_analysis():
    """Запуск пакетного анализа Excel."""
    data = request.get_json(silent=True) or {}

    column_value = data.get("column", 0)
    row_limit = int(data.get("row_limit", 0) or 0)

    if isinstance(column_value, str) and column_value.isalpha():
        column_index = excel_processor.letter_to_index(column_value.upper())
    else:
        column_index = int(column_value)

    filepath = session.get("current_file")
    original_filename = session.get("original_filename")

    if not filepath or not _is_safe_path_inside_dir(app.config["UPLOAD_FOLDER"], filepath) or not os.path.exists(filepath):
        return jsonify({"error": "Файл не найден"}), 400

    try:
        df, texts, column_name = excel_processor.read_excel(filepath, column_index=column_index)

        total_rows = len(texts)
        if 0 < row_limit < total_rows:
            texts = texts[:row_limit]
            logger.info("Анализ ограничен: %d из %d строк", row_limit, total_rows)
        else:
            logger.info("Анализ всех %d строк", total_rows)

        column_letter = _build_column_letter(column_index)

        job_id = batch_analyzer.create_job(
            filepath,
            original_filename,
            {
                "column_name": column_name,
                "column_index": column_index,
                "column_letter": column_letter,
                "row_limit": row_limit,
                "total_rows": total_rows,
            },
        )

        thread = threading.Thread(
            target=process_batch_job,
            args=(job_id, df, texts, column_name),
            daemon=True,
        )
        thread.start()

        return jsonify({
            "job_id": job_id,
            "rows_to_process": len(texts),
            "total_rows": total_rows,
        })

    except Exception as exc:
        logger.error("Ошибка запуска пакетного анализа: %s", exc)
        return jsonify({"error": str(exc)}), 500


class _JobCancelledError(Exception):
    """Внутреннее исключение для остановки фонового задания."""


def process_batch_job(job_id: str, df: pd.DataFrame, texts: list[str], column_name: str):
    """Обработка пакетного задания в фоне."""
    output_path: str | None = None
    try:
        batch_analyzer.update_job_progress(job_id, 0, len(texts))

        def progress_callback(current: int, total: int):
            if stop_flags.get(job_id, False):
                logger.info("Задание %s остановлено по запросу", job_id)
                raise _JobCancelledError("Analysis stopped by user")
            batch_analyzer.update_job_progress(job_id, current, total)

        results = excel_processor.analyze_batch(texts, progress_callback)

        if stop_flags.get(job_id, False):
            logger.info("Задание %s остановлено, пропускаем создание результата", job_id)
            return

        result_df = excel_processor.create_result_dataframe(df, column_name, results)

        output_path, output_filename = excel_processor.save_to_excel(
            result_df,
            batch_analyzer.get_job(job_id)["original_filename"],
            app.config["DOWNLOAD_FOLDER"],
        )

        if stop_flags.get(job_id, False):
            logger.info("Задание %s остановлено, удаляем файл результата", job_id)
            if output_path and os.path.exists(output_path):
                os.remove(output_path)
            return

        batch_analyzer.complete_job(job_id, output_path, output_filename)
        logger.info("Задание %s завершено. Файл: %s", job_id, output_filename)

    except _JobCancelledError:
        logger.info("Задание %s остановлено пользователем", job_id)
        batch_analyzer.fail_job(job_id, "Остановлено пользователем")
    except Exception as exc:
        batch_analyzer.fail_job(job_id, str(exc))
        logger.error("Ошибка в задании %s: %s\n%s", job_id, exc, traceback.format_exc())
    finally:
        stop_flags.pop(job_id, None)


@app.route("/stop_analysis/<job_id>", methods=["POST"])
def stop_analysis(job_id: str):
    """Остановка анализа Excel."""
    job = batch_analyzer.get_job(job_id)
    if not job:
        return jsonify({"error": "Задание не найдено"}), 404

    stop_flags[job_id] = True
    job["status"] = "cancelled"
    job["error"] = "Анализ остановлен пользователем"
    logger.info("Анализ %s остановлен пользователем", job_id)

    return jsonify({"success": True, "message": "Анализ остановлен"})


@app.route("/job_status/<job_id>")
def job_status(job_id: str):
    """Получение статуса задания Excel."""
    job = batch_analyzer.get_job(job_id)
    if not job:
        return jsonify({"error": "Задание не найдено"}), 404

    return jsonify({
        "status": job["status"],
        "progress": job["progress"],
        "total": job["total"],
        "error": job.get("error"),
        "result_filename": job.get("result_filename"),
    })


# ==================== ПАРСЕР ВК ====================


@app.route("/start_vk_analysis", methods=["POST"])
def start_vk_analysis():
    """Запуск анализа ВК."""
    data = request.get_json(silent=True) or {}

    token = data.get("token") or os.getenv("VK_ACCESS_TOKEN")
    days = int(data.get("days", 7) or 7)
    max_posts = int(data.get("max_posts", 100) or 100)

    if not token:
        return jsonify({"error": "Не указан токен ВК"}), 400

    try:
        parser = VKParser(token)
        analyzer = VKAnalyzer(parser, sentiment_analyzer, topic_classifier)
        job_id = f"vk_{uuid.uuid4().hex[:12]}"

        vk_jobs[job_id] = {
            "id": job_id,
            "status": "starting",
            "progress": 0,
            "total": max_posts,
            "created_at": time.time(),
        }
        logger.info("Создано задание ВК: %s", job_id)

        thread = threading.Thread(
            target=process_vk_job_auto,
            args=(job_id, parser, analyzer, days, max_posts),
            daemon=True,
        )
        thread.start()

        return jsonify({"job_id": job_id, "status": "started"})

    except Exception as exc:
        logger.error("Ошибка при создании задания ВК: %s", exc)
        return jsonify({"error": str(exc)}), 500


def process_vk_job_auto(job_id: str, parser: VKParser, analyzer: VKAnalyzer, days: int, max_posts: int):
    """Обработка задания ВК в автоматическом режиме."""
    try:
        if job_id not in vk_jobs:
            return

        vk_jobs[job_id]["status"] = "collecting"
        vk_jobs[job_id]["message"] = "Идёт сбор данных с различных источников..."
        logger.info("ВК задание %s: начинаем сбор постов", job_id)

        def collect_callback(current: int, total: int, source_info: str):
            if job_id in vk_jobs:
                vk_jobs[job_id]["message"] = f"Обработано источников: {current}/{total} ({source_info})"

        df = parser.collect_all_posts(days, max_posts, progress_callback=collect_callback)

        if stop_flags.get(job_id, False):
            vk_jobs[job_id]["status"] = "cancelled"
            return

        if len(df) == 0:
            vk_jobs[job_id]["status"] = "error"
            vk_jobs[job_id]["error"] = "Не удалось собрать посты"
            return

        vk_jobs[job_id]["status"] = "analyzing"
        vk_jobs[job_id]["total"] = len(df)
        vk_jobs[job_id]["progress"] = 0
        vk_jobs[job_id]["message"] = f"Начинаем анализ {len(df)} постов..."

        def analyze_callback(current: int, total: int):
            if job_id in vk_jobs:
                vk_jobs[job_id]["progress"] = current
                vk_jobs[job_id]["message"] = f"Анализ: {current}/{total}"
            if stop_flags.get(job_id, False):
                raise _JobCancelledError("Analysis stopped by user")

        result_df = analyzer.analyze_posts(df, progress_callback=analyze_callback)

        if stop_flags.get(job_id, False):
            vk_jobs[job_id]["status"] = "cancelled"
            return

        filename = analyzer.generate_report(result_df, app.config["DOWNLOAD_FOLDER"])
        stats = analyzer.get_statistics(result_df)

        if job_id not in vk_jobs:
            return

        vk_jobs[job_id].update({
            "status": "completed",
            "progress": len(df),
            "total": len(df),
            "filename": filename,
            "stats": stats,
            "result_df": result_df.head(20).to_dict("records"),
        })
        logger.info("ВК анализ %s завершён. Файл: %s", job_id, filename)

    except _JobCancelledError:
        logger.info("ВК задание %s остановлено пользователем", job_id)
        if job_id in vk_jobs:
            vk_jobs[job_id]["status"] = "cancelled"
    except Exception as exc:
        logger.error("Ошибка в ВК задании %s: %s\n%s", job_id, exc, traceback.format_exc())
        if job_id in vk_jobs:
            vk_jobs[job_id]["status"] = "error"
            vk_jobs[job_id]["error"] = str(exc)
    finally:
        stop_flags.pop(job_id, None)


@app.route("/vk_status/<job_id>")
def vk_status(job_id: str):
    """Статус задания ВК."""
    job = vk_jobs.get(job_id)
    if not job:
        return jsonify({"error": "Задание не найдено"}), 404

    response = {
        "status": job["status"],
        "progress": job.get("progress", 0),
        "total": job.get("total", 0),
        "error": job.get("error"),
    }

    if job["status"] == "completed":
        response.update({
            "filename": job.get("filename"),
            "stats": job.get("stats"),
            "preview": job.get("result_df", []),
        })
    elif job["status"] == "starting":
        response["message"] = "Задание создаётся..."
    elif job["status"] == "collecting":
        response["message"] = f"Сбор постов... ({job.get('progress', 0)}/{job.get('total', 0)})"
    elif job["status"] == "analyzing":
        response["message"] = f"Анализ постов... ({job.get('progress', 0)}/{job.get('total', 0)})"
    elif job["status"] == "cancelled":
        response["message"] = "Анализ остановлен пользователем"

    return jsonify(response)


@app.route("/stop_vk_analysis/<job_id>", methods=["POST"])
def stop_vk_analysis(job_id: str):
    """Остановка анализа ВК."""
    if job_id in vk_jobs:
        vk_jobs[job_id]["status"] = "cancelled"
        stop_flags[job_id] = True
        logger.info("ВК задание %s остановлено пользователем", job_id)
        return jsonify({"success": True})
    return jsonify({"error": "Задание не найдено"}), 404


@app.route("/vk_sources")
def get_vk_sources():
    """Получение популярных источников."""
    return jsonify({"sources": get_default_sources()})


# ==================== ОБЩИЕ МАРШРУТЫ ====================


@app.route("/download/<path:filename>")
def download_file(filename: str):
    """Безопасное скачивание файла с результатами из DOWNLOAD_FOLDER."""
    safe_name = os.path.basename(filename)
    if not safe_name or safe_name in {".", ".."}:
        return jsonify({"error": "Некорректное имя файла"}), 400

    candidate_path = os.path.join(app.config["DOWNLOAD_FOLDER"], safe_name)
    if not _is_safe_path_inside_dir(app.config["DOWNLOAD_FOLDER"], candidate_path):
        return jsonify({"error": "Доступ запрещён"}), 403

    if not os.path.isfile(candidate_path):
        return jsonify({"error": "Файл не найден"}), 404

    return send_from_directory(
        app.config["DOWNLOAD_FOLDER"],
        safe_name,
        as_attachment=True,
        download_name=safe_name,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/test_topics")
def test_topics():
    """Тестовая страница для проверки определения тем."""
    test_texts = [
        "Сегодня прошел финальный матч чемпионата мира по футболу. Сборная Бразилии одержала победу со счетом 2:1.",
        "Apple представила новый iPhone 15 с улучшенной камерой и процессором A17.",
        "В Госдуме приняли новый закон о цифровых технологиях.",
        "Вышел новый фильм Кристофера Нолана. В главных ролях снялись известные актеры.",
        "Цены на нефть выросли на фоне новостей из Саудовской Аравии.",
        "Ученые обнаружили новую экзопланету в зоне обитаемости.",
        "Врачи рекомендуют пить больше воды и заниматься спортом.",
        "В Эрмитаже открылась выставка картин импрессионистов.",
        "В центре Москвы произошло серьезное ДТП с участием трех автомобилей.",
        "Лучшие отели Турции для семейного отдыха на море.",
    ]

    results = []
    for text in test_texts:
        topic = topic_classifier.classify(text)
        results.append({
            "text": text[:50] + "...",
            "topic": topic["topic_name"],
            "confidence": topic["confidence"],
            "model": topic.get("model", ""),
        })

    return jsonify(results)


@app.route("/model_info")
def model_info():
    """Информация об используемых моделях."""
    model_type = type(topic_classifier).__name__

    info = {
        "sentiment_model": {
            "name": "ruBERT для тональности",
            "model": "blanchefort/rubert-base-cased-sentiment",
            "description": "BERT модель для анализа тональности русских текстов",
            "classes": ["positive", "negative", "neutral"],
        },
        "topic_model": {
            "name": model_type,
            "description": "Модель для классификации тематики",
            "topics": topic_classifier.get_all_topics(),
        },
    }

    if model_type == "BertTopicClassifier":
        info["topic_model"]["model"] = "Den4ikAI/ruBert-base-finetuned-russian-topic-classification"

    return jsonify(info)


@app.route("/demo_examples")
def demo_examples():
    """Примеры для демонстрации."""
    examples = [
        {
            "text": "Этот фильм просто великолепен! Актерская игра на высоте, сюжет захватывает с первых минут.",
            "expected_sentiment": "positive",
            "expected_topic": "entertainment",
        },
        {
            "text": "Ужасный матч, наша команда провалилась. Защита никакая, вратарь пропустил три глупых гола.",
            "expected_sentiment": "negative",
            "expected_topic": "sports",
        },
        {
            "text": "В Госдуме обсуждают новый законопроект о цифровых технологиях. Депутаты планируют принять его до конца месяца.",
            "expected_sentiment": "neutral",
            "expected_topic": "politics",
        },
        {
            "text": "Apple представила новый iPhone с потрясающей камерой и невероятной производительностью.",
            "expected_sentiment": "positive",
            "expected_topic": "technology",
        },
        {
            "text": "Ученые из МГУ разработали новый метод лечения рака с помощью наночастиц.",
            "expected_sentiment": "positive",
            "expected_topic": "science",
        },
    ]
    return jsonify({"examples": examples})


@app.route("/batch_status")
def batch_status():
    """Статус всех заданий Excel."""
    batch_analyzer.cleanup_old_jobs()

    return jsonify({
        "active_jobs": len(batch_analyzer.jobs),
        "jobs": [
            {
                "id": j["id"],
                "status": j["status"],
                "progress": f"{j['progress']}/{j['total']}",
                "filename": j["original_filename"],
            }
            for j in batch_analyzer.jobs.values()
        ],
    })


@app.route("/vk_jobs_status")
def vk_jobs_status():
    """Статус всех заданий ВК."""
    current_time = time.time()
    to_delete = [
        job_id
        for job_id, job in vk_jobs.items()
        if current_time - job.get("created_at", 0) > 3600
    ]
    for job_id in to_delete:
        del vk_jobs[job_id]

    return jsonify({
        "active_jobs": len(vk_jobs),
        "jobs": [
            {
                "id": j["id"],
                "status": j["status"],
                "progress": f"{j.get('progress', 0)}/{j.get('total', 0)}",
            }
            for j in vk_jobs.values()
        ],
    })


# ==================== ЗАПУСК ====================


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    debug_mode = _parse_bool(os.getenv("FLASK_DEBUG"), default=False)
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))

    app.run(debug=debug_mode, host=host, port=port, threaded=True)