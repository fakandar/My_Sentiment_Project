import logging
import os
import time
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import column_index_from_string
from openpyxl.utils import get_column_letter as get_excel_letter
import pandas as pd
from werkzeug.utils import secure_filename

logger = logging.getLogger(__name__)


class ExcelProcessor:
    """Обработка Excel/CSV файлов, пакетный анализ текстов и экспорт отчётов."""

    def __init__(self, sentiment_analyzer, topic_classifier):
        self.sentiment_analyzer = sentiment_analyzer
        self.topic_classifier = topic_classifier
        self.allowed_extensions = {"xlsx", "xls", "csv"}
        self.sentiment_colors = {
            "positive": "E2F0D9",
            "negative": "FCE4D6",
            "neutral": "FFF2CC",
        }

    def get_column_letter(self, index: int) -> str:
        try:
            return get_excel_letter(index + 1)
        except (TypeError, ValueError):
            if index < 26:
                return chr(65 + index)
            first = chr(65 + (index // 26) - 1)
            second = chr(65 + (index % 26))
            return first + second

    def letter_to_index(self, letter: str) -> int:
        cleaned = str(letter).strip().upper()
        try:
            return column_index_from_string(cleaned) - 1
        except (TypeError, ValueError):
            result = 0
            for i, char in enumerate(reversed(cleaned)):
                result += (ord(char) - 64) * (26 ** i)
            return result - 1

    def allowed_file(self, filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in self.allowed_extensions

    def read_excel(
        self,
        filepath: str,
        sheet_name: int | str = 0,
        column_name: str | None = None,
        column_index: int = 0,
    ) -> tuple[pd.DataFrame, list[Any], str]:
        try:
            if filepath.lower().endswith(".csv"):
                df = pd.read_csv(filepath, encoding="utf-8")
            else:
                df = pd.read_excel(filepath, sheet_name=sheet_name, engine="openpyxl")

            if df.empty or len(df.columns) == 0:
                raise ValueError("Файл не содержит данных или колонок")

            if column_name and column_name in df.columns:
                selected_col = column_name
            elif 0 <= column_index < len(df.columns):
                selected_col = df.columns[column_index]
            else:
                selected_col = df.columns[0]

            texts = df[selected_col].dropna().tolist()
            return df, texts, str(selected_col)
        except Exception as exc:
            logger.error("Ошибка чтения файла %s: %s", filepath, exc)
            raise RuntimeError(f"Ошибка чтения файла: {exc}") from exc

    def analyze_batch(self, texts: list[Any], progress_callback=None) -> list[dict[str, Any]]:
        """Пакетный анализ текстов с поддержкой отмены через callback."""
        results: list[dict[str, Any]] = []
        total = len(texts)

        for i, raw_text in enumerate(texts):
            if progress_callback:
                progress_callback(i + 1, total)

            text = str(raw_text) if pd.notna(raw_text) else ""
            try:
                if len(text.strip()) < 3:
                    results.append({
                        "text": text,
                        "sentiment": "neutral",
                        "topic_name": "Другое",
                        "error": "Текст слишком короткий",
                    })
                else:
                    sentiment_result = self.sentiment_analyzer.analyze(text)
                    topic_result = self.topic_classifier.classify(text)
                    results.append({
                        "text": text,
                        "sentiment": sentiment_result.get("sentiment", "neutral"),
                        "topic_name": topic_result.get("topic_name", "Другое"),
                    })
            except Exception as exc:
                if exc.__class__.__name__ == "_JobCancelledError" or str(exc) == "Analysis stopped by user":
                    logger.info("Анализ остановлен по запросу пользователя на строке %d", i)
                    raise
                logger.warning("Ошибка анализа текста на строке %d: %s", i, exc)
                results.append({
                    "text": text,
                    "sentiment": "neutral",
                    "topic_name": "Другое",
                    "error": str(exc),
                })

        return results

    def create_result_dataframe(
        self,
        original_df: pd.DataFrame,
        texts_column: str,
        results: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """Формирует результирующий DataFrame с колонками тональности и тематики."""
        analyzed_count = len(results)
        result_df = original_df.iloc[:analyzed_count].copy()
        logger.info("Создание DataFrame: проанализировано %d из %d строк", analyzed_count, len(original_df))

        result_df["Тональность"] = [r["sentiment"] for r in results]
        result_df["Тематика"] = [r["topic_name"] for r in results]
        return result_df

    def save_to_excel(
        self,
        df: pd.DataFrame,
        original_filename: str,
        output_dir: str = "downloads",
    ) -> tuple[str, str]:
        os.makedirs(output_dir, exist_ok=True)

        base_name = secure_filename(original_filename) or "result"
        name_without_ext = os.path.splitext(base_name)[0]
        output_filename = f"{name_without_ext}_analyzed_{int(time.time())}.xlsx"
        output_path = os.path.join(output_dir, output_filename)

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Результаты анализа", index=False)
            worksheet = writer.sheets["Результаты анализа"]
            self._format_excel(worksheet, df)

        return output_path, output_filename

    def _format_excel(self, worksheet, df: pd.DataFrame) -> None:
        """Компактное форматирование результирующего листа Excel."""
        header_font = Font(bold=True, color="FFFFFF", size=10)
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=False)

        border = Border(
            left=Side(style="thin"),
            right=Side(style="thin"),
            top=Side(style="thin"),
            bottom=Side(style="thin"),
        )

        data_font = Font(size=9)
        data_alignment = Alignment(horizontal="left", vertical="center", wrap_text=False)

        for col_idx in range(1, len(df.columns) + 1):
            cell = worksheet.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
            cell.border = border

        worksheet.row_dimensions[1].height = 18

        for col_idx, col_name in enumerate(df.columns, start=1):
            col_letter = get_excel_letter(col_idx)
            col_str = str(col_name)
            default_width = 12

            if col_letter == "D":
                width = 30
            elif "Тональность" in col_str:
                width = 14
            elif "Тематика" in col_str:
                width = 18
            elif "Уверенность" in col_str:
                width = 12
            elif "Эмодзи" in col_str:
                width = 8
            elif "Альтернативные" in col_str:
                width = 20
            else:
                max_length = 0
                for row in worksheet.iter_rows(
                    min_row=2,
                    max_row=min(10, worksheet.max_row),
                    min_col=col_idx,
                    max_col=col_idx,
                ):
                    for cell in row:
                        if cell.value is not None:
                            max_length = max(max_length, len(str(cell.value)))
                width = min(max(max_length + 2, default_width), 18)

            worksheet.column_dimensions[col_letter].width = width

        for row_idx, row in enumerate(worksheet.iter_rows(min_row=2, max_row=worksheet.max_row), start=2):
            worksheet.row_dimensions[row_idx].height = 15
            for col_idx, cell in enumerate(row, start=1):
                cell.font = data_font
                cell.alignment = data_alignment
                cell.border = border

                if df.columns[col_idx - 1] == "Тональность":
                    sentiment_val = str(cell.value)
                    fill_hex = self.sentiment_colors.get(sentiment_val)
                    if fill_hex:
                        cell.fill = PatternFill(start_color=fill_hex, end_color=fill_hex, fill_type="solid")

        if worksheet.dimensions:
            worksheet.auto_filter.ref = worksheet.dimensions
        worksheet.freeze_panes = "A2"
        logger.debug("Excel-таблица отформатирована (%d строк)", len(df))


class BatchAnalyzer:
    """Менеджер фоновых заданий пакетного анализа."""

    def __init__(self, excel_processor: ExcelProcessor):
        self.excel_processor = excel_processor
        self.jobs: dict[str, dict[str, Any]] = {}
        self.job_counter = 0

    def create_job(self, filepath: str, original_filename: str, column_info: dict[str, Any]) -> str:
        job_id = f"job_{int(time.time())}_{self.job_counter}"
        self.job_counter += 1

        self.jobs[job_id] = {
            "id": job_id,
            "filepath": filepath,
            "original_filename": original_filename,
            "column_info": column_info,
            "status": "pending",
            "progress": 0,
            "total": 0,
            "result_path": None,
            "result_filename": None,
            "error": None,
            "created_at": time.time(),
        }
        return job_id

    def update_job_progress(self, job_id: str, current: int, total: int) -> None:
        if job_id in self.jobs:
            self.jobs[job_id]["progress"] = current
            self.jobs[job_id]["total"] = total
            self.jobs[job_id]["status"] = "processing"

    def complete_job(self, job_id: str, result_path: str, result_filename: str) -> None:
        if job_id in self.jobs:
            self.jobs[job_id]["status"] = "completed"
            self.jobs[job_id]["progress"] = self.jobs[job_id]["total"]
            self.jobs[job_id]["result_path"] = result_path
            self.jobs[job_id]["result_filename"] = result_filename

    def fail_job(self, job_id: str, error: str) -> None:
        if job_id in self.jobs:
            self.jobs[job_id]["status"] = "error"
            self.jobs[job_id]["error"] = str(error)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id)

    def cleanup_old_jobs(self, max_age: int = 3600) -> None:
        current_time = time.time()
        to_delete = [
            job_id
            for job_id, job in self.jobs.items()
            if current_time - job["created_at"] > max_age
        ]

        for job_id in to_delete:
            job = self.jobs.pop(job_id, None)
            if not job:
                continue
            for file_key in ("filepath", "result_path"):
                path = job.get(file_key)
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError as exc:
                        logger.warning("Не удалось удалить старый файл %s: %s", path, exc)