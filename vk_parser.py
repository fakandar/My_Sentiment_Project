from datetime import datetime, timedelta
import logging
import time
from typing import Any, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_GROUPS = [
    "rt_russian", "rian_ru", "tassagency", "izvestia", "kommersant",
    "sportweek", "championat", "sportexpress", "eurosport_ru",
    "mdk", "borshch_info", "oldlentach", "the_chor",
    "tproger", "habr", "geekcity", "itmozg",
    "novostiphoto", "lentach", "fastmedia", "meduzaproject",
    "life_ru", "rbc", "gazeta_ru", "mk_ru",
]

DEFAULT_HASHTAGS = [
    "новости", "спорт", "технологии", "кино", "музыка", "наука", "политика", "бизнес",
]


def get_default_sources() -> dict[str, list[str]]:
    """Возвращает список источников ВК по умолчанию."""
    return {
        "groups": list(DEFAULT_GROUPS),
        "hashtags": list(DEFAULT_HASHTAGS),
    }


class VKParser:
    """Парсер постов ВКонтакте через VK API."""

    def __init__(self, access_token: Optional[str] = None, api_version: str = "5.131"):
        self.base_url = "https://api.vk.com/method/"
        self.version = api_version
        self.access_token = access_token
        self.session = requests.Session()

    def _call_api(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = {"access_token": self.access_token, "v": self.version, **params}
        response = self.session.get(f"{self.base_url}{method}", params=payload, timeout=15)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            err = data["error"]
            raise RuntimeError(f"VK API error {err.get('error_code')}: {err.get('error_msg')}")
        return data.get("response", {})

    def collect_all_posts(self, days: int = 7, max_posts: int = 500, progress_callback=None) -> pd.DataFrame:
        if not self.access_token:
            logger.warning("Не указан токен доступа ВК")
            return pd.DataFrame(columns=["text", "date", "url"])

        all_posts: list[dict[str, str]] = []
        groups_limit = min(len(DEFAULT_GROUPS), max(1, max_posts // 7))
        hashtags_limit = min(len(DEFAULT_HASHTAGS), max(1, max_posts // 15))
        selected_groups = DEFAULT_GROUPS[:groups_limit]
        selected_hashtags = DEFAULT_HASHTAGS[:hashtags_limit]
        total_sources = len(selected_groups) + len(selected_hashtags)
        current_source = 0

        logger.info("Начинаем сбор постов ВК из %d источников...", total_sources)

        for group in selected_groups:
            current_source += 1
            if progress_callback:
                progress_callback(current_source, total_sources, f"Группа: {group}")
            try:
                posts = self._get_group_posts(group, count=min(20, max(1, max_posts // max(1, groups_limit))))
                if posts:
                    all_posts.extend(posts)
                time.sleep(0.3)
            except Exception as exc:
                logger.warning("Ошибка при сборе группы %s: %s", group, exc)

        for hashtag in selected_hashtags:
            current_source += 1
            if progress_callback:
                progress_callback(current_source, total_sources, f"Хэштег: #{hashtag}")
            try:
                posts = self._search_by_hashtag(hashtag, days=days, count=min(20, max(1, max_posts // max(1, hashtags_limit))))
                if posts:
                    all_posts.extend(posts)
                time.sleep(0.3)
            except Exception as exc:
                logger.warning("Ошибка при сборе по хэштегу #%s: %s", hashtag, exc)

        unique_posts: list[dict[str, str]] = []
        seen_texts: set[str] = set()
        for post in all_posts:
            txt = post.get("text", "")
            if txt and len(txt.strip()) > 10 and txt not in seen_texts:
                seen_texts.add(txt)
                unique_posts.append(post)

        logger.info("Собрано уникальных постов ВК: %d", len(unique_posts))
        if not unique_posts:
            return pd.DataFrame(columns=["text", "date", "url"])

        df = pd.DataFrame(unique_posts)
        return df[["text", "date", "url"]]

    def _get_group_posts(self, group_id: str, count: int = 20) -> list[dict[str, str]]:
        owner_id = self._get_group_id(group_id)
        if not owner_id:
            return []

        response = self._call_api(
            "wall.get",
            {
                "owner_id": owner_id,
                "count": min(count, 100),
                "extended": 1,
            },
        )
        items = response.get("items", [])
        return [self._format_post(item) for item in items]

    def _search_by_hashtag(self, hashtag: str, days: int = 7, count: int = 20) -> list[dict[str, str]]:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=max(1, days))

        response = self._call_api(
            "newsfeed.search",
            {
                "q": f"#{hashtag}",
                "count": min(count, 200),
                "start_time": int(start_date.timestamp()),
                "end_time": int(end_date.timestamp()),
                "extended": 1,
            },
        )
        items = response.get("items", [])
        return [self._format_post(item) for item in items]

    def _get_group_id(self, screen_name: str) -> Optional[str]:
        try:
            response = self._call_api("utils.resolveScreenName", {"screen_name": screen_name})
            if isinstance(response, dict) and response.get("object_id"):
                return f"-{response['object_id']}"
        except Exception as exc:
            logger.debug("Не удалось разрешить screen_name '%s': %s", screen_name, exc)
        return None

    def _format_post(self, post: dict[str, Any]) -> dict[str, str]:
        text = str(post.get("text", "") or "")
        copy_history = post.get("copy_history")
        if isinstance(copy_history, list) and copy_history:
            copy_text = str(copy_history[0].get("text", "") or "")
            if copy_text:
                text = f"{text}\n\n[Репост]: {copy_text}".strip()

        ts = int(post.get("date", 0) or 0)
        dt = datetime.fromtimestamp(ts) if ts > 0 else datetime.now()

        return {
            "text": text[:1000],
            "date": dt.strftime("%Y-%m-%d %H:%M"),
            "url": f"https://vk.com/wall{post.get('owner_id')}_{post.get('id')}",
        }


class VKAnalyzer:
    """Анализатор постов ВК с выгрузкой в Excel."""

    def __init__(self, vk_parser: VKParser, sentiment_analyzer, topic_classifier):
        self.vk_parser = vk_parser
        self.sentiment_analyzer = sentiment_analyzer
        self.topic_classifier = topic_classifier

    def analyze_posts(self, posts_df: pd.DataFrame, progress_callback=None) -> pd.DataFrame:
        if posts_df is None or len(posts_df) == 0:
            return posts_df

        df = posts_df.copy()
        df["sentiment"] = ""
        df["topic"] = ""
        total = len(df)

        for position, (idx, row) in enumerate(df.iterrows(), start=1):
            try:
                raw_text = row.get("text", "")
                text = str(raw_text) if pd.notna(raw_text) else ""

                if len(text.strip()) < 10:
                    df.at[idx, "sentiment"] = "neutral"
                    df.at[idx, "topic"] = "Другое"
                else:
                    sentiment_res = self.sentiment_analyzer.analyze(text)
                    topic_res = self.topic_classifier.classify(text)
                    df.at[idx, "sentiment"] = sentiment_res.get("sentiment", "neutral")
                    df.at[idx, "topic"] = topic_res.get("topic_name", "Другое")
            except Exception as exc:
                logger.warning("Ошибка анализа поста (индекс %s): %s", idx, exc)
                df.at[idx, "sentiment"] = "neutral"
                df.at[idx, "topic"] = "Другое"

            if progress_callback:
                progress_callback(position, total)

        return df

    def get_statistics(self, df: pd.DataFrame) -> dict[str, Any]:
        if df is None or len(df) == 0 or "sentiment" not in df.columns:
            return {
                "total_posts": 0,
                "sentiment_distribution": {"positive": 0, "negative": 0, "neutral": 0},
            }

        counts = df["sentiment"].value_counts()
        return {
            "total_posts": int(len(df)),
            "sentiment_distribution": {
                "positive": int(counts.get("positive", 0)),
                "negative": int(counts.get("negative", 0)),
                "neutral": int(counts.get("neutral", 0)),
            },
        }

    def generate_report(self, df: pd.DataFrame, output_dir: str = "downloads") -> str:
        import os

        os.makedirs(output_dir, exist_ok=True)
        report_df = df.copy()
        report_df["analysis_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if "date" in report_df.columns:
            report_df = report_df.sort_values("date", ascending=False)

        filename = f"vk_analysis_{int(time.time())}.xlsx"
        filepath = os.path.join(output_dir, filename)

        with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
            report_df.to_excel(writer, sheet_name="Посты", index=False)
            stats = self.get_statistics(report_df)
            stats_df = pd.DataFrame([
                {"metric": "Всего постов", "value": stats["total_posts"]},
                {"metric": "Позитивных", "value": stats["sentiment_distribution"]["positive"]},
                {"metric": "Негативных", "value": stats["sentiment_distribution"]["negative"]},
                {"metric": "Нейтральных", "value": stats["sentiment_distribution"]["neutral"]},
            ])
            stats_df.to_excel(writer, sheet_name="Статистика", index=False)

        logger.info("Отчёт ВК сохранён: %s", filepath)
        return filename