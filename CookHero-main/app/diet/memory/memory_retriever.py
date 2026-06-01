"""Dynamic memory retrieval for agent context building."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from app.diet.database.repository import diet_repository
from app.diet.memory.context_formatter import context_formatter
from app.diet.memory.intent_classifier import DietMemoryIntentClassifier
from app.diet.memory.memory_cache import diet_memory_cache
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.schemas import RetrievedMemory
from app.diet.memory.semantic_memory_store import semantic_memory_store


class MemoryRetriever:
    def __init__(self) -> None:
        self.intent_classifier = DietMemoryIntentClassifier()

    async def get_today_summary(self, user_id: str, target_date: date) -> dict | None:
        cache_key = diet_memory_cache.today_context_key(user_id, target_date)
        cached = await diet_memory_cache.get_json(cache_key)
        if cached:
            return {"summary_date": target_date.isoformat(), **cached}
        return await diet_repository.get_daily_summary(user_id, target_date)

    async def get_today_logs(self, user_id: str, target_date: date) -> list[dict]:
        from app.diet.service import diet_service

        return await diet_service.get_logs_by_date(user_id, target_date)

    async def retrieve_memory_events(
        self, *, user_id: str, message: str, intent: str, limit: int = 8
    ) -> list[dict]:
        if intent == "general_chat":
            return []
        memory_types = None
        if intent == "recipe_query":
            memory_types = ["restriction", "health_goal", "explicit_preference"]
        elif intent == "preference_query":
            memory_types = ["restriction", "explicit_preference", "health_goal", "diet_pattern"]
        elif intent == "meal_recommendation":
            memory_types = ["restriction", "explicit_preference", "health_goal", "diet_pattern", "nutrition_issue"]

        events = await memory_repository.search_active_events(
            user_id=user_id,
            memory_types=memory_types,
            limit=max(limit * 2, 10),
            query_text=self._extract_query_text(message, intent),
        )
        scored = [
            self._score_event(event.to_dict(), message=message)
            for event in events
            if self._include_event(event.to_dict(), intent)
        ]
        scored.sort(key=lambda item: item["final_score"], reverse=True)
        selected = scored[:limit]
        await memory_repository.increment_usage([item["id"] for item in selected])
        return selected

    async def retrieve_semantic_memories(
        self, *, user_id: str, message: str, intent: str, limit: int = 5
    ) -> list[dict]:
        if intent in {"general_chat", "today_log_query"}:
            return []
        results = await semantic_memory_store.search(user_id=user_id, query=message, limit=limit)
        filtered = []
        for item in results:
            expires_at = item.get("expires_at") or 0
            if expires_at and expires_at < int(datetime.utcnow().timestamp()):
                continue
            filtered.append(item)
        return filtered[:limit]

    async def retrieve_week_plan(self, user_id: str, intent: str, target_date: date) -> list[dict]:
        if intent not in {"meal_recommendation", "plan_query", "weekly_analysis"}:
            return []
        week_start = target_date - timedelta(days=target_date.weekday())
        meals = await diet_repository.get_plan_meals_by_week(user_id, week_start)
        return [meal.to_dict() for meal in meals]

    async def retrieve_trends(self, user_id: str, intent: str) -> list[dict]:
        if intent not in {"meal_recommendation", "weekly_analysis"}:
            return []
        trends = await diet_repository.list_recent_nutrition_trends(user_id, limit=5)
        return [trend.to_dict() for trend in trends[:3]]

    async def retrieve_trends_with_limit(
        self,
        user_id: str,
        *,
        limit: int = 5,
    ) -> list[dict]:
        trends = await diet_repository.list_recent_nutrition_trends(user_id, limit=limit)
        return [trend.to_dict() for trend in trends[:limit]]

    async def retrieve_weekly_report(self, user_id: str, intent: str, target_date: date) -> dict | None:
        if intent != "weekly_analysis":
            return None
        week_start = target_date - timedelta(days=target_date.weekday())
        report = await diet_repository.get_weekly_report(user_id, week_start)
        return report.to_dict() if report else None

    async def retrieve_weekly_reports_in_range(
        self,
        user_id: str,
        *,
        start_date: date,
        end_date: date,
    ) -> list[dict]:
        reports: list[dict] = []
        seen_week_starts: set[str] = set()
        cursor = start_date - timedelta(days=start_date.weekday())
        final_week = end_date - timedelta(days=end_date.weekday())

        while cursor <= final_week:
            report = await diet_repository.get_weekly_report(user_id, cursor)
            if report:
                payload = report.to_dict()
                week_start_date = str(payload.get("week_start_date") or cursor.isoformat())
                if week_start_date not in seen_week_starts:
                    seen_week_starts.add(week_start_date)
                    reports.append(payload)
            cursor += timedelta(days=7)
        return reports

    async def retrieve_daily_summaries(
        self,
        user_id: str,
        *,
        start_date: date,
        end_date: date,
    ) -> tuple[list[dict], list[str]]:
        summaries: list[dict] = []
        missing_days: list[str] = []
        cursor = start_date

        while cursor <= end_date:
            summary = await self.get_today_summary(user_id, cursor)
            if summary:
                summaries.append(summary)
            else:
                missing_days.append(cursor.isoformat())
            cursor += timedelta(days=1)
        return summaries, missing_days

    async def retrieve_profile(self, user_id: str, intent: str) -> dict | None:
        if intent == "general_chat":
            return None
        profile = await diet_repository.get_user_preference(user_id)
        return profile.to_dict() if profile else None

    def build_context_sources(
        self,
        *,
        intent: str,
        today_summary: dict | None,
        week_plan: list[dict],
        profile: dict | None,
        trends: list[dict],
        memory_events: list[dict],
        semantic_memories: list[dict],
        weekly_report: dict | None,
    ) -> list[dict]:
        sources = [{"type": "intent", "value": intent}]
        if today_summary:
            sources.append({"type": "diet_daily_summary", "date": today_summary.get("summary_date") or today_summary.get("date")})
        if week_plan:
            sources.append({"type": "diet_plan", "count": len(week_plan)})
        if profile and profile.get("profile_summary"):
            sources.append({"type": "diet_profile", "profile_version": profile.get("profile_version")})
        if trends:
            sources.append({"type": "nutrition_trends", "count": len(trends)})
        if memory_events:
            sources.append({"type": "memory_events", "count": len(memory_events)})
        if semantic_memories:
            sources.append({"type": "semantic_memory", "count": len(semantic_memories)})
        if weekly_report:
            sources.append({"type": "weekly_report", "week_start_date": weekly_report.get("week_start_date")})
        return sources

    @staticmethod
    def build_diet_context_text(
        *,
        today_summary: dict | None,
        today_logs: list[dict],
        week_plan: list[dict],
        profile: dict | None,
        trends: list[dict],
        memory_events: list[dict],
        semantic_memories: list[dict],
        weekly_report: dict | None,
    ) -> str:
        parts = []
        if today_summary:
            parts.append("## 今日饮食摘要\n" + context_formatter.format_today_summary(today_summary))
        if today_logs:
            parts.append("## 今日餐次明细\n" + context_formatter.format_today_logs(today_logs))
        if week_plan:
            parts.append("## 本周计划\n" + context_formatter.format_week_plan(week_plan))
        if profile and profile.get("profile_summary"):
            parts.append("## 长期饮食画像\n" + str(profile.get("profile_summary")))
        if trends:
            parts.append("## 营养趋势\n" + context_formatter.format_trends(trends))
        if weekly_report and weekly_report.get("summary"):
            parts.append("## 周报摘要\n" + str(weekly_report["summary"]))
        if memory_events:
            parts.append("## 事件型记忆\n" + context_formatter.format_memory_events(memory_events))
        if semantic_memories:
            parts.append("## 语义记忆\n" + context_formatter.format_semantic_memories(semantic_memories))
        return "\n\n".join(part for part in parts if part.strip())

    @staticmethod
    def _extract_query_text(message: str, intent: str) -> str:
        if intent == "meal_recommendation":
            return "减脂 忌口 偏好 推荐"
        if intent == "preference_query":
            return "偏好 忌口 限制"
        return message

    @staticmethod
    def _include_event(event: dict, intent: str) -> bool:
        if intent == "recipe_query" and event.get("memory_type") not in {"restriction", "health_goal", "explicit_preference"}:
            return False
        if event.get("status") != "active":
            return False
        if event.get("confidence", 0) < 0.35:
            return False
        return True

    @staticmethod
    def _score_event(event: dict, message: str) -> dict:
        text = f"{event.get('content', '')} {event.get('normalized_key', '')}"
        relevance_score = 1.0 if any(token and token in text for token in message.split()) else 0.55
        importance_score = min((event.get("importance") or 0) / 10, 1.0)
        confidence_score = min(event.get("confidence") or 0, 1.0)
        updated_at = event.get("updated_at") or event.get("created_at")
        recency_score = 0.7
        if updated_at:
            try:
                dt = datetime.fromisoformat(str(updated_at))
                age_days = max((datetime.utcnow() - dt).days, 0)
                recency_score = max(0.1, 1 - age_days / 180)
            except ValueError:
                recency_score = 0.5
        usage_score = min((event.get("use_count") or 0) / 20, 1.0)
        final_score = (
            relevance_score * 0.45
            + importance_score * 0.25
            + recency_score * 0.15
            + confidence_score * 0.10
            + usage_score * 0.05
        )
        event["relevance_score"] = round(relevance_score, 4)
        event["recency_score"] = round(recency_score, 4)
        event["usage_score"] = round(usage_score, 4)
        event["final_score"] = round(final_score, 4)
        return event


memory_retriever = MemoryRetriever()
