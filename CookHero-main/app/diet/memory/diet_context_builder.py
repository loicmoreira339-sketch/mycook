"""Dynamic context builder for diet-aware agent conversations."""

from __future__ import annotations

from datetime import date

from app.diet.memory.context_packer import context_packer
from app.diet.memory.context_profiles import (
    DIET_HISTORY_AUDIT_CONTEXT,
    MAIN_AGENT_CONTEXT,
    MEAL_PLAN_RESEARCH_CONTEXT,
    ContextActor,
    get_context_profile,
    resolve_context_profile_name,
)
from app.diet.memory.memory_retriever import memory_retriever
from app.diet.memory.schemas import ContextSection, DietMemoryContext


class DietMemoryContextBuilder:
    async def build(
        self,
        *,
        user_id: str,
        current_message: str,
        session_id: str | None = None,
        recent_messages: list[dict] | None = None,
        actor: str = ContextActor.MAIN_AGENT,
        context_profile: str | None = None,
        intent_override: str | None = None,
        date_range: tuple[date, date] | None = None,
        budget: int | None = None,
    ) -> DietMemoryContext:
        intent = intent_override or memory_retriever.intent_classifier.classify(current_message)
        today = date.today()
        active_profile_name = resolve_context_profile_name(actor, context_profile)
        profile_config = get_context_profile(actor, active_profile_name)
        packing_budget = budget or profile_config.budget

        range_start, range_end = date_range if date_range else (today, today)
        date_range_payload = {"start_date": range_start.isoformat(), "end_date": range_end.isoformat()}

        profile = (
            await memory_retriever.retrieve_profile(user_id, intent)
            if profile_config.include_profile_summary
            else None
        )
        today_summary = await self._resolve_today_summary(
            user_id=user_id,
            intent=intent,
            today=today,
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        today_logs = await self._resolve_today_logs(
            user_id=user_id,
            intent=intent,
            today=today,
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        week_plan = await self._resolve_week_plan(
            user_id=user_id,
            intent=intent,
            today=today,
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        trends = await self._resolve_trends(
            user_id=user_id,
            intent=intent,
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        weekly_report, weekly_reports = await self._resolve_weekly_reports(
            user_id=user_id,
            intent=intent,
            today=today,
            date_range=(range_start, range_end),
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        daily_summaries, missing_days = await self._resolve_daily_summaries(
            user_id=user_id,
            date_range=(range_start, range_end),
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        memory_events = await self._resolve_memory_events(
            user_id=user_id,
            message=current_message,
            intent=intent,
            profile_name=active_profile_name,
            profile_config=profile_config,
        )
        semantic_memories = await self._resolve_semantic_memories(
            user_id=user_id,
            message=current_message,
            intent=intent,
            profile_name=active_profile_name,
            profile_config=profile_config,
        )

        context_sources = self._build_context_sources(
            intent=intent,
            actor=actor,
            profile_name=active_profile_name,
            today_summary=today_summary,
            week_plan=week_plan,
            profile=profile,
            trends=trends,
            memory_events=memory_events,
            semantic_memories=semantic_memories,
            weekly_report=weekly_report,
            weekly_reports=weekly_reports,
            daily_summaries=daily_summaries,
            date_range=date_range_payload,
        )
        sections = self._build_sections(
            intent=intent,
            actor=actor,
            profile_name=active_profile_name,
            profile=profile,
            today_summary=today_summary,
            today_logs=today_logs,
            week_plan=week_plan,
            trends=trends,
            weekly_report=weekly_report,
            weekly_reports=weekly_reports,
            daily_summaries=daily_summaries,
            missing_days=missing_days,
            memory_events=memory_events,
            semantic_memories=semantic_memories,
            context_sources=context_sources,
        )

        packed = context_packer.pack(
            static_messages=[],
            dynamic_sections=sections,
            recent_messages=(recent_messages or []) if profile_config.include_recent_messages else [],
            current_message=current_message,
            budget=packing_budget,
        )

        return DietMemoryContext(
            intent=intent,
            user_id=user_id,
            session_id=session_id,
            message=current_message,
            actor=actor,
            context_profile=active_profile_name,
            date_range=date_range_payload,
            today_summary=today_summary,
            today_logs=today_logs,
            week_plan=week_plan,
            profile=profile,
            profile_summary=(profile or {}).get("profile_summary") if profile else None,
            trends=trends,
            weekly_report=weekly_report,
            daily_summaries=daily_summaries,
            missing_days=missing_days,
            memory_events=memory_events,
            semantic_memories=semantic_memories,
            context_sources=packed.context_sources or context_sources,
            diet_context_text=packed.packed_context_text,
            truncated_sections=packed.truncated_sections,
            token_estimate=packed.token_estimate,
        )

    async def _resolve_today_summary(
        self,
        *,
        user_id: str,
        intent: str,
        today: date,
        profile_name: str,
        profile_config,
    ) -> dict | None:
        if not profile_config.include_today_summary:
            return None
        if profile_name == MEAL_PLAN_RESEARCH_CONTEXT:
            return None
        return await memory_retriever.get_today_summary(user_id, today)

    async def _resolve_today_logs(
        self,
        *,
        user_id: str,
        intent: str,
        today: date,
        profile_name: str,
        profile_config,
    ) -> list[dict]:
        include_raw_logs = profile_config.include_raw_logs
        if include_raw_logs is False or include_raw_logs == "aggregated_only":
            return []
        if profile_name == MEAL_PLAN_RESEARCH_CONTEXT:
            return []
        if include_raw_logs == "only_when_needed" and intent not in {
            "today_log_query",
            "meal_recommendation",
            "weekly_analysis",
        }:
            return []
        return await memory_retriever.get_today_logs(user_id, today)

    async def _resolve_week_plan(
        self,
        *,
        user_id: str,
        intent: str,
        today: date,
        profile_name: str,
        profile_config,
    ) -> list[dict]:
        if not profile_config.include_week_plan:
            return []
        if profile_name in {MEAL_PLAN_RESEARCH_CONTEXT, DIET_HISTORY_AUDIT_CONTEXT}:
            return await memory_retriever.retrieve_week_plan(user_id, "weekly_analysis", today)
        return await memory_retriever.retrieve_week_plan(user_id, intent, today)

    async def _resolve_trends(
        self,
        *,
        user_id: str,
        intent: str,
        profile_name: str,
        profile_config,
    ) -> list[dict]:
        if not profile_config.include_trends:
            return []
        limit = 3 if profile_config.include_trends == "small" else 5
        if profile_name in {MEAL_PLAN_RESEARCH_CONTEXT, DIET_HISTORY_AUDIT_CONTEXT}:
            return await memory_retriever.retrieve_trends_with_limit(user_id, limit=limit)
        if profile_config.include_trends == "small":
            return await memory_retriever.retrieve_trends(user_id, intent)
        return await memory_retriever.retrieve_trends_with_limit(user_id, limit=limit)

    async def _resolve_weekly_reports(
        self,
        *,
        user_id: str,
        intent: str,
        today: date,
        date_range: tuple[date, date],
        profile_name: str,
        profile_config,
    ) -> tuple[dict | None, list[dict]]:
        if not profile_config.include_weekly_reports:
            return None, []
        if profile_name == DIET_HISTORY_AUDIT_CONTEXT:
            reports = await memory_retriever.retrieve_weekly_reports_in_range(
                user_id,
                start_date=date_range[0],
                end_date=date_range[1],
            )
            return (reports[0] if reports else None), reports
        report = await memory_retriever.retrieve_weekly_report(user_id, intent, today)
        return report, ([report] if report else [])

    async def _resolve_daily_summaries(
        self,
        *,
        user_id: str,
        date_range: tuple[date, date],
        profile_name: str,
        profile_config,
    ) -> tuple[list[dict], list[str]]:
        if not profile_config.include_daily_summaries:
            return [], []
        if profile_name != DIET_HISTORY_AUDIT_CONTEXT:
            return [], []
        return await memory_retriever.retrieve_daily_summaries(
            user_id,
            start_date=date_range[0],
            end_date=date_range[1],
        )

    async def _resolve_memory_events(
        self,
        *,
        user_id: str,
        message: str,
        intent: str,
        profile_name: str,
        profile_config,
    ) -> list[dict]:
        if not profile_config.include_important_events:
            return []
        limit = 10 if profile_name == DIET_HISTORY_AUDIT_CONTEXT else 8
        events = await memory_retriever.retrieve_memory_events(
            user_id=user_id,
            message=message,
            intent=intent,
            limit=limit,
        )
        if profile_name != MEAL_PLAN_RESEARCH_CONTEXT:
            return events

        allowed_types: set[str] = set()
        if profile_config.include_restrictions:
            allowed_types.update({"restriction", "allergy"})
        if profile_config.include_health_goals:
            allowed_types.update({"health_goal", "nutrition_issue"})
        if profile_config.include_preferences:
            allowed_types.update({"explicit_preference", "diet_pattern"})
        if not allowed_types:
            return events
        return [event for event in events if event.get("memory_type") in allowed_types]

    async def _resolve_semantic_memories(
        self,
        *,
        user_id: str,
        message: str,
        intent: str,
        profile_name: str,
        profile_config,
    ) -> list[dict]:
        if not profile_config.include_semantic_memories:
            return []
        semantic_intent = intent
        if profile_name == MEAL_PLAN_RESEARCH_CONTEXT and intent == "general_chat":
            semantic_intent = "meal_recommendation"
        return await memory_retriever.retrieve_semantic_memories(
            user_id=user_id,
            message=message,
            intent=semantic_intent,
        )

    def _build_context_sources(
        self,
        *,
        intent: str,
        actor: str,
        profile_name: str,
        today_summary: dict | None,
        week_plan: list[dict],
        profile: dict | None,
        trends: list[dict],
        memory_events: list[dict],
        semantic_memories: list[dict],
        weekly_report: dict | None,
        weekly_reports: list[dict],
        daily_summaries: list[dict],
        date_range: dict[str, str],
    ) -> list[dict]:
        sources = memory_retriever.build_context_sources(
            intent=intent,
            today_summary=today_summary,
            week_plan=week_plan,
            profile=profile,
            trends=trends,
            memory_events=memory_events,
            semantic_memories=semantic_memories,
            weekly_report=weekly_report,
        )
        sources.append({"type": "actor", "value": actor})
        sources.append({"type": "context_profile", "value": profile_name})
        sources.append({"type": "date_range", **date_range})
        if daily_summaries:
            sources.append({"type": "daily_summaries", "count": len(daily_summaries)})
        if len(weekly_reports) > 1:
            sources.append({"type": "weekly_reports", "count": len(weekly_reports)})
        return sources

    def _build_sections(
        self,
        *,
        intent: str,
        actor: str,
        profile_name: str,
        profile: dict | None,
        today_summary: dict | None,
        today_logs: list[dict],
        week_plan: list[dict],
        trends: list[dict],
        weekly_report: dict | None,
        weekly_reports: list[dict],
        daily_summaries: list[dict],
        missing_days: list[str],
        memory_events: list[dict],
        semantic_memories: list[dict],
        context_sources: list[dict],
    ) -> list[ContextSection]:
        sections: list[ContextSection] = []

        if intent == "general_chat" and actor == ContextActor.MAIN_AGENT:
            return sections

        if profile and profile.get("profile_summary"):
            sections.append(
                ContextSection(
                    name="diet_profile_summary",
                    text=str(profile["profile_summary"]),
                    priority=1,
                    source_type="diet_profile",
                    metadata={"profile_version": profile.get("profile_version")},
                )
            )
        if memory_events:
            sections.append(
                ContextSection(
                    name="important_memory_events",
                    text="\n".join(f"- {item.get('content')}" for item in memory_events),
                    priority=2,
                    source_type="memory_events",
                    metadata={"count": len(memory_events)},
                )
            )
        if today_summary:
            sections.append(
                ContextSection(
                    name="today_summary",
                    text=memory_retriever.build_diet_context_text(
                        today_summary=today_summary,
                        today_logs=[],
                        week_plan=[],
                        profile=None,
                        trends=[],
                        memory_events=[],
                        semantic_memories=[],
                        weekly_report=None,
                    ),
                    priority=2 if profile_name == MAIN_AGENT_CONTEXT else 4,
                    source_type="diet_daily_summary",
                    metadata={"date": today_summary.get("summary_date") or today_summary.get("date")},
                )
            )
        if today_logs:
            sections.append(
                ContextSection(
                    name="today_logs",
                    text=memory_retriever.build_diet_context_text(
                        today_summary=None,
                        today_logs=today_logs,
                        week_plan=[],
                        profile=None,
                        trends=[],
                        memory_events=[],
                        semantic_memories=[],
                        weekly_report=None,
                    ),
                    priority=3,
                    source_type="diet_raw_logs",
                    metadata={"count": len(today_logs)},
                )
            )
        if week_plan:
            sections.append(
                ContextSection(
                    name="week_plan",
                    text=self._format_week_plan_section(week_plan, summary_only=profile_name == DIET_HISTORY_AUDIT_CONTEXT),
                    priority=3,
                    source_type="diet_plan",
                    metadata={"count": len(week_plan)},
                )
            )
        if trends:
            sections.append(
                ContextSection(
                    name="nutrition_trends",
                    text="\n".join(
                        f"- {trend.get('period_type')}: {trend.get('trend_summary') or trend.get('trend_flags')}"
                        for trend in trends
                    ),
                    priority=4,
                    source_type="nutrition_trends",
                    metadata={"count": len(trends)},
                )
            )
        if weekly_report and weekly_report.get("summary"):
            sections.append(
                ContextSection(
                    name="weekly_report",
                    text=str(weekly_report["summary"]),
                    priority=4,
                    source_type="weekly_report",
                    metadata={"week_start_date": weekly_report.get("week_start_date")},
                )
            )
        if len(weekly_reports) > 1:
            sections.append(
                ContextSection(
                    name="weekly_reports_range",
                    text="\n".join(
                        f"- {report.get('week_start_date')}: {report.get('summary')}"
                        for report in weekly_reports
                        if report.get("summary")
                    ),
                    priority=5,
                    source_type="weekly_reports",
                    metadata={"count": len(weekly_reports)},
                )
            )
        if daily_summaries:
            sections.append(
                ContextSection(
                    name="daily_summaries",
                    text="\n".join(self._format_daily_summary_line(item) for item in daily_summaries),
                    priority=5,
                    source_type="daily_summaries",
                    metadata={"count": len(daily_summaries)},
                )
            )
        if missing_days:
            sections.append(
                ContextSection(
                    name="missing_days",
                    text="\n".join(f"- {day}" for day in missing_days),
                    priority=6,
                    source_type="daily_summaries_missing",
                    metadata={"count": len(missing_days)},
                )
            )
        if semantic_memories:
            sections.append(
                ContextSection(
                    name="semantic_memories",
                    text="\n".join(f"- {item.get('content')}" for item in semantic_memories),
                    priority=6,
                    source_type="semantic_memory",
                    metadata={"count": len(semantic_memories)},
                )
            )
        sections.append(
            ContextSection(
                name="context_sources",
                text="\n".join(f"- {item}" for item in context_sources),
                priority=8,
                source_type="context_sources",
            )
        )
        return sections

    @staticmethod
    def _format_week_plan_section(week_plan: list[dict], *, summary_only: bool) -> str:
        lines: list[str] = []
        for meal in week_plan[:10]:
            dishes = meal.get("dishes") or []
            if summary_only:
                lines.append(
                    f"- {meal.get('plan_date')} {meal.get('meal_type')}: {len(dishes)} dishes planned"
                )
                continue
            dish_names = [
                dish.get("name") or dish.get("food_name")
                for dish in dishes
                if dish.get("name") or dish.get("food_name")
            ]
            lines.append(
                f"- {meal.get('plan_date')} {meal.get('meal_type')}: {', '.join(dish_names)}"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_daily_summary_line(summary: dict) -> str:
        return (
            f"- {summary.get('summary_date') or summary.get('date')}: "
            f"calories={round(summary.get('total_calories') or 0, 1)}, "
            f"protein={round(summary.get('total_protein') or 0, 1)}, "
            f"fat={round(summary.get('total_fat') or 0, 1)}, "
            f"carbs={round(summary.get('total_carbs') or 0, 1)}"
        )


diet_memory_context_builder = DietMemoryContextBuilder()
