"""Actor-aware context profiles for diet memory retrieval."""

from __future__ import annotations

from dataclasses import dataclass


class ContextActor:
    MAIN_AGENT = "main_agent"
    MEAL_PLAN_RESEARCHER = "meal_plan_researcher"
    DIET_HISTORY_AUDITOR = "diet_history_auditor"


@dataclass(frozen=True, slots=True)
class ContextProfile:
    name: str
    budget: int
    include_recent_messages: bool
    include_profile_summary: bool
    include_important_events: bool
    include_today_summary: bool
    include_week_plan: bool | str
    include_trends: bool | str
    include_weekly_reports: bool | str
    include_daily_summaries: bool
    include_raw_logs: bool | str
    include_semantic_memories: bool
    include_restrictions: bool = False
    include_health_goals: bool = False
    include_preferences: bool = False


MAIN_AGENT_CONTEXT = "main_agent_context"
MEAL_PLAN_RESEARCH_CONTEXT = "meal_plan_research_context"
DIET_HISTORY_AUDIT_CONTEXT = "diet_history_audit_context"

CONTEXT_PROFILE_BY_NAME: dict[str, ContextProfile] = {
    MAIN_AGENT_CONTEXT: ContextProfile(
        name=MAIN_AGENT_CONTEXT,
        budget=3000,
        include_recent_messages=True,
        include_profile_summary=True,
        include_important_events=True,
        include_today_summary=True,
        include_week_plan=True,
        include_trends="small",
        include_weekly_reports="when_needed",
        include_daily_summaries=False,
        include_raw_logs="only_when_needed",
        include_semantic_memories=True,
    ),
    MEAL_PLAN_RESEARCH_CONTEXT: ContextProfile(
        name=MEAL_PLAN_RESEARCH_CONTEXT,
        budget=2200,
        include_recent_messages=False,
        include_profile_summary=True,
        include_important_events=True,
        include_today_summary=False,
        include_week_plan=True,
        include_trends="small",
        include_weekly_reports=False,
        include_daily_summaries=False,
        include_raw_logs=False,
        include_semantic_memories=True,
        include_restrictions=True,
        include_health_goals=True,
        include_preferences=True,
    ),
    DIET_HISTORY_AUDIT_CONTEXT: ContextProfile(
        name=DIET_HISTORY_AUDIT_CONTEXT,
        budget=4200,
        include_recent_messages=False,
        include_profile_summary=True,
        include_important_events=True,
        include_today_summary=False,
        include_week_plan="summary",
        include_trends="full",
        include_weekly_reports=True,
        include_daily_summaries=True,
        include_raw_logs="aggregated_only",
        include_semantic_memories=False,
    ),
}

DEFAULT_CONTEXT_PROFILE_BY_ACTOR: dict[str, str] = {
    ContextActor.MAIN_AGENT: MAIN_AGENT_CONTEXT,
    ContextActor.MEAL_PLAN_RESEARCHER: MEAL_PLAN_RESEARCH_CONTEXT,
    ContextActor.DIET_HISTORY_AUDITOR: DIET_HISTORY_AUDIT_CONTEXT,
}


def resolve_context_profile_name(actor: str, context_profile: str | None) -> str:
    if context_profile:
        return context_profile
    return DEFAULT_CONTEXT_PROFILE_BY_ACTOR.get(actor, MAIN_AGENT_CONTEXT)


def get_context_profile(actor: str, context_profile: str | None = None) -> ContextProfile:
    profile_name = resolve_context_profile_name(actor, context_profile)
    return CONTEXT_PROFILE_BY_NAME.get(profile_name, CONTEXT_PROFILE_BY_NAME[MAIN_AGENT_CONTEXT])
