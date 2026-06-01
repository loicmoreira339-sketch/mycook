"""
Diet domain ORM models.

This module keeps the existing plan/log/preference tables and extends them with
the structured memory tables used by the Diet Memory System.
"""

import uuid
from datetime import date, datetime
from enum import Enum
from typing import Optional

from sqlalchemy import (
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database.models import Base

JSON_VARIANT = JSON().with_variant(JSONB, "postgresql")


class MealType(str, Enum):
    """Meal type."""

    BREAKFAST = "breakfast"
    LUNCH = "lunch"
    DINNER = "dinner"
    SNACK = "snack"


class DayOfWeek(int, Enum):
    """Day of week (0=Monday, 6=Sunday)."""

    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6


class DataSource(str, Enum):
    """Diet data source."""

    MANUAL = "manual"
    AI_TEXT = "ai_text"
    AI_IMAGE = "ai_image"


class DietMemoryType(str, Enum):
    EXPLICIT_PREFERENCE = "explicit_preference"
    RESTRICTION = "restriction"
    HEALTH_GOAL = "health_goal"
    DIET_PATTERN = "diet_pattern"
    NUTRITION_ISSUE = "nutrition_issue"
    TEMPORARY_STATE = "temporary_state"
    SYSTEM_SUMMARY = "system_summary"


class DietMemoryStatus(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    DELETED = "deleted"
    CONFLICTED = "conflicted"
    EXPIRED = "expired"


class DietMemorySource(str, Enum):
    CONVERSATION = "conversation"
    DIET_LOG = "diet_log"
    DIET_PLAN = "diet_plan"
    SYSTEM_ANALYSIS = "system_analysis"
    WEEKLY_REPORT = "weekly_report"
    USER_EDIT = "user_edit"


class DietPlanMealModel(Base):
    """A planned meal."""

    __tablename__ = "diet_plan_meals"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    plan_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    meal_type: Mapped[str] = mapped_column(String(20), nullable=False)
    dishes: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    total_calories: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_protein: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_fat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_carbs: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index("ix_diet_plan_meals_user_date", "user_id", "plan_date"),
        Index(
            "ix_diet_plan_meals_user_date_meal",
            "user_id",
            "plan_date",
            "meal_type",
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "plan_date": self.plan_date.isoformat(),
            "meal_type": self.meal_type,
            "dishes": self.dishes or [],
            "total_calories": self.total_calories,
            "total_protein": self.total_protein,
            "total_fat": self.total_fat,
            "total_carbs": self.total_carbs,
            "notes": self.notes,
        }


class DietLogItemModel(Base):
    """A food item inside a diet log."""

    __tablename__ = "diet_log_items"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    log_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False, index=True
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    log_date: Mapped[date] = mapped_column(Date, nullable=False)
    meal_type: Mapped[str] = mapped_column(String(20), nullable=False)
    plan_meal_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("diet_plan_meals.id", ondelete="SET NULL"),
        nullable=True,
    )
    food_name: Mapped[str] = mapped_column(String(255), nullable=False)
    weight_g: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    unit: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    calories: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    protein: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    carbs: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(
        String(20), default=DataSource.MANUAL.value, nullable=False
    )
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index("ix_diet_log_items_user_date", "user_id", "log_date"),
        Index("ix_diet_log_items_user_date_meal", "user_id", "log_date", "meal_type"),
        Index("ix_diet_log_items_log_id", "log_id"),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "log_id": str(self.log_id),
            "food_name": self.food_name,
            "weight_g": self.weight_g,
            "unit": self.unit,
            "calories": self.calories,
            "protein": self.protein,
            "fat": self.fat,
            "carbs": self.carbs,
            "source": self.source,
            "confidence_score": self.confidence_score,
            "created_at": self.created_at.isoformat(),
        }


class UserFoodPreferenceModel(Base):
    """Current structured diet profile for a user."""

    __tablename__ = "user_food_preferences"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(
        String(255), nullable=False, unique=True, index=True
    )
    common_foods: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    avoided_foods: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    diet_tags: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    dietary_restrictions: Mapped[Optional[list]] = mapped_column(
        JSON_VARIANT, nullable=True
    )
    allergies: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    favorite_cuisines: Mapped[Optional[list]] = mapped_column(
        JSON_VARIANT, nullable=True
    )
    preferred_foods: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    avg_daily_calories_min: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )
    avg_daily_calories_max: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )
    calorie_goal: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    protein_goal: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fat_goal: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    carbs_goal: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    deviation_patterns: Mapped[Optional[list]] = mapped_column(
        JSON_VARIANT, nullable=True
    )
    stats: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    profile_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    profile_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    last_profiled_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "common_foods": self.common_foods or [],
            "avoided_foods": self.avoided_foods or [],
            "diet_tags": self.diet_tags or [],
            "dietary_restrictions": self.dietary_restrictions or [],
            "allergies": self.allergies or [],
            "favorite_cuisines": self.favorite_cuisines or [],
            "preferred_foods": self.preferred_foods or [],
            "avg_daily_calories_min": self.avg_daily_calories_min,
            "avg_daily_calories_max": self.avg_daily_calories_max,
            "calorie_goal": self.calorie_goal,
            "protein_goal": self.protein_goal,
            "fat_goal": self.fat_goal,
            "carbs_goal": self.carbs_goal,
            "deviation_patterns": self.deviation_patterns or [],
            "stats": self.stats or {},
            "profile_summary": self.profile_summary,
            "profile_version": self.profile_version,
            "last_profiled_at": self.last_profiled_at.isoformat()
            if self.last_profiled_at
            else None,
            "confidence": self.confidence,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class UserDietMemoryEventModel(Base):
    """Long-term event memory."""

    __tablename__ = "user_diet_memory_events"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    memory_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_key: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, index=True
    )
    value_json: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    evidence: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    importance: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default=DietMemoryStatus.ACTIVE.value, nullable=False, index=True
    )
    valid_from: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    use_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index(
            "ix_user_diet_memory_events_user_status_type",
            "user_id",
            "status",
            "memory_type",
        ),
        Index(
            "ix_user_diet_memory_events_user_key_status",
            "user_id",
            "normalized_key",
            "status",
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "memory_type": self.memory_type,
            "content": self.content,
            "normalized_key": self.normalized_key,
            "value_json": self.value_json or {},
            "evidence": self.evidence or {},
            "source": self.source,
            "confidence": self.confidence,
            "importance": self.importance,
            "status": self.status,
            "valid_from": self.valid_from.isoformat() if self.valid_from else None,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
            "use_count": self.use_count,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class UserDietProfileSnapshotModel(Base):
    """Daily/weekly profile snapshot for auditing and trend analysis."""

    __tablename__ = "user_diet_profile_snapshots"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    period_days: Mapped[int] = mapped_column(Integer, nullable=False)
    common_foods: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    avoided_foods: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    diet_tags: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    nutrition_summary: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    deviation_patterns: Mapped[Optional[list]] = mapped_column(
        JSON_VARIANT, nullable=True
    )
    profile_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index(
            "ix_user_diet_profile_snapshots_user_date_period",
            "user_id",
            "snapshot_date",
            "period_days",
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "snapshot_date": self.snapshot_date.isoformat(),
            "period_days": self.period_days,
            "common_foods": self.common_foods or [],
            "avoided_foods": self.avoided_foods or [],
            "diet_tags": self.diet_tags or [],
            "nutrition_summary": self.nutrition_summary or {},
            "deviation_patterns": self.deviation_patterns or [],
            "profile_summary": self.profile_summary,
            "confidence": self.confidence,
            "created_at": self.created_at.isoformat(),
        }


class UserDietDailySummaryModel(Base):
    """Cached daily diet summary for fast recall."""

    __tablename__ = "user_diet_daily_summaries"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    summary_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    total_calories: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_protein: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_fat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_carbs: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    meal_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    missing_meals: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    top_foods: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    risk_flags: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    summary_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        UniqueConstraint("user_id", "summary_date", name="uq_user_daily_summary"),
        Index(
            "ix_user_diet_daily_summaries_user_date",
            "user_id",
            "summary_date",
            unique=True,
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "summary_date": self.summary_date.isoformat(),
            "total_calories": self.total_calories,
            "total_protein": self.total_protein,
            "total_fat": self.total_fat,
            "total_carbs": self.total_carbs,
            "meal_count": self.meal_count,
            "missing_meals": self.missing_meals or [],
            "top_foods": self.top_foods or [],
            "risk_flags": self.risk_flags or [],
            "summary_text": self.summary_text,
            "updated_at": self.updated_at.isoformat(),
        }


class MemoryWriteAuditModel(Base):
    """Audit trail for automated memory decisions."""

    __tablename__ = "memory_write_audits"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    candidate_text: Mapped[str] = mapped_column(Text, nullable=False)
    filter_stage: Mapped[str] = mapped_column(String(32), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    memory_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_memory_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index("ix_memory_write_audits_user_created", "user_id", "created_at"),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "candidate_text": self.candidate_text,
            "filter_stage": self.filter_stage,
            "decision": self.decision,
            "memory_type": self.memory_type,
            "reason": self.reason,
            "created_memory_id": str(self.created_memory_id)
            if self.created_memory_id
            else None,
            "created_at": self.created_at.isoformat(),
        }


class WeeklyDietReportModel(Base):
    """Weekly diet report for UI and agent recall."""

    __tablename__ = "weekly_diet_reports"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    week_start_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    week_end_date: Mapped[date] = mapped_column(Date, nullable=False)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    nutrition_totals: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    nutrition_avg: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    plan_adherence: Mapped[Optional[dict]] = mapped_column(JSON_VARIANT, nullable=True)
    problems: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    suggestions: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        UniqueConstraint("user_id", "week_start_date", name="uq_weekly_diet_report"),
        Index("ix_weekly_diet_reports_user_week", "user_id", "week_start_date"),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "week_start_date": self.week_start_date.isoformat(),
            "week_end_date": self.week_end_date.isoformat(),
            "summary": self.summary,
            "nutrition_totals": self.nutrition_totals or {},
            "nutrition_avg": self.nutrition_avg or {},
            "plan_adherence": self.plan_adherence or {},
            "problems": self.problems or [],
            "suggestions": self.suggestions or [],
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class UserNutritionTrendModel(Base):
    """Computed long-term nutrition trend."""

    __tablename__ = "user_nutrition_trends"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    period_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    avg_calories: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_protein: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_fat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_carbs: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    meal_regularity_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    plan_adherence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trend_flags: Mapped[Optional[list]] = mapped_column(JSON_VARIANT, nullable=True)
    trend_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    __table_args__ = (
        Index(
            "ix_user_nutrition_trends_user_period_created",
            "user_id",
            "period_type",
            "created_at",
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": str(self.id),
            "user_id": self.user_id,
            "period_type": self.period_type,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "avg_calories": self.avg_calories,
            "avg_protein": self.avg_protein,
            "avg_fat": self.avg_fat,
            "avg_carbs": self.avg_carbs,
            "meal_regularity_score": self.meal_regularity_score,
            "plan_adherence_score": self.plan_adherence_score,
            "trend_flags": self.trend_flags or [],
            "trend_summary": self.trend_summary,
            "created_at": self.created_at.isoformat(),
        }
