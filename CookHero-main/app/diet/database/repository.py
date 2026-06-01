"""
Diet repository.

Provides CRUD and aggregation helpers for plans, logs, profile rows, daily
summaries, snapshots, reports, and trends. Long-term memory event operations
live in app.diet.memory.memory_repository to keep the boundary clear.
"""

import uuid
from datetime import date, datetime, timedelta
from typing import List, Optional

from sqlalchemy import and_, delete, distinct, func, select

from app.database.session import get_session_context
from app.diet.database.models import (
    DataSource,
    DietLogItemModel,
    DietPlanMealModel,
    MemoryWriteAuditModel,
    UserDietDailySummaryModel,
    UserDietProfileSnapshotModel,
    UserFoodPreferenceModel,
    UserNutritionTrendModel,
    WeeklyDietReportModel,
)


class DietRepository:
    """Repository for diet plan/log/profile facts."""

    # ==================== Plan meals ====================

    async def get_plan_meals_by_week(
        self, user_id: str, week_start_date: date
    ) -> List[DietPlanMealModel]:
        return await self.get_plan_meals_by_date_range(
            user_id=user_id,
            start_date=week_start_date,
            end_date=week_start_date + timedelta(days=6),
        )

    async def get_plan_meals_by_date_range(
        self, user_id: str, start_date: date, end_date: date
    ) -> List[DietPlanMealModel]:
        async with get_session_context() as session:
            stmt = (
                select(DietPlanMealModel)
                .where(
                    and_(
                        DietPlanMealModel.user_id == user_id,
                        DietPlanMealModel.plan_date >= start_date,
                        DietPlanMealModel.plan_date <= end_date,
                    )
                )
                .order_by(DietPlanMealModel.plan_date, DietPlanMealModel.meal_type)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def add_meal_to_plan(
        self,
        user_id: str,
        plan_date: date,
        meal_type: str,
        dishes: Optional[list] = None,
        total_calories: Optional[float] = None,
        total_protein: Optional[float] = None,
        total_fat: Optional[float] = None,
        total_carbs: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> DietPlanMealModel:
        async with get_session_context() as session:
            meal = DietPlanMealModel(
                user_id=user_id,
                plan_date=plan_date,
                meal_type=meal_type,
                dishes=dishes,
                total_calories=total_calories,
                total_protein=total_protein,
                total_fat=total_fat,
                total_carbs=total_carbs,
                notes=notes,
            )
            session.add(meal)
            await session.flush()
            await session.refresh(meal)
            return meal

    async def get_meal(self, meal_id: str) -> Optional[DietPlanMealModel]:
        async with get_session_context() as session:
            try:
                meal_uuid = uuid.UUID(meal_id)
            except ValueError:
                return None

            stmt = select(DietPlanMealModel).where(DietPlanMealModel.id == meal_uuid)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def update_meal(self, meal_id: str, **kwargs) -> Optional[DietPlanMealModel]:
        async with get_session_context() as session:
            try:
                meal_uuid = uuid.UUID(meal_id)
            except ValueError:
                return None

            stmt = select(DietPlanMealModel).where(DietPlanMealModel.id == meal_uuid)
            result = await session.execute(stmt)
            meal = result.scalar_one_or_none()
            if not meal:
                return None

            for key, value in kwargs.items():
                if hasattr(meal, key):
                    setattr(meal, key, value)
            meal.updated_at = datetime.utcnow()
            await session.flush()
            await session.refresh(meal)
            return meal

    async def delete_meal(self, meal_id: str) -> bool:
        async with get_session_context() as session:
            try:
                meal_uuid = uuid.UUID(meal_id)
            except ValueError:
                return False

            stmt = delete(DietPlanMealModel).where(DietPlanMealModel.id == meal_uuid)
            await session.execute(stmt)
            return True

    async def copy_meal(
        self,
        source_meal_id: str,
        target_date: date,
        target_meal_type: Optional[str] = None,
    ) -> Optional[DietPlanMealModel]:
        async with get_session_context() as session:
            try:
                source_uuid = uuid.UUID(source_meal_id)
            except ValueError:
                return None

            stmt = select(DietPlanMealModel).where(DietPlanMealModel.id == source_uuid)
            result = await session.execute(stmt)
            meal = result.scalar_one_or_none()
            if not meal:
                return None

            new_meal = DietPlanMealModel(
                user_id=meal.user_id,
                plan_date=target_date,
                meal_type=target_meal_type or meal.meal_type,
                dishes=meal.dishes,
                total_calories=meal.total_calories,
                total_protein=meal.total_protein,
                total_fat=meal.total_fat,
                total_carbs=meal.total_carbs,
                notes=meal.notes,
            )
            session.add(new_meal)
            await session.flush()
            await session.refresh(new_meal)
            return new_meal

    # ==================== Diet logs ====================

    async def create_log_items(
        self,
        user_id: str,
        log_date: date,
        meal_type: str,
        items: List[dict],
        notes: Optional[str] = None,
        plan_meal_id: Optional[str] = None,
        log_id: Optional[uuid.UUID] = None,
    ) -> List[DietLogItemModel]:
        async with get_session_context() as session:
            log_uuid = log_id or uuid.uuid4()
            plan_uuid = uuid.UUID(plan_meal_id) if plan_meal_id else None
            created_items: List[DietLogItemModel] = []
            for item in items:
                log_item = DietLogItemModel(
                    log_id=log_uuid,
                    user_id=user_id,
                    log_date=log_date,
                    meal_type=meal_type,
                    plan_meal_id=plan_uuid,
                    food_name=item.get("food_name", "Unknown"),
                    weight_g=item.get("weight_g"),
                    unit=item.get("unit"),
                    calories=item.get("calories"),
                    protein=item.get("protein"),
                    fat=item.get("fat"),
                    carbs=item.get("carbs"),
                    source=item.get("source") or DataSource.MANUAL.value,
                    confidence_score=item.get("confidence_score"),
                    notes=notes,
                )
                session.add(log_item)
                created_items.append(log_item)
            await session.flush()
            for item in created_items:
                await session.refresh(item)
            return created_items

    async def get_log_items_by_log_id(self, log_id: str) -> List[DietLogItemModel]:
        async with get_session_context() as session:
            try:
                log_uuid = uuid.UUID(log_id)
            except ValueError:
                return []

            stmt = select(DietLogItemModel).where(DietLogItemModel.log_id == log_uuid)
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def get_log_items_by_date(
        self, user_id: str, log_date: date
    ) -> List[DietLogItemModel]:
        async with get_session_context() as session:
            stmt = (
                select(DietLogItemModel)
                .where(
                    and_(
                        DietLogItemModel.user_id == user_id,
                        DietLogItemModel.log_date == log_date,
                    )
                )
                .order_by(DietLogItemModel.meal_type, DietLogItemModel.created_at)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def get_log_items_by_date_range(
        self, user_id: str, start_date: date, end_date: date
    ) -> List[DietLogItemModel]:
        async with get_session_context() as session:
            stmt = (
                select(DietLogItemModel)
                .where(
                    and_(
                        DietLogItemModel.user_id == user_id,
                        DietLogItemModel.log_date >= start_date,
                        DietLogItemModel.log_date <= end_date,
                    )
                )
                .order_by(
                    DietLogItemModel.log_date,
                    DietLogItemModel.meal_type,
                    DietLogItemModel.created_at,
                )
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def update_log_notes(self, log_id: str, notes: Optional[str]) -> bool:
        async with get_session_context() as session:
            try:
                log_uuid = uuid.UUID(log_id)
            except ValueError:
                return False

            stmt = select(DietLogItemModel).where(DietLogItemModel.log_id == log_uuid)
            result = await session.execute(stmt)
            items = result.scalars().all()
            if not items:
                return False

            for item in items:
                item.notes = notes
            await session.flush()
            return True

    async def update_log_metadata(
        self,
        log_id: str,
        meal_type: Optional[str] = None,
        log_date: Optional[date] = None,
        notes: Optional[str] = None,
    ) -> bool:
        async with get_session_context() as session:
            try:
                log_uuid = uuid.UUID(log_id)
            except ValueError:
                return False

            stmt = select(DietLogItemModel).where(DietLogItemModel.log_id == log_uuid)
            result = await session.execute(stmt)
            items = result.scalars().all()
            if not items:
                return False

            for item in items:
                if meal_type is not None:
                    item.meal_type = meal_type
                if log_date is not None:
                    item.log_date = log_date
                if notes is not None:
                    item.notes = notes
            await session.flush()
            return True

    async def delete_log_items(self, log_id: str) -> bool:
        async with get_session_context() as session:
            try:
                log_uuid = uuid.UUID(log_id)
            except ValueError:
                return False

            stmt = delete(DietLogItemModel).where(DietLogItemModel.log_id == log_uuid)
            await session.execute(stmt)
            return True

    async def add_item_to_log(
        self,
        log_id: str,
        food_name: str,
        **kwargs,
    ) -> Optional[DietLogItemModel]:
        async with get_session_context() as session:
            try:
                log_uuid = uuid.UUID(log_id)
            except ValueError:
                return None

            stmt = select(DietLogItemModel).where(DietLogItemModel.log_id == log_uuid)
            result = await session.execute(stmt)
            items = result.scalars().all()
            if not items:
                return None

            reference = items[0]
            new_item = DietLogItemModel(
                log_id=log_uuid,
                user_id=reference.user_id,
                log_date=reference.log_date,
                meal_type=reference.meal_type,
                plan_meal_id=reference.plan_meal_id,
                notes=reference.notes,
                food_name=food_name,
                weight_g=kwargs.get("weight_g"),
                unit=kwargs.get("unit"),
                calories=kwargs.get("calories"),
                protein=kwargs.get("protein"),
                fat=kwargs.get("fat"),
                carbs=kwargs.get("carbs"),
                source=kwargs.get("source") or DataSource.MANUAL.value,
                confidence_score=kwargs.get("confidence_score"),
            )
            session.add(new_item)
            await session.flush()
            await session.refresh(new_item)
            return new_item

    async def get_distinct_logged_user_ids_since(self, start_date: date) -> list[str]:
        async with get_session_context() as session:
            stmt = (
                select(distinct(DietLogItemModel.user_id))
                .where(DietLogItemModel.log_date >= start_date)
                .order_by(DietLogItemModel.user_id)
            )
            result = await session.execute(stmt)
            return [row[0] for row in result.all() if row[0]]

    # ==================== User profile ====================

    async def get_user_preference(
        self, user_id: str
    ) -> Optional[UserFoodPreferenceModel]:
        async with get_session_context() as session:
            stmt = select(UserFoodPreferenceModel).where(
                UserFoodPreferenceModel.user_id == user_id
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def upsert_user_preference(
        self,
        user_id: str,
        **kwargs,
    ) -> UserFoodPreferenceModel:
        async with get_session_context() as session:
            stmt = select(UserFoodPreferenceModel).where(
                UserFoodPreferenceModel.user_id == user_id
            )
            result = await session.execute(stmt)
            pref = result.scalar_one_or_none()

            if pref:
                for key, value in kwargs.items():
                    if hasattr(pref, key):
                        setattr(pref, key, value)
                pref.updated_at = datetime.utcnow()
            else:
                pref = UserFoodPreferenceModel(user_id=user_id, **kwargs)
                session.add(pref)

            await session.flush()
            await session.refresh(pref)
            return pref

    # ==================== Daily summaries ====================

    async def get_daily_summary_record(
        self, user_id: str, target_date: date
    ) -> Optional[UserDietDailySummaryModel]:
        async with get_session_context() as session:
            stmt = select(UserDietDailySummaryModel).where(
                and_(
                    UserDietDailySummaryModel.user_id == user_id,
                    UserDietDailySummaryModel.summary_date == target_date,
                )
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def upsert_daily_summary(
        self,
        user_id: str,
        summary_date: date,
        **kwargs,
    ) -> UserDietDailySummaryModel:
        async with get_session_context() as session:
            stmt = select(UserDietDailySummaryModel).where(
                and_(
                    UserDietDailySummaryModel.user_id == user_id,
                    UserDietDailySummaryModel.summary_date == summary_date,
                )
            )
            result = await session.execute(stmt)
            summary = result.scalar_one_or_none()

            if summary:
                for key, value in kwargs.items():
                    if hasattr(summary, key):
                        setattr(summary, key, value)
                summary.updated_at = datetime.utcnow()
            else:
                summary = UserDietDailySummaryModel(
                    user_id=user_id,
                    summary_date=summary_date,
                    **kwargs,
                )
                session.add(summary)

            await session.flush()
            await session.refresh(summary)
            return summary

    async def delete_daily_summary(self, user_id: str, summary_date: date) -> bool:
        async with get_session_context() as session:
            stmt = delete(UserDietDailySummaryModel).where(
                and_(
                    UserDietDailySummaryModel.user_id == user_id,
                    UserDietDailySummaryModel.summary_date == summary_date,
                )
            )
            await session.execute(stmt)
            return True

    async def get_daily_summary(self, user_id: str, target_date: date) -> dict:
        summary_row = await self.get_daily_summary_record(user_id, target_date)
        if summary_row:
            return summary_row.to_dict()

        items = await self.get_log_items_by_date(user_id, target_date)
        total_calories = sum(item.calories or 0 for item in items)
        total_protein = sum(item.protein or 0 for item in items)
        total_fat = sum(item.fat or 0 for item in items)
        total_carbs = sum(item.carbs or 0 for item in items)
        meals_logged = sorted({item.meal_type for item in items})
        log_count = len({item.log_id for item in items})
        top_foods = self._top_foods_from_items(items)
        missing_meals = self._missing_meals(meals_logged)

        return {
            "date": target_date.isoformat(),
            "summary_date": target_date.isoformat(),
            "total_calories": total_calories,
            "total_protein": total_protein,
            "total_fat": total_fat,
            "total_carbs": total_carbs,
            "meals_logged": meals_logged,
            "meal_count": len(meals_logged),
            "missing_meals": missing_meals,
            "top_foods": top_foods,
            "risk_flags": [],
            "summary_text": None,
            "log_count": log_count,
        }

    # ==================== Snapshots / reports / trends / audits ====================

    async def create_profile_snapshot(
        self, **kwargs
    ) -> UserDietProfileSnapshotModel:
        async with get_session_context() as session:
            snapshot = UserDietProfileSnapshotModel(**kwargs)
            session.add(snapshot)
            await session.flush()
            await session.refresh(snapshot)
            return snapshot

    async def get_latest_profile_snapshot(
        self, user_id: str, period_days: Optional[int] = None
    ) -> Optional[UserDietProfileSnapshotModel]:
        async with get_session_context() as session:
            stmt = (
                select(UserDietProfileSnapshotModel)
                .where(UserDietProfileSnapshotModel.user_id == user_id)
                .order_by(
                    UserDietProfileSnapshotModel.snapshot_date.desc(),
                    UserDietProfileSnapshotModel.created_at.desc(),
                )
            )
            if period_days is not None:
                stmt = stmt.where(UserDietProfileSnapshotModel.period_days == period_days)
            result = await session.execute(stmt.limit(1))
            return result.scalar_one_or_none()

    async def upsert_weekly_report(
        self, user_id: str, week_start_date: date, **kwargs
    ) -> WeeklyDietReportModel:
        async with get_session_context() as session:
            stmt = select(WeeklyDietReportModel).where(
                and_(
                    WeeklyDietReportModel.user_id == user_id,
                    WeeklyDietReportModel.week_start_date == week_start_date,
                )
            )
            result = await session.execute(stmt)
            report = result.scalar_one_or_none()

            if report:
                for key, value in kwargs.items():
                    if hasattr(report, key):
                        setattr(report, key, value)
                report.updated_at = datetime.utcnow()
            else:
                report = WeeklyDietReportModel(
                    user_id=user_id,
                    week_start_date=week_start_date,
                    **kwargs,
                )
                session.add(report)

            await session.flush()
            await session.refresh(report)
            return report

    async def get_weekly_report(
        self, user_id: str, week_start_date: date
    ) -> Optional[WeeklyDietReportModel]:
        async with get_session_context() as session:
            stmt = select(WeeklyDietReportModel).where(
                and_(
                    WeeklyDietReportModel.user_id == user_id,
                    WeeklyDietReportModel.week_start_date == week_start_date,
                )
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def create_nutrition_trend(self, **kwargs) -> UserNutritionTrendModel:
        async with get_session_context() as session:
            trend = UserNutritionTrendModel(**kwargs)
            session.add(trend)
            await session.flush()
            await session.refresh(trend)
            return trend

    async def list_recent_nutrition_trends(
        self, user_id: str, limit: int = 10
    ) -> list[UserNutritionTrendModel]:
        async with get_session_context() as session:
            stmt = (
                select(UserNutritionTrendModel)
                .where(UserNutritionTrendModel.user_id == user_id)
                .order_by(UserNutritionTrendModel.created_at.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def create_memory_audit(self, **kwargs) -> MemoryWriteAuditModel:
        async with get_session_context() as session:
            audit = MemoryWriteAuditModel(**kwargs)
            session.add(audit)
            await session.flush()
            await session.refresh(audit)
            return audit

    async def list_memory_audits(
        self, user_id: str, limit: int = 50
    ) -> list[MemoryWriteAuditModel]:
        async with get_session_context() as session:
            stmt = (
                select(MemoryWriteAuditModel)
                .where(MemoryWriteAuditModel.user_id == user_id)
                .order_by(MemoryWriteAuditModel.created_at.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    # ==================== Weekly aggregation ====================

    async def get_weekly_summary(self, user_id: str, week_start_date: date) -> dict:
        end_date = week_start_date + timedelta(days=6)
        items = await self.get_log_items_by_date_range(user_id, week_start_date, end_date)

        daily_data = {}
        for i in range(7):
            current_date = week_start_date + timedelta(days=i)
            daily_data[current_date.isoformat()] = {
                "calories": 0,
                "protein": 0,
                "fat": 0,
                "carbs": 0,
                "meals": [],
            }

        for item in items:
            date_key = item.log_date.isoformat()
            daily_data[date_key]["calories"] += item.calories or 0
            daily_data[date_key]["protein"] += item.protein or 0
            daily_data[date_key]["fat"] += item.fat or 0
            daily_data[date_key]["carbs"] += item.carbs or 0
            if item.meal_type not in daily_data[date_key]["meals"]:
                daily_data[date_key]["meals"].append(item.meal_type)

        total_calories = sum(day["calories"] for day in daily_data.values())
        total_protein = sum(day["protein"] for day in daily_data.values())
        total_fat = sum(day["fat"] for day in daily_data.values())
        total_carbs = sum(day["carbs"] for day in daily_data.values())
        avg_daily_calories = total_calories / 7 if total_calories else 0

        return {
            "week_start_date": week_start_date.isoformat(),
            "week_end_date": end_date.isoformat(),
            "daily_data": daily_data,
            "total_calories": total_calories,
            "total_protein": total_protein,
            "total_fat": total_fat,
            "total_carbs": total_carbs,
            "avg_daily_calories": avg_daily_calories,
        }

    async def calculate_plan_vs_actual_deviation(
        self, user_id: str, week_start_date: date
    ) -> dict:
        plan_meals = await self.get_plan_meals_by_week(user_id, week_start_date)
        if not plan_meals:
            return {"has_plan": False, "message": "本周暂无计划餐次"}

        end_date = week_start_date + timedelta(days=6)
        items = await self.get_log_items_by_date_range(user_id, week_start_date, end_date)

        plan_totals = {
            "calories": sum(m.total_calories or 0 for m in plan_meals),
            "protein": sum(m.total_protein or 0 for m in plan_meals),
            "fat": sum(m.total_fat or 0 for m in plan_meals),
            "carbs": sum(m.total_carbs or 0 for m in plan_meals),
        }
        actual_totals = {
            "calories": sum(i.calories or 0 for i in items),
            "protein": sum(i.protein or 0 for i in items),
            "fat": sum(i.fat or 0 for i in items),
            "carbs": sum(i.carbs or 0 for i in items),
        }

        actual_map = {}
        for item in items:
            key = (item.log_date.isoformat(), item.meal_type)
            actual_map[key] = actual_map.get(key, 0) + (item.calories or 0)

        meal_deviations = []
        executed_count = 0
        for meal in plan_meals:
            date_key = meal.plan_date.isoformat()
            actual = actual_map.get((date_key, meal.meal_type), 0)
            planned = meal.total_calories or 0
            deviation_value = actual - planned
            deviation_pct = deviation_value / planned * 100 if planned else None
            if actual > 0:
                executed_count += 1
            meal_deviations.append(
                {
                    "meal_key": f"{date_key}:{meal.meal_type}",
                    "plan_calories": planned,
                    "actual_calories": actual,
                    "calories_deviation": deviation_value,
                    "calories_deviation_pct": deviation_pct,
                }
            )

        execution_rate = executed_count / len(plan_meals) * 100 if plan_meals else 0
        total_deviation = actual_totals["calories"] - plan_totals["calories"]
        total_deviation_pct = (
            total_deviation / plan_totals["calories"] * 100
            if plan_totals["calories"]
            else None
        )

        return {
            "has_plan": True,
            "week_start_date": week_start_date.isoformat(),
            "total_plan_calories": plan_totals["calories"],
            "total_actual_calories": actual_totals["calories"],
            "total_deviation": total_deviation,
            "total_deviation_pct": total_deviation_pct,
            "meal_deviations": meal_deviations,
            "execution_rate": execution_rate,
        }

    # ==================== Helpers ====================

    @staticmethod
    def _top_foods_from_items(items: list[DietLogItemModel], limit: int = 5) -> list[dict]:
        counts: dict[str, int] = {}
        for item in items:
            counts[item.food_name] = counts.get(item.food_name, 0) + 1
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        return [{"food": name, "count": count} for name, count in ranked[:limit]]

    @staticmethod
    def _missing_meals(meals_logged: list[str]) -> list[str]:
        expected = {"breakfast", "lunch", "dinner"}
        return sorted(expected - set(meals_logged))


diet_repository = DietRepository()
