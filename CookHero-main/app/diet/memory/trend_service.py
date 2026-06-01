"""Nutrition trend computation service."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from statistics import mean, pstdev
from typing import Any

from app.diet.database.repository import diet_repository


class NutritionTrendService:
    async def compute_user_nutrition_trends(self, user_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for days, label in ((7, "7d"), (30, "30d"), (90, "90d")):
            end_date = date.today()
            start_date = end_date - timedelta(days=days - 1)
            items = await diet_repository.get_log_items_by_date_range(user_id, start_date, end_date)
            plan_meals = await diet_repository.get_plan_meals_by_date_range(user_id, start_date, end_date)

            daily = defaultdict(lambda: {"calories": 0.0, "protein": 0.0, "fat": 0.0, "carbs": 0.0, "meals": set()})
            for item in items:
                row = daily[item.log_date]
                row["calories"] += item.calories or 0
                row["protein"] += item.protein or 0
                row["fat"] += item.fat or 0
                row["carbs"] += item.carbs or 0
                row["meals"].add(item.meal_type)

            calories = [row["calories"] for row in daily.values() if row["calories"] > 0]
            proteins = [row["protein"] for row in daily.values() if row["protein"] > 0]
            fats = [row["fat"] for row in daily.values() if row["fat"] > 0]
            carbs = [row["carbs"] for row in daily.values() if row["carbs"] > 0]
            meal_regularity_score = (
                sum(len(row["meals"]) for row in daily.values()) / max(len(daily) * 3, 1)
            )
            plan_map = {(meal.plan_date, meal.meal_type) for meal in plan_meals}
            actual_map = {(item.log_date, item.meal_type) for item in items}
            plan_adherence_score = len(plan_map & actual_map) / len(plan_map) if plan_map else 0.0

            trend_flags: list[str] = []
            if proteins and mean(proteins) < 60:
                trend_flags.append("protein_low")
            if len(calories) > 1 and pstdev(calories) > 300:
                trend_flags.append("calories_unstable")
            if meal_regularity_score < 0.6:
                trend_flags.append("meal_irregular")

            trend_summary = (
                f"近{days}天平均热量 {round(mean(calories), 1) if calories else 0} kcal，"
                f"平均蛋白质 {round(mean(proteins), 1) if proteins else 0} g，"
                f"规律性评分 {round(meal_regularity_score, 2)}。"
            )
            if trend_flags:
                trend_summary += f" 主要趋势: {', '.join(trend_flags)}。"

            model = await diet_repository.create_nutrition_trend(
                user_id=user_id,
                period_type=label,
                start_date=start_date,
                end_date=end_date,
                avg_calories=round(mean(calories), 2) if calories else 0.0,
                avg_protein=round(mean(proteins), 2) if proteins else 0.0,
                avg_fat=round(mean(fats), 2) if fats else 0.0,
                avg_carbs=round(mean(carbs), 2) if carbs else 0.0,
                meal_regularity_score=round(meal_regularity_score, 3),
                plan_adherence_score=round(plan_adherence_score, 3),
                trend_flags=trend_flags,
                trend_summary=trend_summary,
                created_at=datetime.utcnow(),
            )
            results.append(model.to_dict())
        return results


nutrition_trend_service = NutritionTrendService()
