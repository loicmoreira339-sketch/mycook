"""Structured diet profile update service."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from statistics import mean
from typing import Any

from app.diet.database.repository import diet_repository
from app.diet.memory.memory_cache import diet_memory_cache
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.semantic_memory_store import semantic_memory_store


class DietProfileService:
    async def update_user_profile(self, user_id: str, days: int = 30) -> dict[str, Any]:
        end_date = date.today()
        start_date = end_date - timedelta(days=days - 1)

        items = await diet_repository.get_log_items_by_date_range(user_id, start_date, end_date)
        plan_meals = await diet_repository.get_plan_meals_by_date_range(user_id, start_date, end_date)
        existing = await diet_repository.get_user_preference(user_id)

        food_counter = Counter(item.food_name for item in items if item.food_name)
        common_foods = [
            {"food": food, "count": count}
            for food, count in food_counter.most_common(10)
        ]

        daily_nutrition = defaultdict(lambda: {"calories": 0.0, "protein": 0.0, "fat": 0.0, "carbs": 0.0})
        daily_meals = defaultdict(set)
        for item in items:
            nutrition = daily_nutrition[item.log_date]
            nutrition["calories"] += item.calories or 0
            nutrition["protein"] += item.protein or 0
            nutrition["fat"] += item.fat or 0
            nutrition["carbs"] += item.carbs or 0
            daily_meals[item.log_date].add(item.meal_type)

        calories_list = [row["calories"] for row in daily_nutrition.values() if row["calories"] > 0]
        protein_list = [row["protein"] for row in daily_nutrition.values() if row["protein"] > 0]
        fat_list = [row["fat"] for row in daily_nutrition.values() if row["fat"] > 0]
        carbs_list = [row["carbs"] for row in daily_nutrition.values() if row["carbs"] > 0]

        skipped_breakfast_days = sum(1 for meals in daily_meals.values() if "breakfast" not in meals)
        skipped_lunch_days = sum(1 for meals in daily_meals.values() if "lunch" not in meals)
        skipped_dinner_days = sum(1 for meals in daily_meals.values() if "dinner" not in meals)
        deviation_patterns: list[str] = []
        if skipped_breakfast_days >= max(3, days // 4):
            deviation_patterns.append("早餐经常缺失")
        if skipped_lunch_days >= max(3, days // 4):
            deviation_patterns.append("午餐记录不规律")
        if skipped_dinner_days >= max(3, days // 4):
            deviation_patterns.append("晚餐记录不规律")

        diet_tags: list[str] = []
        avg_protein = mean(protein_list) if protein_list else 0.0
        avg_fat = mean(fat_list) if fat_list else 0.0
        avg_carbs = mean(carbs_list) if carbs_list else 0.0
        avg_calories = mean(calories_list) if calories_list else 0.0
        if avg_protein >= 80:
            diet_tags.append("高蛋白")
        if avg_fat and avg_protein > avg_fat:
            diet_tags.append("相对低脂")
        if any("减脂" in (event.content or "") for event in await memory_repository.search_active_events(user_id=user_id, memory_types=["health_goal"], limit=10)):
            diet_tags.append("减脂")

        plan_map = {(meal.plan_date, meal.meal_type) for meal in plan_meals}
        actual_map = {(item.log_date, item.meal_type) for item in items}
        plan_adherence_score = 0.0
        if plan_map:
            plan_adherence_score = round(len(actual_map & plan_map) / len(plan_map), 3)

        avoided = (existing.avoided_foods if existing else []) or []
        confidence = min(1.0, 0.2 + len(items) / max(days * 3, 1))
        profile_summary_parts = []
        if diet_tags:
            profile_summary_parts.append(f"当前饮食标签偏向{'、'.join(diet_tags)}")
        if common_foods:
            profile_summary_parts.append(
                "常吃 " + "、".join(item["food"] for item in common_foods[:4])
            )
        if avoided:
            profile_summary_parts.append("已知忌口/避免 " + "、".join(avoided[:4]))
        if deviation_patterns:
            profile_summary_parts.append("近期模式: " + "；".join(deviation_patterns[:3]))
        if avg_protein:
            profile_summary_parts.append(f"近{days}天日均蛋白质约 {round(avg_protein, 1)}g")
        profile_summary = "，".join(profile_summary_parts) or "当前饮食画像数据不足。"

        current_version = existing.profile_version if existing else 0
        pref = await diet_repository.upsert_user_preference(
            user_id=user_id,
            common_foods=common_foods,
            diet_tags=list(dict.fromkeys(diet_tags)),
            avg_daily_calories_min=int(min(calories_list)) if calories_list else None,
            avg_daily_calories_max=int(max(calories_list)) if calories_list else None,
            deviation_patterns=deviation_patterns,
            stats={
                "avg_calories": round(avg_calories, 2) if avg_calories else 0.0,
                "avg_protein": round(avg_protein, 2) if avg_protein else 0.0,
                "avg_fat": round(avg_fat, 2) if avg_fat else 0.0,
                "avg_carbs": round(avg_carbs, 2) if avg_carbs else 0.0,
                "plan_adherence_score": plan_adherence_score,
                "days": days,
            },
            profile_summary=profile_summary,
            profile_version=current_version + 1,
            last_profiled_at=datetime.utcnow(),
            confidence=confidence,
        )

        await diet_repository.create_profile_snapshot(
            user_id=user_id,
            snapshot_date=end_date,
            period_days=days,
            common_foods=common_foods,
            avoided_foods=avoided,
            diet_tags=list(dict.fromkeys(diet_tags)),
            nutrition_summary={
                "avg_calories": round(avg_calories, 2) if avg_calories else 0.0,
                "avg_protein": round(avg_protein, 2) if avg_protein else 0.0,
                "avg_fat": round(avg_fat, 2) if avg_fat else 0.0,
                "avg_carbs": round(avg_carbs, 2) if avg_carbs else 0.0,
                "plan_adherence_score": plan_adherence_score,
            },
            deviation_patterns=deviation_patterns,
            profile_summary=profile_summary,
            confidence=confidence,
        )

        await semantic_memory_store.upsert_memory(
            memory_id=f"profile:{user_id}",
            user_id=user_id,
            memory_event_id=f"profile:{user_id}",
            memory_type="system_summary",
            content=profile_summary,
            importance=8,
            confidence=confidence,
            status="active",
            created_at=datetime.utcnow(),
            expires_at=None,
            metadata={"kind": "profile_summary", "days": days, "profile_version": pref.profile_version},
        )
        await diet_memory_cache.set_json(
            diet_memory_cache.profile_key(user_id, pref.profile_version),
            pref.to_dict(),
            ttl_seconds=12 * 3600,
        )
        if current_version > 0:
            await diet_memory_cache.invalidate_profile_versions(user_id, list(range(1, pref.profile_version)))

        await diet_repository.create_memory_audit(
            user_id=user_id,
            source_type="analysis",
            source_id=None,
            candidate_text=profile_summary,
            filter_stage="system",
            decision="update",
            memory_type="system_summary",
            reason=f"rebuild user profile over {days} days",
            created_memory_id=None,
        )

        return pref.to_dict()


diet_profile_service = DietProfileService()
