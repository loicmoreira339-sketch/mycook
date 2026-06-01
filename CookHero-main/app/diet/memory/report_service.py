"""Weekly diet report generation service."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from statistics import mean
from typing import Any

from app.diet.database.repository import diet_repository
from app.diet.memory.memory_writer import memory_writer


class WeeklyDietReportService:
    async def generate_weekly_report(
        self, user_id: str, week_start_date: date
    ) -> dict[str, Any]:
        week_end_date = week_start_date + timedelta(days=6)
        items = await diet_repository.get_log_items_by_date_range(user_id, week_start_date, week_end_date)
        plan_meals = await diet_repository.get_plan_meals_by_date_range(user_id, week_start_date, week_end_date)

        daily = defaultdict(lambda: {"calories": 0.0, "protein": 0.0, "fat": 0.0, "carbs": 0.0, "meals": set()})
        for item in items:
            row = daily[item.log_date]
            row["calories"] += item.calories or 0
            row["protein"] += item.protein or 0
            row["fat"] += item.fat or 0
            row["carbs"] += item.carbs or 0
            row["meals"].add(item.meal_type)

        totals = {
            "calories": round(sum(row["calories"] for row in daily.values()), 2),
            "protein": round(sum(row["protein"] for row in daily.values()), 2),
            "fat": round(sum(row["fat"] for row in daily.values()), 2),
            "carbs": round(sum(row["carbs"] for row in daily.values()), 2),
        }
        avg = {
            "calories": round(mean([row["calories"] for row in daily.values()]) if daily else 0.0, 2),
            "protein": round(mean([row["protein"] for row in daily.values()]) if daily else 0.0, 2),
            "fat": round(mean([row["fat"] for row in daily.values()]) if daily else 0.0, 2),
            "carbs": round(mean([row["carbs"] for row in daily.values()]) if daily else 0.0, 2),
        }
        plan_map = {(meal.plan_date, meal.meal_type) for meal in plan_meals}
        actual_map = {(item.log_date, item.meal_type) for item in items}
        plan_adherence = {
            "planned_meals": len(plan_map),
            "logged_meals": len(actual_map),
            "matched_meals": len(plan_map & actual_map),
            "score": round(len(plan_map & actual_map) / len(plan_map), 3) if plan_map else 0.0,
        }

        problems: list[str] = []
        if avg["protein"] < 60:
            problems.append("本周平均蛋白质摄入偏低")
        if any("breakfast" not in row["meals"] for row in daily.values()):
            problems.append("本周部分天数早餐缺失")
        if plan_adherence["score"] < 0.5 and plan_map:
            problems.append("饮食计划执行率偏低")

        suggestions: list[str] = []
        if "本周平均蛋白质摄入偏低" in problems:
            suggestions.append("下周每餐增加优质蛋白来源，如鸡蛋、鸡胸肉、豆制品。")
        if "本周部分天数早餐缺失" in problems:
            suggestions.append("准备更快完成的早餐选项，减少漏餐。")
        if "饮食计划执行率偏低" in problems:
            suggestions.append("将计划中的菜品替换为更容易执行的日常餐食。")

        summary = (
            f"本周总热量 {totals['calories']} kcal，日均热量 {avg['calories']} kcal，"
            f"计划执行率 {round(plan_adherence['score'] * 100, 1)}%。"
        )
        if problems:
            summary += " 重点问题: " + "；".join(problems[:3])

        report = await diet_repository.upsert_weekly_report(
            user_id=user_id,
            week_start_date=week_start_date,
            week_end_date=week_end_date,
            summary=summary,
            nutrition_totals=totals,
            nutrition_avg=avg,
            plan_adherence=plan_adherence,
            problems=problems,
            suggestions=suggestions,
            updated_at=datetime.utcnow(),
        )

        for problem in problems:
            await memory_writer.write_memory_from_candidate(
                candidate=memory_writer.build_system_candidate(
                    user_id=user_id,
                    memory_type="nutrition_issue",
                    content=problem,
                    normalized_key=f"weekly_issue:{week_start_date.isoformat()}:{problem[:32]}",
                    source="weekly_report",
                    confidence=0.75,
                    importance=6,
                    expires_at=datetime.utcnow() + timedelta(days=21),
                    value_json={"week_start_date": week_start_date.isoformat()},
                ),
                source_type="weekly_report",
                source_id=str(report.id),
            )

        return report.to_dict()


weekly_diet_report_service = WeeklyDietReportService()
