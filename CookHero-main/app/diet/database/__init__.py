# app/diet/database/__init__.py
"""
饮食模块数据库模型和仓库
"""

from app.diet.database.models import (
    DietPlanMealModel,
    DietLogItemModel,
    UserFoodPreferenceModel,
    UserDietMemoryEventModel,
    UserDietProfileSnapshotModel,
    UserDietDailySummaryModel,
    MemoryWriteAuditModel,
    WeeklyDietReportModel,
    UserNutritionTrendModel,
    MealType,
    DayOfWeek,
    DataSource,
    DietMemoryType,
    DietMemoryStatus,
    DietMemorySource,
)
from app.diet.database.repository import (
    DietRepository,
    diet_repository,
)

__all__ = [
    "DietPlanMealModel",
    "DietLogItemModel",
    "UserFoodPreferenceModel",
    "UserDietMemoryEventModel",
    "UserDietProfileSnapshotModel",
    "UserDietDailySummaryModel",
    "MemoryWriteAuditModel",
    "WeeklyDietReportModel",
    "UserNutritionTrendModel",
    "MealType",
    "DayOfWeek",
    "DataSource",
    "DietMemoryType",
    "DietMemoryStatus",
    "DietMemorySource",
    "DietRepository",
    "diet_repository",
]
