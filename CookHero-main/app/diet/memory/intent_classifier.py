"""Rule-based intent classification for diet memory retrieval."""

from __future__ import annotations

import re


class DietMemoryIntentClassifier:
    """Fast rule-based classifier with deterministic routing."""

    _patterns: list[tuple[str, tuple[str, ...]]] = [
        ("memory_management", ("记住", "忘记", "删除记忆", "你记住了", "帮我记住")),
        ("today_log_query", ("今天吃了什么", "今天摄入", "今天热量", "今天蛋白质", "我今天吃")),
        ("weekly_analysis", ("这周吃得怎么样", "最近饮食", "最近是不是吃多了", "这周分析", "周报")),
        ("plan_query", ("计划吃什么", "周计划", "明天吃什么", "原计划", "今天晚餐计划")),
        ("preference_query", ("喜欢吃什么", "忌口", "不吃什么", "记得我", "偏好")),
        ("recipe_query", ("怎么做", "做法", "菜谱", "素菜", "红烧肉", "番茄炒蛋")),
        ("meal_recommendation", ("吃什么", "推荐早餐", "推荐晚餐", "适合我", "推荐菜", "晚饭吃什么")),
    ]

    def classify(self, message: str) -> str:
        text = (message or "").strip().lower()
        if not text:
            return "general_chat"

        for intent, keywords in self._patterns:
            if any(keyword in text for keyword in keywords):
                return intent

        if re.search(r"(早餐|午餐|晚餐|夜宵|加餐).*(推荐|吃什么)", text):
            return "meal_recommendation"
        if re.search(r"(热量|蛋白质|碳水|脂肪).*(今天|本周|最近)", text):
            return "today_log_query"
        if re.search(r"(以后|长期|最近).*(少油|少糖|低脂|高蛋白|清淡|控糖|减脂)", text):
            return "memory_management"

        return "general_chat"

