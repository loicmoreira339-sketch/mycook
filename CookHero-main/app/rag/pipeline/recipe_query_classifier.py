from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class RecipeQueryIntent:
    intent: str
    preferred_chunk_types: List[str] = field(default_factory=list)
    filters: Dict[str, str] = field(default_factory=dict)
    personal_only: bool = False


class RecipeQueryClassifier:
    def classify(self, query: str) -> RecipeQueryIntent:
        query_lower = query.lower()
        personal_only = any(term in query for term in ("我的", "我上传的", "我收藏的", "个人食谱"))

        if any(term in query for term in ("怎么做", "做法", "步骤", "流程", "第几步")):
            return RecipeQueryIntent("recipe_steps", ["steps", "full"], personal_only=personal_only)
        if any(term in query for term in ("需要什么", "材料", "食材", "用料", "原料")):
            return RecipeQueryIntent("recipe_ingredients", ["ingredients", "summary"], personal_only=personal_only)
        if any(term in query for term in ("推荐", "有哪些", "适合", "可以吃什么", "菜谱")):
            return RecipeQueryIntent("recipe_recommendation", ["summary", "nutrition", "ingredients"], personal_only=personal_only)
        if any(term in query for term in ("技巧", "注意", "小贴士", "不柴", "入味", "去腥")):
            return RecipeQueryIntent("recipe_tips", ["tips", "steps", "full"], personal_only=personal_only)
        if any(term in query_lower for term in ("热量", "蛋白质", "脂肪", "碳水", "营养")):
            return RecipeQueryIntent("recipe_nutrition", ["nutrition", "summary"], personal_only=personal_only)
        return RecipeQueryIntent("general", ["summary", "full"], personal_only=personal_only)
