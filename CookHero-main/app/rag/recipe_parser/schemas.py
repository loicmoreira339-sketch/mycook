from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class Ingredient(BaseModel):
    name: str
    amount: Optional[str] = None
    unit: Optional[str] = None
    role: Literal["main", "seasoning", "unknown"] = "unknown"
    raw_text: str


class RecipeStep(BaseModel):
    order: int
    text: str
    tools: List[str] = Field(default_factory=list)
    time_minutes: Optional[int] = None
    raw_text: str


class RecipeParseResult(BaseModel):
    doc_id: str
    source: str
    source_type: Literal["howtocook", "personal"]
    source_scope: Literal["global", "personal"]
    user_id: Optional[str] = None
    dish_name: Optional[str] = None
    category: Optional[str] = None
    difficulty: Optional[str] = None
    prep_time_minutes: Optional[int] = None
    cook_time_minutes: Optional[int] = None
    total_time_minutes: Optional[int] = None
    servings: Optional[str] = None
    ingredients: List[Ingredient] = Field(default_factory=list)
    steps: List[RecipeStep] = Field(default_factory=list)
    tips: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    allergens: List[str] = Field(default_factory=list)
    nutrition: Dict[str, Any] = Field(default_factory=dict)
    raw_markdown: str
    content_hash: str
    parse_warnings: List[str] = Field(default_factory=list)

    def recipe_metadata(self) -> Dict[str, Any]:
        return {
            "ingredients": [item.model_dump() for item in self.ingredients],
            "steps": [item.model_dump() for item in self.steps],
            "tips": list(self.tips),
            "tags": list(self.tags),
            "allergens": list(self.allergens),
            "nutrition": dict(self.nutrition),
            "prep_time_minutes": self.prep_time_minutes,
            "cook_time_minutes": self.cook_time_minutes,
            "total_time_minutes": self.total_time_minutes,
            "servings": self.servings,
        }
