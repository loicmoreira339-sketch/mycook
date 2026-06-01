from __future__ import annotations

import uuid
from typing import Dict, List, Optional

from langchain_core.documents import Document

from app.rag.recipe_parser.schemas import RecipeParseResult
from app.rag.pipeline.sparse_utils import build_sparse_text

CHUNK_NAMESPACE = uuid.UUID("3b6a8b22-c8ff-457f-bef6-e90a22d6e197")


class RecipeChunker:
    """Builds recipe-aware chunks with stable IDs and rich metadata."""

    def chunk_recipe(self, recipe: RecipeParseResult) -> List[Document]:
        chunks: List[Document] = []
        base_metadata = self._base_metadata(recipe)
        chunk_specs = [
            ("summary", self._build_summary_chunk(recipe)),
            ("ingredients", self._build_ingredients_chunk(recipe)),
            ("steps", self._build_steps_chunk(recipe)),
            ("tips", self._build_tips_chunk(recipe)),
            ("nutrition", self._build_nutrition_chunk(recipe)),
            ("full", self._build_full_chunk(recipe)),
        ]
        for chunk_type, content in chunk_specs:
            if not content.strip():
                continue
            metadata = dict(base_metadata)
            metadata["chunk_type"] = chunk_type
            metadata["sparse_text"] = build_sparse_text(
                dish_name=recipe.dish_name or "",
                category=recipe.category or "",
                difficulty=recipe.difficulty or "",
                ingredient_names=[item.name for item in recipe.ingredients],
                tags=recipe.tags,
                allergens=recipe.allergens,
                chunk_type=chunk_type,
                chunk_content=content,
                section_title=chunk_type,
            )
            chunk_id = str(uuid.uuid5(CHUNK_NAMESPACE, f"{recipe.doc_id}:{chunk_type}:{recipe.content_hash}"))
            metadata["chunk_id"] = chunk_id
            chunks.append(Document(id=chunk_id, page_content=content, metadata=metadata))
        return chunks

    def _base_metadata(self, recipe: RecipeParseResult) -> Dict[str, object]:
        ingredient_names = [item.name for item in recipe.ingredients]
        return {
            "chunk_id": "",
            "doc_id": recipe.doc_id,
            "parent_id": recipe.doc_id,
            "user_id": recipe.user_id or "GLOBAL",
            "source_scope": recipe.source_scope,
            "source_type": recipe.source_type,
            "source": recipe.source,
            "dish_name": recipe.dish_name or "",
            "category": recipe.category or "",
            "difficulty": recipe.difficulty or "",
            "chunk_type": "",
            "sparse_text": "",
            "ingredients_text": "|".join(ingredient_names),
            "tags_text": "|".join(recipe.tags),
            "allergens_text": "|".join(recipe.allergens),
            "prep_time_minutes": recipe.prep_time_minutes or 0,
            "cook_time_minutes": recipe.cook_time_minutes or 0,
            "total_time_minutes": recipe.total_time_minutes or 0,
            "content_hash": recipe.content_hash,
            "data_source": "personal" if recipe.source_scope == "personal" else "recipes",
            "is_dish_index": False,
        }

    def _build_summary_chunk(self, recipe: RecipeParseResult) -> str:
        summary = [
            f"菜名: {recipe.dish_name or '未知'}",
            f"分类: {recipe.category or '未标注'}",
            f"难度: {recipe.difficulty or '未标注'}",
            f"准备时间: {self._fmt_minutes(recipe.prep_time_minutes)}",
            f"烹饪时间: {self._fmt_minutes(recipe.cook_time_minutes)}",
            f"总时间: {self._fmt_minutes(recipe.total_time_minutes)}",
            f"份量: {recipe.servings or '未标注'}",
            f"标签: {', '.join(recipe.tags) if recipe.tags else '无'}",
        ]
        if recipe.steps:
            summary.append(f"摘要: 共 {len(recipe.steps)} 步，第一步是 {recipe.steps[0].text[:80]}")
        return "\n".join(summary)

    def _build_ingredients_chunk(self, recipe: RecipeParseResult) -> str:
        if not recipe.ingredients:
            return ""
        lines = ["食材清单:"]
        for item in recipe.ingredients:
            amount = " ".join(part for part in [item.amount, item.unit] if part)
            label = f"{item.name} {amount}".strip()
            lines.append(f"- [{item.role}] {label}")
        if recipe.allergens:
            lines.append(f"过敏原: {', '.join(recipe.allergens)}")
        return "\n".join(lines)

    def _build_steps_chunk(self, recipe: RecipeParseResult) -> str:
        if not recipe.steps:
            return ""
        lines = ["步骤说明:"]
        for step in recipe.steps:
            detail = f"{step.order}. {step.text}"
            extras: List[str] = []
            if step.tools:
                extras.append(f"工具: {'/'.join(step.tools)}")
            if step.time_minutes:
                extras.append(f"时间: {step.time_minutes} 分钟")
            if extras:
                detail = f"{detail} ({'; '.join(extras)})"
            lines.append(detail)
        return "\n".join(lines)

    def _build_tips_chunk(self, recipe: RecipeParseResult) -> str:
        if not recipe.tips:
            return ""
        return "小贴士:\n" + "\n".join(f"- {tip}" for tip in recipe.tips)

    def _build_nutrition_chunk(self, recipe: RecipeParseResult) -> str:
        if not recipe.nutrition and not recipe.tags:
            return ""
        lines = ["营养信息:"]
        for key, value in recipe.nutrition.items():
            lines.append(f"- {key}: {value}")
        if recipe.tags:
            lines.append(f"适合目标: {', '.join(recipe.tags)}")
        return "\n".join(lines)

    def _build_full_chunk(self, recipe: RecipeParseResult) -> str:
        return recipe.raw_markdown[:2500]

    def _fmt_minutes(self, value: Optional[int]) -> str:
        return f"{value} 分钟" if value else "未标注"


recipe_chunker = RecipeChunker()
