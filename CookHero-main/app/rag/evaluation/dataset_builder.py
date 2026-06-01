from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from sqlalchemy import select

from app.config import settings
from app.database.models import KnowledgeDocumentModel
from app.database.session import get_session_context
from app.rag.evaluation.reporting import write_jsonl
from app.rag.recipe_parser import MarkdownRecipeParser, RecipeParseResult

logger = logging.getLogger(__name__)

CORE_TASK_TARGETS = {
    "recipe_steps": 45,
    "recipe_ingredients": 50,
    "recipe_recommendation_by_ingredient": 55,
    "recipe_tips": 25,
    "recipe_recommendation_general": 20,
    "recipe_difficulty_or_time": 3,
    "recipe_nutrition": 2,
}

EXTRA_TASK_TARGETS = {
    "constraint_query": 20,
    "multi_turn_reference": 15,
}

FALLBACK_TASK_ORDER = [
    "recipe_steps",
    "recipe_ingredients",
    "recipe_recommendation_by_ingredient",
    "recipe_tips",
    "recipe_recommendation_general",
    "recipe_difficulty_or_time",
    "recipe_nutrition",
    "constraint_query",
    "multi_turn_reference",
]

STEP_TEMPLATES = [
    "{dish_name}怎么做？",
    "{dish_name}的做法是什么？",
    "怎么制作{dish_name}？",
    "{dish_name}有哪些步骤？",
    "{dish_name}详细步骤是什么？",
]

INGREDIENT_TEMPLATES = [
    "{dish_name}需要什么材料？",
    "做{dish_name}要准备哪些食材？",
    "{dish_name}用料有哪些？",
    "{dish_name}要放什么？",
    "{dish_name}需要哪些调料？",
]

TIP_TEMPLATES = [
    "{dish_name}有什么小技巧？",
    "做{dish_name}要注意什么？",
    "{dish_name}怎么做更好吃？",
    "{dish_name}有什么容易失败的地方？",
]

INGREDIENT_RECOMMENDATION_TEMPLATES = [
    "有{ingredient1}和{ingredient2}能做什么？",
    "用{ingredient1}可以做什么菜？",
    "家里有{ingredient1}，推荐一道菜",
    "{ingredient1}和{ingredient2}适合做什么？",
]

NUTRITION_TEMPLATES = [
    "{dish_name}的营养怎么样？",
    "{dish_name}热量高吗？",
    "{dish_name}适合减脂吗？",
]

TIME_TEMPLATES = [
    "{dish_name}难做吗？",
    "{dish_name}大概要做多久？",
    "{dish_name}是快手菜吗？",
]

GENERAL_QUERY_GROUPS = {
    "家常菜": ["推荐几道家常菜", "有什么简单的菜推荐？"],
    "新手菜": ["有什么适合新手做的菜？", "推荐几道简单菜谱"],
    "蔬菜类": ["推荐几道蔬菜类菜谱", "有什么蔬菜菜谱推荐？"],
    "肉菜": ["推荐几道肉菜", "有什么下饭的肉菜推荐？"],
    "凉拌菜": ["有什么凉拌菜？", "推荐几道凉拌菜"],
    "蒸菜": ["有什么蒸菜？", "推荐几道蒸菜"],
    "空气炸锅菜": ["有什么空气炸锅菜？", "推荐几道空气炸锅菜"],
    "非炒菜": ["不想炒菜，有什么推荐？", "有什么不是炒的菜推荐？"],
}


@dataclass
class RecipeRecord:
    doc_id: str
    parent_id: str
    dish_name: str
    scope: str
    user_id: Optional[str]
    category: Optional[str]
    difficulty: Optional[str]
    total_time_minutes: Optional[int]
    ingredients: list[str]
    steps: list[str]
    tips: list[str]
    tags: list[str]
    allergens: list[str]
    nutrition: dict[str, Any]
    source: str
    notes: str


class DatasetBuildError(RuntimeError):
    pass


class RAGEvalDatasetBuilder:
    def __init__(self, seed: int = 42, min_parse_quality: float = 0.0):
        self.random = random.Random(seed)
        self.min_parse_quality = min_parse_quality
        self.parser = MarkdownRecipeParser()
        self.skip_reasons: Counter[str] = Counter()
        self.dataset_warnings: list[str] = []

    async def build_dataset(
        self,
        *,
        output_path: str,
        target_size: int,
        source: str = "auto",
        include_multiturn: bool = True,
        include_constraints: bool = True,
    ) -> dict[str, Any]:
        records, actual_source = await self.load_records(source=source)
        samples = self._build_samples(
            records,
            target_size=target_size,
            include_multiturn=include_multiturn,
            include_constraints=include_constraints,
        )
        if not samples:
            raise DatasetBuildError("No evaluation samples could be generated from the real knowledge base.")

        write_jsonl(Path(output_path), samples)
        distribution = Counter(sample["task_type"] for sample in samples)
        summary = {
            "output_path": output_path,
            "dataset_size": len(samples),
            "target_size": target_size,
            "source": actual_source,
            "task_distribution": dict(distribution),
            "skipped_documents": dict(self.skip_reasons),
            "warnings": self.dataset_warnings,
        }
        logger.info("Built RAG evaluation dataset: %s", json.dumps(summary, ensure_ascii=False))
        return summary

    async def load_records(self, *, source: str) -> tuple[list[RecipeRecord], str]:
        if source not in {"auto", "postgres", "markdown"}:
            raise DatasetBuildError(f"Unsupported source: {source}")

        if source in {"auto", "postgres"}:
            try:
                records = await self._load_from_postgres()
                if records:
                    return records, "postgres"
                if source == "postgres":
                    raise DatasetBuildError("PostgreSQL is reachable but no knowledge_documents rows were found.")
            except Exception as exc:
                if source == "postgres":
                    raise DatasetBuildError(f"Failed to load real documents from PostgreSQL: {exc}") from exc
                logger.warning("PostgreSQL dataset source unavailable: %s", exc)

        if source in {"auto", "markdown"}:
            try:
                records = self._load_from_markdown()
                if records:
                    return records, "markdown"
                raise DatasetBuildError("Configured markdown source exists but no recipe markdown files were parsed.")
            except Exception as exc:
                if source == "markdown":
                    raise DatasetBuildError(f"Failed to load real markdown recipes: {exc}") from exc
                raise DatasetBuildError(
                    "Neither PostgreSQL knowledge_documents nor the configured markdown source are available."
                ) from exc

        raise DatasetBuildError("No real knowledge source is available for dataset generation.")

    async def _load_from_postgres(self) -> list[RecipeRecord]:
        async with get_session_context() as session:
            stmt = select(KnowledgeDocumentModel).order_by(KnowledgeDocumentModel.updated_at.desc())
            rows = (await session.execute(stmt)).scalars().all()

        records: list[RecipeRecord] = []
        for row in rows:
            record = self._record_from_document(row)
            if record:
                records.append(record)
        return records

    def _load_from_markdown(self) -> list[RecipeRecord]:
        base_dir = Path(settings.rag.paths.base_data_path)
        dishes_dir = base_dir / settings.rag.data_source.howtocook.path_suffix
        tips_dir = base_dir / settings.rag.data_source.howtocook.tips_path_suffix

        if not base_dir.exists():
            raise DatasetBuildError(f"Markdown base path does not exist: {base_dir}")

        markdown_files = sorted(dishes_dir.rglob("*.md")) if dishes_dir.exists() else []
        markdown_files.extend(sorted(tips_dir.rglob("*.md")) if tips_dir.exists() else [])
        if not markdown_files:
            raise DatasetBuildError(f"No markdown files found under {dishes_dir} or {tips_dir}")

        records: list[RecipeRecord] = []
        for md_file in markdown_files:
            parsed = self.parser.parse(
                markdown_text=md_file.read_text(encoding="utf-8"),
                source=str(md_file),
                source_type="howtocook",
                source_scope="global",
                file_name=md_file.name,
            )
            record = self._record_from_parsed_recipe(parsed, notes="parsed from markdown source")
            if record:
                records.append(record)
        return records

    def _record_from_document(self, row: KnowledgeDocumentModel) -> Optional[RecipeRecord]:
        metadata = row.recipe_metadata or {}
        dish_name = (row.dish_name or "").strip()
        ingredients = [
            item.get("name", "").strip()
            for item in metadata.get("ingredients", [])
            if isinstance(item, dict) and item.get("name")
        ]
        steps = [
            item.get("text", "").strip()
            for item in metadata.get("steps", [])
            if isinstance(item, dict) and item.get("text")
        ]
        tips = [str(item).strip() for item in metadata.get("tips", []) if str(item).strip()]
        tags = [str(item).strip() for item in metadata.get("tags", []) if str(item).strip()]
        allergens = [str(item).strip() for item in metadata.get("allergens", []) if str(item).strip()]
        nutrition = metadata.get("nutrition") or {}
        quality = self._parse_quality(dish_name=dish_name, ingredients=ingredients, steps=steps)
        if quality < self.min_parse_quality:
            self.skip_reasons["parse_quality_below_threshold"] += 1
            return None
        if not dish_name:
            self.skip_reasons["dish_name_missing"] += 1
            return None
        if not ingredients and not steps:
            self.skip_reasons["ingredients_and_steps_missing"] += 1
            return None
        return RecipeRecord(
            doc_id=str(row.id),
            parent_id=str(row.id),
            dish_name=dish_name,
            scope=row.source_scope if row.source_scope in {"global", "personal"} else "global",
            user_id=str(row.user_id) if row.user_id else None,
            category=row.category,
            difficulty=row.difficulty,
            total_time_minutes=metadata.get("total_time_minutes"),
            ingredients=ingredients,
            steps=steps,
            tips=tips,
            tags=tags,
            allergens=allergens,
            nutrition=nutrition if isinstance(nutrition, dict) else {},
            source=row.source,
            notes="loaded from knowledge_documents",
        )

    def _record_from_parsed_recipe(self, parsed: RecipeParseResult, *, notes: str) -> Optional[RecipeRecord]:
        quality = self._parse_quality(
            dish_name=parsed.dish_name or "",
            ingredients=[item.name for item in parsed.ingredients],
            steps=[item.text for item in parsed.steps],
        )
        if quality < self.min_parse_quality:
            self.skip_reasons["parse_quality_below_threshold"] += 1
            return None
        if not parsed.dish_name:
            self.skip_reasons["dish_name_missing"] += 1
            return None
        if not parsed.ingredients and not parsed.steps:
            self.skip_reasons["ingredients_and_steps_missing"] += 1
            return None
        return RecipeRecord(
            doc_id=parsed.doc_id,
            parent_id=parsed.doc_id,
            dish_name=parsed.dish_name,
            scope=parsed.source_scope,
            user_id=parsed.user_id,
            category=parsed.category,
            difficulty=parsed.difficulty,
            total_time_minutes=parsed.total_time_minutes,
            ingredients=[item.name for item in parsed.ingredients if item.name],
            steps=[item.text for item in parsed.steps if item.text],
            tips=[item for item in parsed.tips if item],
            tags=[item for item in parsed.tags if item],
            allergens=[item for item in parsed.allergens if item],
            nutrition=parsed.nutrition,
            source=parsed.source,
            notes=notes,
        )

    def _build_samples(
        self,
        records: list[RecipeRecord],
        *,
        target_size: int,
        include_multiturn: bool,
        include_constraints: bool,
    ) -> list[dict[str, Any]]:
        if not records:
            return []

        candidates_by_task = self._build_candidate_pools(
            records,
            include_multiturn=include_multiturn,
            include_constraints=include_constraints,
        )
        quotas = self._build_quota_plan(
            target_size=target_size,
            include_multiturn=include_multiturn,
            include_constraints=include_constraints,
        )
        selected = self._select_samples(
            candidates_by_task=candidates_by_task,
            quotas=quotas,
            target_size=target_size,
        )
        self.random.shuffle(selected)
        for index, sample in enumerate(selected, start=1):
            sample["id"] = f"q{index:04d}"
            sample.pop("_involved_dishes", None)
        return selected

    def _build_candidate_pools(
        self,
        records: list[RecipeRecord],
        *,
        include_multiturn: bool,
        include_constraints: bool,
    ) -> dict[str, list[dict[str, Any]]]:
        candidates_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        query_seen: set[str] = set()

        shuffled_records = list(records)
        self.random.shuffle(shuffled_records)

        for record in shuffled_records:
            for task_type, candidates in (
                ("recipe_steps", self._make_recipe_steps(record)),
                ("recipe_ingredients", self._make_recipe_ingredients(record)),
                ("recipe_recommendation_by_ingredient", self._make_recommend_by_ingredient(record)),
                ("recipe_tips", self._make_recipe_tips(record)),
                ("recipe_nutrition", self._make_recipe_nutrition(record)),
                ("recipe_difficulty_or_time", self._make_recipe_difficulty_or_time(record)),
            ):
                for sample in candidates:
                    self._append_candidate(candidates_by_task, task_type, sample, query_seen)

            if include_constraints:
                for sample in self._make_constraint_query(record):
                    self._append_candidate(candidates_by_task, "constraint_query", sample, query_seen)
            if include_multiturn:
                for sample in self._make_multiturn(record):
                    self._append_candidate(candidates_by_task, "multi_turn_reference", sample, query_seen)

        for sample in self._make_general_recommendations(records):
            self._append_candidate(candidates_by_task, "recipe_recommendation_general", sample, query_seen)

        return candidates_by_task

    def _append_candidate(
        self,
        candidates_by_task: dict[str, list[dict[str, Any]]],
        task_type: str,
        sample: Optional[dict[str, Any]],
        query_seen: set[str],
    ) -> None:
        if not sample:
            return
        query_key = sample["query"].strip().lower()
        if not query_key or query_key in query_seen:
            self.skip_reasons["duplicate_query_filtered"] += 1
            return
        if not sample.get("expected_answer_keywords"):
            self.skip_reasons["empty_expected_answer_keywords"] += 1
            return
        query_seen.add(query_key)
        candidates_by_task[task_type].append(sample)

    def _build_quota_plan(
        self,
        *,
        target_size: int,
        include_multiturn: bool,
        include_constraints: bool,
    ) -> dict[str, int]:
        active_targets = dict(CORE_TASK_TARGETS)
        extras: dict[str, int] = {}
        if include_constraints:
            extras["constraint_query"] = EXTRA_TASK_TARGETS["constraint_query"]
        if include_multiturn:
            extras["multi_turn_reference"] = EXTRA_TASK_TARGETS["multi_turn_reference"]

        total_core = sum(active_targets.values())
        quotas: dict[str, int] = {}
        if target_size >= total_core:
            quotas.update(active_targets)
            remaining = target_size - total_core
            if remaining > 0 and extras:
                extra_total = sum(extras.values())
                assigned = 0
                extra_names = list(extras.keys())
                for name in extra_names[:-1]:
                    count = round(extras[name] / extra_total * remaining)
                    quotas[name] = count
                    assigned += count
                quotas[extra_names[-1]] = max(remaining - assigned, 0)
            return quotas

        running_total = 0
        task_names = list(active_targets.keys())
        for name in task_names[:-1]:
            count = round(active_targets[name] / total_core * target_size)
            quotas[name] = count
            running_total += count
        quotas[task_names[-1]] = max(target_size - running_total, 0)
        return quotas

    def _select_samples(
        self,
        *,
        candidates_by_task: dict[str, list[dict[str, Any]]],
        quotas: dict[str, int],
        target_size: int,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        selected_ids: set[int] = set()
        per_dish_total: Counter[str] = Counter()
        per_dish_task: dict[str, Counter[str]] = defaultdict(Counter)

        for task_type, quota in quotas.items():
            task_candidates = list(candidates_by_task.get(task_type, []))
            self.random.shuffle(task_candidates)
            added = 0
            for sample in task_candidates:
                if added >= quota:
                    break
                if not self._can_take_sample(sample, task_type, per_dish_total, per_dish_task):
                    continue
                selected.append(sample)
                selected_ids.add(id(sample))
                self._apply_sample_counts(sample, task_type, per_dish_total, per_dish_task)
                added += 1

        if len(selected) < target_size:
            for task_type in FALLBACK_TASK_ORDER:
                task_candidates = list(candidates_by_task.get(task_type, []))
                self.random.shuffle(task_candidates)
                for sample in task_candidates:
                    if len(selected) >= target_size:
                        break
                    if id(sample) in selected_ids:
                        continue
                    if not self._can_take_sample(sample, task_type, per_dish_total, per_dish_task):
                        continue
                    selected.append(sample)
                    selected_ids.add(id(sample))
                    self._apply_sample_counts(sample, task_type, per_dish_total, per_dish_task)
                if len(selected) >= target_size:
                    break

        if len(selected) < target_size:
            capacities = {task_type: len(samples) for task_type, samples in candidates_by_task.items()}
            self.dataset_warnings.append(
                f"dataset_size={len(selected)} did not reach target_size={target_size}; "
                f"available_candidates={capacities}; strict limits and query deduplication reduced fill rate."
            )

        return selected[:target_size]

    def _can_take_sample(
        self,
        sample: dict[str, Any],
        task_type: str,
        per_dish_total: Counter[str],
        per_dish_task: dict[str, Counter[str]],
    ) -> bool:
        for dish_name in sample.get("_involved_dishes", []):
            if per_dish_total[dish_name] >= 5:
                return False
            if per_dish_task[dish_name][task_type] >= 2:
                return False
        return True

    def _apply_sample_counts(
        self,
        sample: dict[str, Any],
        task_type: str,
        per_dish_total: Counter[str],
        per_dish_task: dict[str, Counter[str]],
    ) -> None:
        for dish_name in sample.get("_involved_dishes", []):
            per_dish_total[dish_name] += 1
            per_dish_task[dish_name][task_type] += 1

    def _base_sample(self, record: RecipeRecord, *, task_type: str, query: str) -> dict[str, Any]:
        return {
            "id": "",
            "task_type": task_type,
            "query": query,
            "history": [],
            "scope": record.scope,
            "user_id": record.user_id,
            "expected_doc_ids": [record.doc_id],
            "expected_parent_ids": [record.parent_id],
            "expected_dish_names": [record.dish_name],
            "expected_chunk_types": [],
            "expected_answer_keywords": [],
            "forbidden_ingredients": [],
            "expected_tool": "knowledge_base_search",
            "expected_tool_query_keywords": [record.dish_name],
            "notes": record.notes,
            "_involved_dishes": [record.dish_name],
        }

    def _make_recipe_steps(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.steps:
            return []
        keywords = self._keywords_from_texts(record.steps, record.ingredients, [record.dish_name])
        if not keywords:
            return []
        queries = self._render_templates(STEP_TEMPLATES, dish_name=record.dish_name, limit=2)
        samples = []
        for query in queries:
            sample = self._base_sample(record, task_type="recipe_steps", query=query)
            sample["expected_chunk_types"] = ["steps", "full"]
            sample["expected_answer_keywords"] = keywords
            samples.append(sample)
        return samples

    def _make_recipe_ingredients(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.ingredients:
            return []
        keywords = self._keywords_from_texts(record.ingredients, [record.dish_name])
        if not keywords:
            return []
        queries = self._render_templates(INGREDIENT_TEMPLATES, dish_name=record.dish_name, limit=2)
        samples = []
        for query in queries:
            sample = self._base_sample(record, task_type="recipe_ingredients", query=query)
            sample["expected_chunk_types"] = ["ingredients", "summary"]
            sample["expected_answer_keywords"] = keywords
            samples.append(sample)
        return samples

    def _make_recommend_by_ingredient(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.ingredients:
            return []
        ingredient_pairs = self._recommendation_ingredient_pairs(record.ingredients)
        samples = []
        for ingredient1, ingredient2 in ingredient_pairs[:2]:
            keywords = self._keywords_from_texts([record.dish_name, ingredient1, ingredient2] if ingredient2 else [record.dish_name, ingredient1])
            if not keywords:
                continue
            queries = self._render_templates(
                INGREDIENT_RECOMMENDATION_TEMPLATES,
                dish_name=record.dish_name,
                ingredient1=ingredient1,
                ingredient2=ingredient2 or ingredient1,
                limit=1 if ingredient2 is None else 2,
            )
            for query in queries[:2]:
                sample = self._base_sample(record, task_type="recipe_recommendation_by_ingredient", query=query)
                sample["expected_chunk_types"] = ["summary", "ingredients"]
                sample["expected_answer_keywords"] = keywords
                sample["expected_tool_query_keywords"] = [record.dish_name, ingredient1] + ([ingredient2] if ingredient2 else [])
                samples.append(sample)
                if len(samples) >= 2:
                    return samples
        return samples

    def _make_recipe_tips(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.tips:
            return []
        keywords = self._keywords_from_texts(record.tips, record.steps, [record.dish_name])
        if not keywords:
            return []
        queries = self._render_templates(TIP_TEMPLATES, dish_name=record.dish_name, limit=2)
        samples = []
        for query in queries:
            sample = self._base_sample(record, task_type="recipe_tips", query=query)
            sample["expected_chunk_types"] = ["tips", "steps", "full"]
            sample["expected_answer_keywords"] = keywords
            samples.append(sample)
        return samples

    def _make_recipe_nutrition(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.nutrition and not record.tags:
            return []
        keywords = self._keywords_from_texts(
            [f"{key} {value}" for key, value in record.nutrition.items()],
            record.tags,
            [record.dish_name],
        )
        if not keywords:
            return []
        query = self.random.choice(NUTRITION_TEMPLATES).format(dish_name=record.dish_name)
        sample = self._base_sample(record, task_type="recipe_nutrition", query=query)
        sample["expected_chunk_types"] = ["nutrition", "summary"]
        sample["expected_answer_keywords"] = keywords
        return [sample]

    def _make_recipe_difficulty_or_time(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.difficulty and not record.total_time_minutes:
            return []
        keywords = self._keywords_from_texts(
            [record.difficulty] if record.difficulty else [],
            [f"{record.total_time_minutes} 分钟"] if record.total_time_minutes else [],
            [record.dish_name],
        )
        if not keywords:
            return []
        templates = list(TIME_TEMPLATES)
        self.random.shuffle(templates)
        query = templates[0].format(dish_name=record.dish_name)
        sample = self._base_sample(record, task_type="recipe_difficulty_or_time", query=query)
        sample["expected_chunk_types"] = ["summary", "full"]
        sample["expected_answer_keywords"] = keywords
        return [sample]

    def _make_constraint_query(self, record: RecipeRecord) -> list[dict[str, Any]]:
        forbidden = list(record.allergens[:1])
        if not forbidden:
            inferred = [item for item in record.ingredients if any(token in item for token in ("花生", "虾", "蛋", "牛奶", "面粉"))]
            forbidden = inferred[:1]
        if not forbidden:
            return []
        keywords = self._keywords_from_texts(record.ingredients[:5], [record.dish_name])
        if not keywords:
            return []
        sample = self._base_sample(
            record,
            task_type="constraint_query",
            query=f"不吃{forbidden[0]}，可以做{record.dish_name}吗？",
        )
        sample["expected_chunk_types"] = ["summary", "ingredients"]
        sample["expected_answer_keywords"] = keywords
        sample["forbidden_ingredients"] = forbidden
        return [sample]

    def _make_multiturn(self, record: RecipeRecord) -> list[dict[str, Any]]:
        if not record.steps and not record.ingredients and not record.tips:
            return []
        if record.steps:
            query = "第一个怎么做？"
            chunk_types = ["steps", "full"]
            keywords = self._keywords_from_texts(record.steps, [record.dish_name])
        elif record.ingredients:
            query = "第一个需要什么材料？"
            chunk_types = ["ingredients", "summary"]
            keywords = self._keywords_from_texts(record.ingredients, [record.dish_name])
        else:
            query = "刚才那个有什么小技巧？"
            chunk_types = ["tips", "steps", "full"]
            keywords = self._keywords_from_texts(record.tips, [record.dish_name])
        if not keywords:
            return []
        history = [
            {"role": "user", "content": f"有{record.ingredients[0] if record.ingredients else record.dish_name}可以做什么？"},
            {"role": "assistant", "content": f"可以做{record.dish_name}。"},
        ]
        sample = self._base_sample(record, task_type="multi_turn_reference", query=query)
        sample["history"] = history
        sample["expected_chunk_types"] = chunk_types
        sample["expected_answer_keywords"] = keywords
        sample["expected_tool_query_keywords"] = [record.dish_name]
        return [sample]

    def _make_general_recommendations(self, records: list[RecipeRecord]) -> list[dict[str, Any]]:
        grouped = self._build_general_groups(records)
        samples: list[dict[str, Any]] = []
        for group_name, query_templates in GENERAL_QUERY_GROUPS.items():
            group_records = grouped.get(group_name, [])
            if len(group_records) < 2:
                continue
            for query in query_templates:
                sample = self._build_general_sample(query=query, records=group_records)
                if sample:
                    samples.append(sample)

        for category, group_records in grouped.items():
            if category in GENERAL_QUERY_GROUPS or len(group_records) < 2:
                continue
            queries = [
                f"推荐几道{category}",
                f"有什么{category}推荐？",
            ]
            for query in queries:
                sample = self._build_general_sample(query=query, records=group_records)
                if sample:
                    samples.append(sample)
        return samples

    def _build_general_groups(self, records: list[RecipeRecord]) -> dict[str, list[RecipeRecord]]:
        groups: dict[str, list[RecipeRecord]] = defaultdict(list)
        for record in records:
            groups["家常菜"].append(record)
            if record.difficulty and record.difficulty.lower() in {"easy", "very_easy", "medium"}:
                groups["新手菜"].append(record)
            if self._is_vegetable_recipe(record):
                groups["蔬菜类"].append(record)
            if self._is_meat_recipe(record):
                groups["肉菜"].append(record)
            if self._has_cooking_method(record, ("凉拌", "拌")):
                groups["凉拌菜"].append(record)
            if self._has_cooking_method(record, ("蒸", "清蒸")):
                groups["蒸菜"].append(record)
            if self._has_cooking_method(record, ("空气炸锅",)):
                groups["空气炸锅菜"].append(record)
            if not self._has_cooking_method(record, ("炒", "爆炒", "翻炒")):
                groups["非炒菜"].append(record)
            if record.category:
                groups[record.category].append(record)
        return groups

    def _build_general_sample(self, *, query: str, records: list[RecipeRecord]) -> Optional[dict[str, Any]]:
        unique_records = self._unique_records(records)[:4]
        if len(unique_records) < 2:
            return None
        expected_dish_names = [item.dish_name for item in unique_records]
        keywords = self._keywords_from_texts(
            expected_dish_names,
            [ingredient for item in unique_records for ingredient in item.ingredients[:2]],
            [step for item in unique_records for step in item.steps[:1]],
        )
        if not keywords:
            return None
        return {
            "id": "",
            "task_type": "recipe_recommendation_general",
            "query": query,
            "history": [],
            "scope": "global",
            "user_id": None,
            "expected_doc_ids": [item.doc_id for item in unique_records],
            "expected_parent_ids": [item.parent_id for item in unique_records],
            "expected_dish_names": expected_dish_names,
            "expected_chunk_types": ["summary", "ingredients", "full"],
            "expected_answer_keywords": keywords,
            "forbidden_ingredients": [],
            "expected_tool": "knowledge_base_search",
            "expected_tool_query_keywords": self._keywords_from_texts([query], expected_dish_names[:2]),
            "notes": "auto-generated from grouped recipe metadata",
            "_involved_dishes": expected_dish_names,
        }

    def _render_templates(self, templates: list[str], *, limit: int, **kwargs: str) -> list[str]:
        pool = list(templates)
        self.random.shuffle(pool)
        rendered: list[str] = []
        for template in pool:
            query = template.format(**kwargs).strip()
            if query and query not in rendered:
                rendered.append(query)
            if len(rendered) >= limit:
                break
        return rendered

    def _recommendation_ingredient_pairs(self, ingredients: list[str]) -> list[tuple[str, Optional[str]]]:
        unique = []
        for ingredient in ingredients:
            if ingredient and ingredient not in unique:
                unique.append(ingredient)
        pairs: list[tuple[str, Optional[str]]] = []
        if unique:
            pairs.append((unique[0], unique[1] if len(unique) > 1 else None))
        if len(unique) > 1:
            pairs.append((unique[0], unique[1]))
        if len(unique) > 2:
            pairs.append((unique[1], unique[2]))
        return pairs

    def _unique_records(self, records: list[RecipeRecord]) -> list[RecipeRecord]:
        seen: set[str] = set()
        unique_records: list[RecipeRecord] = []
        for record in records:
            if record.dish_name in seen:
                continue
            seen.add(record.dish_name)
            unique_records.append(record)
        self.random.shuffle(unique_records)
        return unique_records

    def _is_vegetable_recipe(self, record: RecipeRecord) -> bool:
        if record.category and any(token in record.category for token in ("素", "蔬菜", "凉拌")):
            return True
        return bool(record.ingredients) and all(
            not any(token in ingredient for token in ("肉", "鸡", "鸭", "牛", "猪", "鱼", "虾", "排骨"))
            for ingredient in record.ingredients
        )

    def _is_meat_recipe(self, record: RecipeRecord) -> bool:
        return any(
            any(token in ingredient for token in ("肉", "鸡", "鸭", "牛", "猪", "鱼", "虾", "排骨"))
            for ingredient in record.ingredients
        )

    def _has_cooking_method(self, record: RecipeRecord, method_tokens: tuple[str, ...]) -> bool:
        searchable = " ".join(filter(None, [record.category, *record.steps, *record.tips, *record.tags]))
        return any(token in searchable for token in method_tokens)

    def _keywords_from_texts(self, *groups: Iterable[str]) -> list[str]:
        keywords: list[str] = []
        for group in groups:
            for item in group:
                text = str(item).strip()
                if not text:
                    continue
                text = text.replace("：", " ").replace(":", " ").replace("，", " ").replace(",", " ")
                for token in text.split():
                    token = token.strip("。、；;()（）[]【】")
                    if len(token) < 2:
                        continue
                    if token not in keywords:
                        keywords.append(token)
                    if len(keywords) >= 5:
                        return keywords
        return keywords

    def _parse_quality(self, *, dish_name: str, ingredients: list[str], steps: list[str]) -> float:
        score = 0.0
        if dish_name:
            score += 0.4
        if ingredients:
            score += 0.3
        if steps:
            score += 0.3
        return score
