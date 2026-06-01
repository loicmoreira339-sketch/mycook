from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from app.rag.recipe_parser.schemas import Ingredient, RecipeParseResult, RecipeStep

DOC_NAMESPACE = uuid.UUID("406b0432-a493-46d0-9d8f-0f0c1dfac71b")

INGREDIENT_HEADERS = {"食材", "用料", "原料", "调料", "必备原料和工具"}
STEP_HEADERS = {"做法", "步骤", "烹饪步骤", "操作"}
TIP_HEADERS = {"小贴士", "注意事项", "附加内容"}
NUTRITION_HEADERS = {"营养", "营养信息"}
CATEGORY_KEYWORDS = {
    "早餐": "早餐",
    "汤": "汤品",
    "粥": "早餐",
    "沙拉": "轻食",
    "素": "素菜",
    "鸡": "家常菜",
    "鱼": "家常菜",
}
TOOL_KEYWORDS = ("锅", "铲", "烤箱", "空气炸锅", "刀", "搅拌机", "蒸锅", "平底锅")
ALLERGEN_RULES = {
    "鸡蛋": "鸡蛋",
    "蛋液": "鸡蛋",
    "牛奶": "乳制品",
    "奶油": "乳制品",
    "奶酪": "乳制品",
    "黄油": "乳制品",
    "花生": "花生",
    "虾": "海鲜",
    "蟹": "海鲜",
    "贝": "海鲜",
    "面粉": "麸质",
    "小麦": "麸质",
    "面包糠": "麸质",
}


class MarkdownRecipeParser:
    """Rule-first Markdown recipe parser for HowToCook and personal recipes."""

    def parse(
        self,
        *,
        markdown_text: str,
        source: str,
        source_type: str,
        source_scope: str,
        user_id: Optional[str] = None,
        file_name: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> RecipeParseResult:
        normalized = markdown_text.replace("\r\n", "\n").strip()
        stable_name = file_name or Path(source).name or "recipe.md"
        stable_doc_id = doc_id or str(
            uuid.uuid5(DOC_NAMESPACE, f"{source_scope}:{user_id or 'GLOBAL'}:{source}")
        )
        content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

        parse_warnings: List[str] = []
        sections = self._split_sections(normalized)

        dish_name = self._extract_dish_name(normalized, stable_name)
        if not dish_name:
            parse_warnings.append("dish_name_missing")
            dish_name = Path(stable_name).stem

        ingredients = self._parse_ingredients(sections, parse_warnings)
        steps = self._parse_steps(sections, parse_warnings)
        tips = self._parse_tips(sections)
        nutrition = self._parse_nutrition(sections)
        difficulty = self._extract_difficulty(normalized)
        category = self._infer_category(dish_name, sections, stable_name)
        prep_time = self._extract_time_minutes(normalized, ("准备", "prep"))
        cook_time = self._extract_time_minutes(normalized, ("烹饪", "cook", "操作"))
        total_time = self._extract_time_minutes(normalized, ("总", "total"))
        if total_time is None and (prep_time or cook_time):
            total_time = (prep_time or 0) + (cook_time or 0) or None
        servings = self._extract_servings(normalized)
        allergens = self._infer_allergens(ingredients)
        tags = self._infer_tags(
            normalized,
            category=category,
            difficulty=difficulty,
            total_time=total_time,
            ingredients=ingredients,
        )

        return RecipeParseResult(
            doc_id=stable_doc_id,
            source=source,
            source_type="howtocook" if source_type == "howtocook" else "personal",
            source_scope="global" if source_scope == "global" else "personal",
            user_id=user_id,
            dish_name=dish_name,
            category=category,
            difficulty=difficulty,
            prep_time_minutes=prep_time,
            cook_time_minutes=cook_time,
            total_time_minutes=total_time,
            servings=servings,
            ingredients=ingredients,
            steps=steps,
            tips=tips,
            tags=tags,
            allergens=allergens,
            nutrition=nutrition,
            raw_markdown=normalized,
            content_hash=content_hash,
            parse_warnings=parse_warnings,
        )

    def _split_sections(self, markdown_text: str) -> Dict[str, List[str]]:
        sections: Dict[str, List[str]] = {"__root__": []}
        current = "__root__"
        for line in markdown_text.splitlines():
            match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
            if match:
                current = match.group(1).strip()
                sections.setdefault(current, [])
                continue
            sections.setdefault(current, []).append(line)
        return sections

    def _extract_dish_name(self, markdown_text: str, file_name: str) -> Optional[str]:
        for line in markdown_text.splitlines():
            match = re.match(r"^\s*#\s+(.+?)\s*$", line)
            if match:
                return match.group(1).strip()
        stem = Path(file_name).stem.strip()
        return stem or None

    def _parse_ingredients(
        self,
        sections: Dict[str, List[str]],
        parse_warnings: List[str],
    ) -> List[Ingredient]:
        ingredients: List[Ingredient] = []
        role = "unknown"
        for heading, lines in sections.items():
            if heading in {"食材", "用料", "原料"}:
                role = "main"
            elif heading in {"调料"}:
                role = "seasoning"
            elif heading not in INGREDIENT_HEADERS:
                continue
            for raw in self._iter_list_items(lines):
                parsed = self._parse_ingredient_line(raw, role=role)
                if parsed:
                    ingredients.append(parsed)
        if not ingredients:
            parse_warnings.append("ingredients_missing")
        return ingredients

    def _parse_steps(
        self,
        sections: Dict[str, List[str]],
        parse_warnings: List[str],
    ) -> List[RecipeStep]:
        steps: List[RecipeStep] = []
        for heading, lines in sections.items():
            if heading not in STEP_HEADERS:
                continue
            for raw in self._iter_list_items(lines, allow_plain_lines=True):
                text = self._clean_list_prefix(raw)
                if not text:
                    continue
                order = len(steps) + 1
                steps.append(
                    RecipeStep(
                        order=order,
                        text=text,
                        tools=[tool for tool in TOOL_KEYWORDS if tool in text],
                        time_minutes=self._extract_time_minutes(text, ()),
                        raw_text=raw,
                    )
                )
        if not steps:
            parse_warnings.append("steps_missing")
        return steps

    def _parse_tips(self, sections: Dict[str, List[str]]) -> List[str]:
        tips: List[str] = []
        for heading, lines in sections.items():
            if heading not in TIP_HEADERS:
                continue
            for raw in self._iter_list_items(lines, allow_plain_lines=True):
                clean = self._clean_list_prefix(raw)
                if clean:
                    tips.append(clean)
        return tips

    def _parse_nutrition(self, sections: Dict[str, List[str]]) -> Dict[str, str]:
        nutrition: Dict[str, str] = {}
        for heading, lines in sections.items():
            if heading not in NUTRITION_HEADERS:
                continue
            for raw in self._iter_list_items(lines, allow_plain_lines=True):
                clean = self._clean_list_prefix(raw)
                if ":" in clean or "：" in clean:
                    key, value = re.split(r"[:：]", clean, maxsplit=1)
                    nutrition[key.strip().lower()] = value.strip()
        return nutrition

    def _extract_difficulty(self, markdown_text: str) -> Optional[str]:
        if "★★★★★" in markdown_text or "难度：5" in markdown_text:
            return "hard"
        if "★★★★" in markdown_text:
            return "medium_hard"
        if "★★★" in markdown_text:
            return "medium"
        if "★★" in markdown_text:
            return "easy"
        if "★" in markdown_text:
            return "very_easy"
        difficulty_map = {
            "简单": "easy",
            "快手": "easy",
            "中等": "medium",
            "困难": "hard",
        }
        for keyword, value in difficulty_map.items():
            if keyword in markdown_text:
                return value
        return None

    def _extract_time_minutes(self, text: str, anchors: Iterable[str]) -> Optional[int]:
        candidate_lines = [text]
        if anchors:
            candidate_lines = [
                line for line in text.splitlines() if any(anchor.lower() in line.lower() for anchor in anchors)
            ] or [text]
        best: Optional[int] = None
        for line in candidate_lines:
            if "半小时" in line:
                best = max(best or 0, 30)
            for hours, minutes in re.findall(r"(?:(\d+)\s*小时)?\s*(?:(\d+)\s*分(?:钟)?)?", line):
                total = 0
                if hours:
                    total += int(hours) * 60
                if minutes:
                    total += int(minutes)
                if total:
                    best = max(best or 0, total)
            for value in re.findall(r"(\d+)\s*分钟", line):
                best = max(best or 0, int(value))
        return best

    def _extract_servings(self, text: str) -> Optional[str]:
        match = re.search(r"(?:份量|份数|servings?)\s*[:：]?\s*([0-9一二三四五六八十两人份]+)", text, re.IGNORECASE)
        return match.group(1).strip() if match else None

    def _infer_category(
        self,
        dish_name: Optional[str],
        sections: Dict[str, List[str]],
        file_name: str,
    ) -> Optional[str]:
        for text in filter(None, [dish_name, file_name, " ".join(sections.keys())]):
            for keyword, category in CATEGORY_KEYWORDS.items():
                if keyword in text:
                    return category
        return None

    def _infer_allergens(self, ingredients: List[Ingredient]) -> List[str]:
        allergens: List[str] = []
        for ingredient in ingredients:
            text = ingredient.raw_text
            for keyword, allergen in ALLERGEN_RULES.items():
                if keyword in text and allergen not in allergens:
                    allergens.append(allergen)
        return allergens

    def _infer_tags(
        self,
        markdown_text: str,
        *,
        category: Optional[str],
        difficulty: Optional[str],
        total_time: Optional[int],
        ingredients: List[Ingredient],
    ) -> List[str]:
        tags: List[str] = []
        if category and category not in tags:
            tags.append(category)
        if total_time is not None and total_time <= 20:
            tags.append("快手菜")
        if difficulty in {"easy", "very_easy"}:
            tags.append("家常菜")
        ingredient_names = "|".join(item.name for item in ingredients)
        if "鸡胸" in ingredient_names or "虾仁" in ingredient_names:
            tags.append("高蛋白")
        if all("肉" not in item.name and "鸡" not in item.name and "鱼" not in item.name for item in ingredients):
            tags.append("素菜")
        if "低脂" in markdown_text:
            tags.append("低脂")
        seen: List[str] = []
        for tag in tags:
            if tag and tag not in seen:
                seen.append(tag)
        return seen

    def _iter_list_items(self, lines: List[str], allow_plain_lines: bool = False) -> List[str]:
        items: List[str] = []
        buffer: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^([-*+]|\d+[.)])\s+", stripped):
                if buffer:
                    items.append(" ".join(buffer).strip())
                    buffer = []
                items.append(stripped)
            elif allow_plain_lines:
                if re.match(r"^[^\s].{0,3}$", stripped) and buffer:
                    items.append(" ".join(buffer).strip())
                    buffer = [stripped]
                else:
                    buffer.append(stripped)
            else:
                buffer.append(stripped)
        if buffer:
            items.append(" ".join(buffer).strip())
        return items

    def _parse_ingredient_line(self, raw_line: str, role: str) -> Optional[Ingredient]:
        clean = self._clean_list_prefix(raw_line)
        if not clean:
            return None
        match = re.match(
            r"^(?P<name>[\u4e00-\u9fa5A-Za-z0-9()（）/]+?)(?:\s+|[:：])?(?P<amount>\d+(?:\.\d+)?|适量|少许|半个|一个|两个|三勺|半勺)?\s*(?P<unit>克|g|kg|毫升|ml|升|勺|汤匙|茶匙|个|颗|瓣|片|根|把|只|块)?$",
            clean,
        )
        if match:
            return Ingredient(
                name=match.group("name").strip(),
                amount=match.group("amount"),
                unit=match.group("unit"),
                role=role if role in {"main", "seasoning"} else "unknown",
                raw_text=clean,
            )
        parts = re.split(r"\s+", clean, maxsplit=1)
        return Ingredient(
            name=parts[0],
            amount=parts[1] if len(parts) > 1 else None,
            unit=None,
            role=role if role in {"main", "seasoning"} else "unknown",
            raw_text=clean,
        )

    def _clean_list_prefix(self, line: str) -> str:
        return re.sub(r"^([-*+]|\d+[.)])\s+", "", line.strip())
