"""Memory writing and maintenance workflows."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from typing import Optional

from app.diet.database.repository import diet_repository
from app.diet.memory.memory_cache import diet_memory_cache
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.schemas import MemoryCandidate
from app.diet.memory.semantic_memory_store import semantic_memory_store


class MemoryWriter:
    KEYWORDS = (
        "不吃",
        "讨厌",
        "过敏",
        "喜欢",
        "偏好",
        "减脂",
        "增肌",
        "控糖",
        "不能吃",
        "不想吃",
        "以后",
        "长期",
        "最近",
        "少油",
        "少糖",
        "低脂",
        "高蛋白",
        "清淡",
        "忌口",
        "乳糖不耐受",
    )

    def should_consider_message(self, message: str) -> bool:
        text = (message or "").strip()
        return any(keyword in text for keyword in self.KEYWORDS)

    def build_system_candidate(
        self,
        *,
        user_id: str,
        memory_type: str,
        content: str,
        normalized_key: str,
        source: str,
        confidence: float,
        importance: int,
        expires_at: Optional[datetime] = None,
        value_json: Optional[dict] = None,
    ) -> MemoryCandidate:
        return MemoryCandidate(
            user_id=user_id,
            memory_type=memory_type,
            content=content,
            normalized_key=normalized_key,
            value_json=value_json or {},
            source=source,
            confidence=confidence,
            importance=importance,
            expires_at=expires_at,
            evidence={"generated_at": datetime.utcnow().isoformat()},
            valid_from=datetime.utcnow(),
        )

    def extract_memory_candidates(
        self,
        *,
        user_id: str,
        message: str,
        conversation_id: Optional[str] = None,
    ) -> list[MemoryCandidate]:
        text = (message or "").strip()
        if not self.should_consider_message(text):
            return []

        candidates: list[MemoryCandidate] = []
        evidence = {"source_message": text, "conversation_id": conversation_id}

        restriction_patterns = [
            (r"我?不吃(?P<food>[\u4e00-\u9fa5A-Za-z0-9]+)", "avoid_food"),
            (r"我?不能吃(?P<food>[\u4e00-\u9fa5A-Za-z0-9]+)", "avoid_food"),
            (r"我?讨厌(?P<food>[\u4e00-\u9fa5A-Za-z0-9]+)", "avoid_food"),
            (r"我?.*(乳糖不耐受)", "restriction"),
            (r"我?.*(过敏)", "restriction"),
            (r"我?.*不能吃太辣", "avoid_spicy"),
        ]
        for pattern, key_type in restriction_patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            food = match.groupdict().get("food")
            normalized_key = (
                f"avoid_food:{food}" if food else f"restriction:{key_type}"
            )
            content = f"用户不吃{food}。" if food else text
            if "乳糖不耐受" in text:
                normalized_key = "restriction:lactose_intolerance"
                content = "用户乳糖不耐受。"
            elif "过敏" in text:
                normalized_key = "restriction:allergy"
            elif "太辣" in text:
                normalized_key = "restriction:avoid_spicy"
                content = "用户不能吃太辣。"
            candidates.append(
                MemoryCandidate(
                    user_id=user_id,
                    memory_type="restriction",
                    content=content,
                    normalized_key=normalized_key,
                    value_json={"food": food, "action": "avoid"} if food else {"text": text},
                    evidence=evidence,
                    source="conversation",
                    confidence=1.0,
                    importance=9 if ("过敏" in text or "乳糖不耐受" in text) else 8,
                    valid_from=datetime.utcnow(),
                )
            )

        goal_match = re.search(r"(减脂|增肌|控糖|控卡|高蛋白|低脂)", text)
        if goal_match:
            goal = goal_match.group(1)
            candidates.append(
                MemoryCandidate(
                    user_id=user_id,
                    memory_type="health_goal",
                    content=f"用户当前目标是{goal}。",
                    normalized_key=f"goal:{goal}",
                    value_json={"goal": goal},
                    evidence=evidence,
                    source="conversation",
                    confidence=1.0,
                    importance=8,
                    valid_from=datetime.utcnow(),
                )
            )

        if re.search(r"(喜欢|偏好).*(清淡|少油|少糖|低脂|高蛋白)", text):
            style = re.search(r"(清淡|少油|少糖|低脂|高蛋白)", text)
            if style:
                label = style.group(1)
                candidates.append(
                    MemoryCandidate(
                        user_id=user_id,
                        memory_type="explicit_preference",
                        content=f"用户偏好{label}饮食。",
                        normalized_key=f"preference:{label}",
                        value_json={"style": label},
                        evidence=evidence,
                        source="conversation",
                        confidence=1.0,
                        importance=7,
                        valid_from=datetime.utcnow(),
                    )
                )

        if re.search(r"以后.*少油", text):
            candidates.append(
                MemoryCandidate(
                    user_id=user_id,
                    memory_type="explicit_preference",
                    content="以后给用户推荐菜时应优先少油。",
                    normalized_key="preference:less_oil",
                    value_json={"style": "less_oil"},
                    evidence=evidence,
                    source="conversation",
                    confidence=1.0,
                    importance=7,
                    valid_from=datetime.utcnow(),
                )
            )

        if re.search(r"(现在可以吃|可以吃了)(?P<food>[\u4e00-\u9fa5A-Za-z0-9]+)", text):
            food = re.search(r"(现在可以吃|可以吃了)(?P<food>[\u4e00-\u9fa5A-Za-z0-9]+)", text).group("food")
            candidates.append(
                MemoryCandidate(
                    user_id=user_id,
                    memory_type="explicit_preference",
                    content=f"用户现在可以吃{food}。",
                    normalized_key=f"allow_food:{food}",
                    value_json={"food": food, "conflict_keys": [f"avoid_food:{food}"]},
                    evidence=evidence,
                    source="conversation",
                    confidence=1.0,
                    importance=7,
                    valid_from=datetime.utcnow(),
                )
            )

        unique: dict[str, MemoryCandidate] = {}
        for candidate in candidates:
            unique[candidate.normalized_key or candidate.content] = candidate
        return list(unique.values())

    async def write_memory_from_candidate(
        self,
        *,
        candidate: MemoryCandidate,
        source_type: str,
        source_id: Optional[str] = None,
    ) -> dict:
        normalized_key = candidate.normalized_key or candidate.content[:64]
        lock_key = diet_memory_cache.memory_write_lock_key(candidate.user_id, normalized_key)
        lock_acquired = await diet_memory_cache.acquire_lock(lock_key, ttl_seconds=30)
        if not lock_acquired:
            return {"decision": "skip", "reason": "write lock not acquired"}

        try:
            existing = []
            if candidate.normalized_key:
                existing = await memory_repository.get_active_by_normalized_key(
                    candidate.user_id, candidate.normalized_key
                )

            if existing:
                target = existing[0]
                merged_evidence = dict(target.evidence or {})
                merged_evidence.update(candidate.evidence or {})
                updated = await memory_repository.update_event(
                    str(target.id),
                    content=candidate.content,
                    value_json=candidate.value_json,
                    evidence=merged_evidence,
                    confidence=max(target.confidence, candidate.confidence),
                    importance=max(target.importance, candidate.importance),
                    expires_at=candidate.expires_at or target.expires_at,
                )
                await memory_repository.create_audit(
                    user_id=candidate.user_id,
                    source_type=source_type,
                    source_id=source_id,
                    candidate_text=candidate.content,
                    filter_stage="system",
                    decision="update",
                    memory_type=candidate.memory_type,
                    reason="same normalized_key updated",
                    created_memory_id=updated.id if updated else None,
                )
                if updated and self._should_vectorize(updated.memory_type, updated.content):
                    await semantic_memory_store.upsert_memory(
                        memory_id=str(updated.id),
                        user_id=updated.user_id,
                        memory_event_id=str(updated.id),
                        memory_type=updated.memory_type,
                        content=updated.content,
                        importance=updated.importance,
                        confidence=updated.confidence,
                        status=updated.status,
                        created_at=updated.created_at,
                        expires_at=updated.expires_at,
                        metadata={"normalized_key": updated.normalized_key},
                    )
                return {"decision": "update", "memory_id": str(target.id)}

            conflict_keys = (candidate.value_json or {}).get("conflict_keys", [])
            for conflict_key in conflict_keys:
                for old in await memory_repository.get_active_by_normalized_key(candidate.user_id, conflict_key):
                    await memory_repository.update_event(str(old.id), status="conflicted")
                    await semantic_memory_store.delete_memory(str(old.id))

            event = await memory_repository.create_event(
                user_id=candidate.user_id,
                memory_type=candidate.memory_type,
                content=candidate.content,
                normalized_key=candidate.normalized_key,
                value_json=candidate.value_json,
                evidence=candidate.evidence,
                source=candidate.source,
                confidence=candidate.confidence,
                importance=candidate.importance,
                status="active",
                valid_from=candidate.valid_from or datetime.utcnow(),
                expires_at=candidate.expires_at,
            )
            await memory_repository.create_audit(
                user_id=candidate.user_id,
                source_type=source_type,
                source_id=source_id,
                candidate_text=candidate.content,
                filter_stage="system",
                decision="write",
                memory_type=candidate.memory_type,
                reason="new memory event",
                created_memory_id=event.id,
            )
            if self._should_vectorize(event.memory_type, event.content):
                await semantic_memory_store.upsert_memory(
                    memory_id=str(event.id),
                    user_id=event.user_id,
                    memory_event_id=str(event.id),
                    memory_type=event.memory_type,
                    content=event.content,
                    importance=event.importance,
                    confidence=event.confidence,
                    status=event.status,
                    created_at=event.created_at,
                    expires_at=event.expires_at,
                    metadata={"normalized_key": event.normalized_key},
                )
            return {"decision": "write", "memory_id": str(event.id)}
        finally:
            await diet_memory_cache.release_lock(lock_key)

    async def process_conversation_message(
        self, user_id: str, message: str, conversation_id: Optional[str] = None
    ) -> list[dict]:
        candidates = self.extract_memory_candidates(
            user_id=user_id,
            message=message,
            conversation_id=conversation_id,
        )
        results = []
        for candidate in candidates:
            results.append(
                await self.write_memory_from_candidate(
                    candidate=candidate,
                    source_type="conversation",
                    source_id=conversation_id,
                )
            )
        return results

    async def rebuild_daily_summary(self, user_id: str, target_date: date) -> dict:
        items = await diet_repository.get_log_items_by_date(user_id, target_date)
        meals: dict[str, list[str]] = defaultdict(list)
        total_calories = total_protein = total_fat = total_carbs = 0.0
        food_counter = Counter()
        for item in items:
            meals[item.meal_type].append(item.food_name)
            total_calories += item.calories or 0
            total_protein += item.protein or 0
            total_fat += item.fat or 0
            total_carbs += item.carbs or 0
            food_counter[item.food_name] += 1

        missing_meals = sorted({"breakfast", "lunch", "dinner"} - set(meals))
        risk_flags = []
        if total_protein and total_protein < 60:
            risk_flags.append("protein_low")
        if "breakfast" in missing_meals:
            risk_flags.append("breakfast_missing")
        top_foods = [{"food": food, "count": count} for food, count in food_counter.most_common(5)]
        summary_text = (
            f"用户今日已摄入 {round(total_calories, 1)} kcal，蛋白质 {round(total_protein, 1)}g。"
        )
        if missing_meals:
            summary_text += f" 当前缺失餐次: {', '.join(missing_meals)}。"

        record = await diet_repository.upsert_daily_summary(
            user_id=user_id,
            summary_date=target_date,
            total_calories=round(total_calories, 2),
            total_protein=round(total_protein, 2),
            total_fat=round(total_fat, 2),
            total_carbs=round(total_carbs, 2),
            meal_count=len(meals),
            missing_meals=missing_meals,
            top_foods=top_foods,
            risk_flags=risk_flags,
            summary_text=summary_text,
        )
        await diet_memory_cache.set_json(
            diet_memory_cache.today_context_key(user_id, target_date),
            {
                "total_calories": record.total_calories,
                "total_protein": record.total_protein,
                "total_fat": record.total_fat,
                "total_carbs": record.total_carbs,
                "meals": meals,
                "summary_text": record.summary_text,
            },
            ttl_seconds=diet_memory_cache.seconds_until_day_end(),
        )
        return record.to_dict()

    async def infer_patterns_from_logs(self, user_id: str, target_date: date) -> list[dict]:
        start_date = target_date - timedelta(days=6)
        items = await diet_repository.get_log_items_by_date_range(user_id, start_date, target_date)
        daily_meals = defaultdict(set)
        for item in items:
            daily_meals[item.log_date].add(item.meal_type)

        skipped_breakfast_days = sum(1 for current in (start_date + timedelta(days=i) for i in range(7)) if "breakfast" not in daily_meals.get(current, set()))
        results = []
        if skipped_breakfast_days >= 5:
            candidate = self.build_system_candidate(
                user_id=user_id,
                memory_type="diet_pattern",
                content="用户最近一周经常不吃早餐。",
                normalized_key="pattern:skip_breakfast",
                source="system_analysis",
                confidence=0.8,
                importance=7,
                value_json={"days": 7, "skipped_breakfast_days": skipped_breakfast_days},
            )
            results.append(
                await self.write_memory_from_candidate(
                    candidate=candidate,
                    source_type="diet_log",
                    source_id=target_date.isoformat(),
                )
            )
        return results

    async def handle_diet_log_changed(
        self, user_id: str, target_date: date, source_id: Optional[str] = None
    ) -> dict:
        await diet_memory_cache.invalidate_today_context(user_id, target_date)
        summary = await self.rebuild_daily_summary(user_id, target_date)
        patterns = await self.infer_patterns_from_logs(user_id, target_date)
        await diet_repository.create_memory_audit(
            user_id=user_id,
            source_type="diet_log",
            source_id=source_id,
            candidate_text=f"daily_summary:{target_date.isoformat()}",
            filter_stage="system",
            decision="update",
            memory_type="system_summary",
            reason="diet log changed and daily summary rebuilt",
            created_memory_id=None,
        )
        return {"summary": summary, "patterns": patterns}

    async def handle_plan_changed(self, user_id: str, plan_date: date, source_id: Optional[str] = None) -> None:
        await diet_repository.create_memory_audit(
            user_id=user_id,
            source_type="diet_plan",
            source_id=source_id,
            candidate_text=f"plan_changed:{plan_date.isoformat()}",
            filter_stage="system",
            decision="update",
            memory_type="system_summary",
            reason="diet plan changed",
            created_memory_id=None,
        )

    @staticmethod
    def _should_vectorize(memory_type: str, content: str) -> bool:
        if memory_type in {"restriction", "health_goal", "diet_pattern", "nutrition_issue", "explicit_preference", "system_summary"}:
            return True
        return len(content) >= 8


memory_writer = MemoryWriter()
