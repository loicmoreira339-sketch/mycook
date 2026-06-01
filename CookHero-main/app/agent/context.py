"""Context building and compression for Agent conversations."""

from __future__ import annotations

import json
import logging
from typing import Optional

from app.agent.database.models import AgentSessionModel
from app.agent.database.repository import AgentRepository
from app.agent.prompts import (
    COMPRESS_SYSTEM_PROMPT,
    COMPRESS_USER_PROMPT_TEMPLATE,
    USER_ID_PROMPT_TEMPLATE,
)
from app.agent.registry import AgentHub
from app.agent.skills import skill_selector
from app.agent.types import AgentConfig, AgentContext
from app.diet.memory.diet_context_builder import diet_memory_context_builder
from app.services.user_service import user_service

logger = logging.getLogger(__name__)

STATIC_MEMORY_RULES = """## Diet Assistant Rules
- 主 Agent 负责对话、意图判断、写状态和最终答复。
- 主 Agent 是唯一可以写长期记忆、遗忘记忆、保存饮食记录、保存饮食计划的角色。
- Skills 负责规则、模板、流程说明和安全检查，不执行任务。
- Subagents 只能做只读长任务。
- 长期记忆只有一套，属于用户，不属于某个 Agent。
- 简单任务直接调用普通工具，不调用 Subagent。
- 只有当任务需要长上下文、周期分析、大范围搜索、只读研究时才调用 Subagent。
- Subagent 返回的是草案、分析、memory_candidates，不代表已经保存。
- 如果 Subagent 返回 memory_candidates，主 Agent 必须根据 memory_write_policy 判断是否写入或询问用户。
- 用户明确要求保存计划时，主 Agent 必须在用户确认后调用 diet_plan，而不是让 Subagent 保存。
- 用户明确要求记录饮食时，主 Agent 直接调用 diet_log。
- 用户明确要求记住或忘记时，主 Agent 直接调用 memory_write 或 memory_forget。
- “我今天吃了两个鸡蛋” -> 直接调用 diet_log，不调用 Subagent。
- “以后记住我不吃香菜” -> 直接调用 memory_write，不调用 Subagent。
- “忘记我不吃牛肉” -> 直接调用 memory_forget，不调用 Subagent。
- “帮我制定一周减脂餐” -> 调用 meal_plan_researcher 生成草案。
- “帮我看看最近 30 天饮食有什么问题” -> 调用 diet_history_auditor。
- “100g 鸡胸肉多少蛋白质” -> 直接回答或普通工具，不调用 Subagent。
- “把明天晚餐换成鱼” -> 主 Agent 调 diet_plan，不调用 Subagent。
- 涉及“我今天吃了什么 / 最近 / 这周 / 适合我”的问题时，优先参考 Diet Memory Context。
- 如果上下文没有足够事实，不要假设用户吃过什么；应调用合适的饮食工具补全。
- 涉及忌口、过敏、长期目标时，优先参考长期记忆和饮食画像。
- 不要暴露隐藏推理过程，只输出简洁依据和结论。
"""


class AgentContextBuilder:
    def __init__(
        self,
        repository: Optional[AgentRepository] = None,
        recent_messages_limit: int = 20,
    ):
        from app.agent.database.repository import agent_repository

        self.repository = repository or agent_repository
        self.recent_messages_limit = recent_messages_limit

    async def build(
        self,
        session: AgentSessionModel,
        current_message: str,
        user_id: str,
        agent_name: str = "default",
        selected_tools: Optional[list[str]] = None,
        images: Optional[list[dict]] = None,
    ) -> AgentContext:
        session_id = str(session.id)

        try:
            config = AgentHub.get_agent_config(agent_name)
        except KeyError:
            logger.warning("Agent %s not found, using fallback config", agent_name)
            config = AgentConfig(
                name=agent_name,
                description="Default agent",
                system_prompt="You are a helpful assistant.",
            )

        compressed_summary, compressed_count = await self.repository.get_compressed_summary(
            session_id
        )
        recent_messages = await self.repository.get_recent_messages(
            session_id,
            skip=compressed_count,
            limit=self.recent_messages_limit,
        )

        tools_to_use = selected_tools
        if user_id:
            from app.services.subagent_service import subagent_service

            await subagent_service.sync_user_subagents(user_id)
        available_tools = AgentHub.get_tool_schemas(tools_to_use, user_id=user_id)

        user_profile = None
        user_instruction = None
        if user_id:
            user_data = await user_service.get_user_by_id(user_id)
            if user_data:
                user_profile = user_data.profile
                user_instruction = user_data.user_instruction

        processed_images = await self._process_images(images) if images else None

        diet_memory_context = await diet_memory_context_builder.build(
            user_id=user_id,
            current_message=current_message,
            session_id=session_id,
            recent_messages=recent_messages,
            actor="main_agent",
            context_profile="main_agent_context",
        )
        active_skills = skill_selector.select(
            current_message=current_message,
            intent=diet_memory_context.intent,
            tool_names=self._extract_tool_names(available_tools),
        )
        active_skill_text = self._render_active_skill_text(active_skills)

        static_prefix = self._build_static_prefix(config.system_prompt, user_id)

        return AgentContext(
            system_prompt=config.system_prompt,
            user_id=session.user_id,
            session_id=session_id,
            user_profile=user_profile,
            user_instruction=user_instruction,
            history_summary=compressed_summary,
            recent_messages=recent_messages,
            available_tools=available_tools,
            current_message=current_message,
            images=processed_images,
            diet_context=diet_memory_context.model_dump(),
            diet_context_text=diet_memory_context.diet_context_text,
            memory_events=diet_memory_context.memory_events,
            semantic_memories=diet_memory_context.semantic_memories,
            context_sources=diet_memory_context.context_sources,
            active_skills=[self._skill_to_dict(skill) for skill in active_skills],
            active_skill_text=active_skill_text,
            prompt_cache_static_prefix=static_prefix,
            dynamic_context_text=diet_memory_context.diet_context_text,
            truncated_sections=diet_memory_context.truncated_sections,
            token_estimate=diet_memory_context.token_estimate,
        )

    async def _process_images(self, images: list[dict]) -> list[dict]:
        from app.utils.image_storage import upload_to_imgbb

        processed = []
        for img in images:
            result = {"data": img["data"], "mime_type": img["mime_type"], "url": None}
            try:
                upload_result = await upload_to_imgbb(img["data"], img["mime_type"])
                if upload_result:
                    result["url"] = upload_result.get("url")
                    result["display_url"] = upload_result.get("display_url")
                    result["thumb_url"] = upload_result.get("thumb_url")
            except Exception as exc:
                logger.warning("Failed to upload image to imgbb: %s", exc)
            processed.append(result)
        return processed

    def _build_static_prefix(self, system_prompt: str, user_id: str | None) -> str:
        prefix = system_prompt.strip() + "\n\n" + STATIC_MEMORY_RULES.strip()
        if user_id:
            prefix += USER_ID_PROMPT_TEMPLATE.format(user_id=user_id)
        return prefix

    @staticmethod
    def _extract_tool_names(tool_schemas: list[dict]) -> list[str]:
        names: list[str] = []
        for schema in tool_schemas or []:
            function_schema = schema.get("function") or {}
            name = function_schema.get("name")
            if name:
                names.append(str(name))
        return names

    @staticmethod
    def _skill_to_dict(skill) -> dict:
        return {
            "name": skill.name,
            "description": skill.description,
            "trigger_intents": list(skill.trigger_intents),
            "trigger_keywords": list(skill.trigger_keywords),
            "content": skill.content,
            "priority": skill.priority,
            "enabled": skill.enabled,
        }

    @staticmethod
    def _render_active_skill_text(skills: list) -> str | None:
        if not skills:
            return None

        parts = []
        for skill in skills:
            body = (skill.content or "").strip()
            if not body:
                continue
            parts.append(f"### {skill.name}\n{body}")
        return "\n\n".join(parts) if parts else None

    def build_messages(self, context: AgentContext) -> list[dict]:
        messages: list[dict] = []
        static_prefix = context.prompt_cache_static_prefix or self._build_static_prefix(
            context.system_prompt, context.user_id
        )
        messages.append({"role": "system", "content": static_prefix})

        if context.active_skill_text:
            messages.append(
                {
                    "role": "system",
                    "content": "## Active Skills\n" + context.active_skill_text,
                }
            )

        semi_static_parts = []
        if context.user_profile:
            semi_static_parts.append(f"## User Profile\n{context.user_profile}")
        if context.user_instruction:
            semi_static_parts.append(f"## User Instruction\n{context.user_instruction}")
        if context.diet_context and context.diet_context.get("profile_summary"):
            semi_static_parts.append(
                "## Diet Profile Summary\n" + str(context.diet_context["profile_summary"])
            )
        if context.memory_events:
            important = [
                item for item in context.memory_events if (item.get("importance") or 0) >= 7
            ][:6]
            if important:
                semi_static_parts.append(
                    "## Important Long-Term Preferences\n"
                    + "\n".join(f"- {item.get('content')}" for item in important)
                )
        if semi_static_parts:
            messages.append({"role": "system", "content": "\n\n".join(semi_static_parts)})

        if context.dynamic_context_text:
            messages.append(
                {
                    "role": "system",
                    "content": "## Dynamic Diet Context\n" + context.dynamic_context_text,
                }
            )

        if context.context_sources:
            messages.append(
                {
                    "role": "system",
                    "content": "## Context Sources\n"
                    + "\n".join(f"- {source}" for source in context.context_sources),
                }
            )

        if context.history_summary:
            messages.append(
                {
                    "role": "system",
                    "content": f"## Conversation Summary\n{context.history_summary}",
                }
            )

        messages.extend(context.recent_messages)

        if context.images:
            content_parts = [{"type": "text", "text": context.current_message}]
            for img in context.images:
                if img.get("url"):
                    content_parts.append(
                        {"type": "image_url", "image_url": {"url": img["url"]}}
                    )
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": "user", "content": context.current_message})

        if context.vision_analysis and context.vision_tool_call_id:
            tool_call = {
                "id": context.vision_tool_call_id,
                "type": "function",
                "function": {
                    "name": "vision_analysis",
                    "arguments": json.dumps(
                        {"image_count": len(context.images or [])}, ensure_ascii=False
                    ),
                },
            }
            messages.append(
                {"role": "assistant", "content": None, "tool_calls": [tool_call]}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": context.vision_tool_call_id,
                    "name": "vision_analysis",
                    "content": json.dumps(
                        context.vision_analysis,
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            )

        return messages


class AgentContextCompressor:
    def __init__(self, compression_threshold: int = 10, recent_messages_limit: int = 20):
        self.compression_threshold = compression_threshold
        self.recent_messages_limit = recent_messages_limit

    async def maybe_compress(
        self,
        session_id: str,
        repository: AgentRepository,
        user_id: Optional[str] = None,
    ) -> bool:
        from app.config import settings
        from app.llm.context import llm_context
        from app.llm.provider import LLMProvider

        provider = LLMProvider(settings.llm)
        total_count = await repository.get_message_count(session_id)
        compressed_summary, compressed_count = await repository.get_compressed_summary(
            session_id
        )
        uncompressed_count = total_count - compressed_count
        if uncompressed_count < self.compression_threshold + self.recent_messages_limit:
            return False

        messages_to_compress = await repository.get_recent_messages(
            session_id,
            skip=compressed_count,
            limit=self.compression_threshold,
        )
        if not messages_to_compress:
            return False

        messages_text = "\n".join(
            [f"{msg['role']}: {msg['content']}" for msg in messages_to_compress]
        )
        previous_summary = (
            f"Previous summary: {compressed_summary}" if compressed_summary else ""
        )
        prompt = COMPRESS_USER_PROMPT_TEMPLATE.format(
            messages_text=messages_text,
            previous_summary=previous_summary,
        )

        try:
            invoker = provider.create_invoker(llm_type="fast")
            with llm_context("agent:compressor", user_id, session_id):
                response = await invoker.ainvoke(
                    [
                        {"role": "system", "content": COMPRESS_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ]
                )

            new_summary = response.content
            new_count = compressed_count + len(messages_to_compress)
            await repository.update_compressed_summary(session_id, new_summary, new_count)
            logger.info(
                "Compressed %d messages for agent session %s",
                len(messages_to_compress),
                session_id,
            )
            return True
        except Exception as exc:
            logger.error("Failed to compress context: %s", exc)
            return False


agent_context_builder = AgentContextBuilder()
agent_context_compressor = AgentContextCompressor()
