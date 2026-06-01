"""API endpoints for the Diet Memory System."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.diet.memory.diet_context_builder import diet_memory_context_builder
from app.diet.memory.memory_forget_service import memory_forget_service
from app.diet.memory.memory_repository import memory_repository
from app.diet.memory.memory_writer import memory_writer
from app.diet.memory.profile_service import diet_profile_service

router = APIRouter()


def get_user_id(request: Request) -> str:
    user_id = getattr(request.state, "user_id", None)
    if not user_id:
        raise HTTPException(status_code=401, detail="需要登录")
    return str(user_id)


class CreateMemoryRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=1000)
    memory_type: str = Field(..., min_length=1, max_length=64)
    normalized_key: Optional[str] = Field(default=None, max_length=255)
    value_json: Optional[dict[str, Any]] = None
    importance: int = Field(default=7, ge=1, le=10)


class UpdateMemoryRequest(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=1000)
    memory_type: Optional[str] = Field(default=None, min_length=1, max_length=64)
    normalized_key: Optional[str] = Field(default=None, max_length=255)
    value_json: Optional[dict[str, Any]] = None
    importance: Optional[int] = Field(default=None, ge=1, le=10)
    status: Optional[str] = Field(default=None, max_length=32)


class ForgetRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)


class ContextPreviewRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None


@router.get("/memory/events")
async def list_memory_events(
    request: Request,
    memory_type: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    user_id = get_user_id(request)
    events = await memory_repository.list_events(
        user_id=user_id,
        memory_type=memory_type,
        status=status,
        limit=limit,
        offset=offset,
    )
    total = await memory_repository.count_events(user_id=user_id, status=status)
    return {"items": [event.to_dict() for event in events], "total": total, "limit": limit, "offset": offset}


@router.post("/memory/events", status_code=201)
async def create_memory_event(payload: CreateMemoryRequest, request: Request):
    user_id = get_user_id(request)
    candidate = memory_writer.build_system_candidate(
        user_id=user_id,
        memory_type=payload.memory_type,
        content=payload.content,
        normalized_key=payload.normalized_key or f"user_edit:{payload.content[:32]}",
        source="user_edit",
        confidence=1.0,
        importance=payload.importance,
        value_json=payload.value_json,
    )
    result = await memory_writer.write_memory_from_candidate(
        candidate=candidate,
        source_type="user_edit",
        source_id=None,
    )
    return result


@router.patch("/memory/events/{memory_id}")
async def update_memory_event(
    memory_id: str, payload: UpdateMemoryRequest, request: Request
):
    user_id = get_user_id(request)
    event = await memory_repository.get_event(memory_id)
    if not event or event.user_id != user_id:
        raise HTTPException(status_code=404, detail="memory not found")
    updated = await memory_repository.update_event(
        memory_id,
        **payload.model_dump(exclude_unset=True),
    )
    return updated.to_dict() if updated else None


@router.delete("/memory/events/{memory_id}")
async def delete_memory_event(memory_id: str, request: Request):
    user_id = get_user_id(request)
    deleted = await memory_forget_service.delete_memory(user_id=user_id, memory_id=memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="memory not found")
    return {"deleted": True}


@router.post("/memory/forget")
async def forget_memory(payload: ForgetRequest, request: Request):
    user_id = get_user_id(request)
    result = await memory_forget_service.forget_by_query(user_id=user_id, query=payload.query)
    if not result.get("deleted"):
        raise HTTPException(status_code=404, detail=result.get("reason", "memory not found"))
    return result


@router.get("/memory/profile")
async def get_memory_profile(request: Request):
    user_id = get_user_id(request)
    profile = await memory_repository.get_user_profile(user_id)
    return {"profile": profile.to_dict() if profile else None}


@router.post("/memory/profile/rebuild")
async def rebuild_memory_profile(request: Request):
    user_id = get_user_id(request)
    profile = await diet_profile_service.update_user_profile(user_id)
    return {"profile": profile, "mode": "sync"}


@router.get("/memory/context-preview")
async def preview_memory_context(
    request: Request,
    message: str = Query(..., min_length=1, max_length=2000),
    session_id: Optional[str] = Query(default=None),
):
    user_id = get_user_id(request)
    context = await diet_memory_context_builder.build(
        user_id=user_id,
        current_message=message,
        session_id=session_id,
        recent_messages=[],
    )
    return {
        "intent": context.intent,
        "context_sources": context.context_sources,
        "diet_context_text": context.diet_context_text,
        "memory_events": context.memory_events,
        "semantic_memories": context.semantic_memories,
        "truncated_sections": context.truncated_sections,
    }
