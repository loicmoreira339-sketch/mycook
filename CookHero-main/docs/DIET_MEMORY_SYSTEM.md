# Diet Memory System

## Overview

CookHero Diet Memory System extends the existing `diet`, `agent`, `rag`, `Redis`, and `Milvus` modules instead of introducing a parallel framework. It gives the agent stable access to:

- Conversation STM
- Real-time diet runtime context
- Structured long-term diet profile
- Event-based long-term memories
- Semantic long-term memory in Milvus
- Background working memory for profile/report/trend jobs

## Storage Responsibilities

- PostgreSQL
  - `user_food_preferences`
  - `user_diet_memory_events`
  - `user_diet_profile_snapshots`
  - `user_diet_daily_summaries`
  - `memory_write_audits`
  - `weekly_diet_reports`
  - `user_nutrition_trends`
- Redis
  - STM summary cache
  - today diet context cache
  - profile cache
  - working-memory task status
  - distributed locks
- Milvus
  - `cook_hero_user_memory`
  - only stores semantic long-term memory, not every diet log item
- Celery + Redis broker/backend
  - daily profile rebuild
  - weekly reports
  - nutrition trends
  - memory expiry / cleanup
  - semantic vector sync

## PostgreSQL Tables

### `user_food_preferences`

Existing profile table enhanced with:

- `profile_summary`
- `profile_version`
- `last_profiled_at`
- `confidence`
- plus compatibility fields already used by the project:
  - `dietary_restrictions`
  - `allergies`
  - `favorite_cuisines`
  - `preferred_foods`
  - `calorie_goal`
  - `protein_goal`
  - `fat_goal`
  - `carbs_goal`

### `user_diet_memory_events`

Stores event memories such as:

- explicit preference
- restriction / allergy / intolerance
- health goal
- diet pattern
- nutrition issue
- temporary state
- system summary

Important fields:

- `normalized_key` for dedup/conflict handling
- `status` for active / archived / deleted / conflicted / expired
- `confidence`
- `importance`
- `evidence`
- `use_count`
- `last_used_at`

### `user_diet_profile_snapshots`

Daily or rolling-window snapshots for audit and trend review.

### `user_diet_daily_summaries`

Per-day summary cache persisted in PostgreSQL for fast retrieval.

### `memory_write_audits`

Audits all automatic or user-driven write/update/delete/expire decisions.

### `weekly_diet_reports`

Weekly summary, problems, adherence, and suggestions for UI and agent recall.

### `user_nutrition_trends`

Rolling 7d / 30d / 90d trend summaries.

## Redis Keys

- `agent:stm:{session_id}`
- `diet:context:today:{user_id}:{date}`
- `diet:profile:{user_id}:{profile_version}`
- `wm:diet_profile_update:{user_id}:{date}`
- `wm:weekly_report:{user_id}:{week_start}`
- `lock:diet_profile_update:{user_id}:{date}`
- `lock:memory_write:{user_id}:{normalized_key}`

## Milvus Collection

Collection: `cook_hero_user_memory`

Fields:

- `id`
- `user_id`
- `memory_event_id`
- `memory_type`
- `content`
- `embedding`
- `importance`
- `confidence`
- `status`
- `created_at`
- `expires_at`
- `metadata`

Rules:

- PostgreSQL remains the source of truth
- Milvus is only the semantic retrieval acceleration layer
- deleted / archived / expired memories must not be recalled
- retrieval always filters by `user_id`

## Write Flow

### Diet log changes

Triggered from `app/diet/service.py`:

1. update diet log rows
2. invalidate Redis today context
3. rebuild `user_diet_daily_summaries`
4. infer pattern memories such as skipped breakfast
5. write `memory_write_audits`

### Conversation memory extraction

Implemented in `MemoryWriter`:

1. rule filter with explicit keywords
2. structured extraction into `MemoryCandidate`
3. dedup/conflict resolution by `normalized_key`
4. optional Milvus sync

### Profile rebuild

Implemented in `DietProfileService.update_user_profile`:

1. aggregate last 30 days of logs and plans
2. compute common foods, averages, diet tags, deviation patterns
3. update `user_food_preferences`
4. increment `profile_version`
5. write snapshot
6. refresh Redis profile cache
7. sync profile summary to Milvus
8. write audit

### Weekly report

Implemented in `WeeklyDietReportService`:

1. aggregate weekly logs and plans
2. compute totals, daily averages, adherence
3. generate `problems` and `suggestions`
4. persist `weekly_diet_reports`
5. write temporary `nutrition_issue` memories

## Retrieval Flow

Implemented by:

- `DietMemoryIntentClassifier`
- `MemoryRetriever`
- `DietMemoryContextBuilder`
- `ContextFormatter`
- `ContextPacker`

Intent routing:

- `today_log_query`
- `meal_recommendation`
- `weekly_analysis`
- `plan_query`
- `preference_query`
- `recipe_query`
- `memory_management`
- `general_chat`

Retrieval scoring:

`relevance * 0.45 + importance * 0.25 + recency * 0.15 + confidence * 0.10 + usage * 0.05`

Filtering:

- only `active`
- ignore expired memories
- ignore low-confidence noise
- apply intent-based narrowing

After injection:

- `use_count + 1`
- `last_used_at = now`

## Context Management

`app/agent/context.py` now builds prompt-cache-friendly messages in this order:

1. static system prefix
2. semi-static user profile and long-term profile summary
3. dynamic diet context
4. compressed conversation summary
5. recent messages
6. current user input and images

New `AgentContext` fields:

- `diet_context`
- `diet_context_text`
- `memory_events`
- `semantic_memories`
- `context_sources`
- `prompt_cache_static_prefix`
- `dynamic_context_text`
- `truncated_sections`
- `token_estimate`

## ContextPacker Budget

Suggested priorities already encoded in the section ordering:

- system prompt
- profile / instruction
- today summary and logs
- plan and trends
- memory events
- semantic memories
- conversation history

For `recipe_query`, the builder intentionally avoids stuffing large same-day diet logs.

## APIs

New endpoints in `app/api/v1/endpoints/memory.py`:

- `GET /memory/events`
- `POST /memory/events`
- `PATCH /memory/events/{memory_id}`
- `DELETE /memory/events/{memory_id}`
- `POST /memory/forget`
- `GET /memory/profile`
- `POST /memory/profile/rebuild`
- `GET /memory/context-preview`

All endpoints use the authenticated `user_id` from request state.

## Agent Integration

Added tools:

- `memory_search`
- `memory_write`
- `memory_forget`
- `diet_context_search`

Added agent:

- `diet_assistant`

Rules enforced in prompt/config:

- use Diet Memory Context first for user-specific diet questions
- do not assume what the user ate
- use memory tools for explicit remember/forget requests
- do not expose hidden chain-of-thought

## Background Tasks

Celery files:

- `app/celery_app.py`
- `app/tasks/diet_memory_tasks.py`
- `app/tasks/memory_cleanup_tasks.py`
- `app/tasks/weekly_report_tasks.py`
- `app/tasks/nutrition_trend_tasks.py`
- `app/tasks/rag_memory_tasks.py`

`deployments/docker-compose.yml` adds:

- `celery-worker-memory`
- `celery-worker-report`
- `celery-beat`

## Running

API / agent runtime remains:

```bash
uvicorn app.main:app --reload
```

Background workers:

```bash
celery -A app.celery_app.celery_app worker -Q memory_queue --loglevel=INFO
celery -A app.celery_app.celery_app worker -Q report_queue,trend_queue,rag_queue --loglevel=INFO
celery -A app.celery_app.celery_app beat --loglevel=INFO
```

Or via:

```bash
cd deployments
docker-compose up -d
```

## Testing

Current memory-focused tests live in:

- `tests/test_diet_memory_system.py`

They cover:

- explicit restriction write and dedup
- natural-language forget
- today-log context recall
- meal recommendation context recall
- recipe query context narrowing
- expired semantic memory filtering
- user isolation for deletion
- context packer truncation
- profile rebuild version increment

Run:

```bash
pytest tests/test_diet_memory_system.py
```

## Integration Points

- `app/diet/service.py`
  - log / plan mutations now trigger summary + memory refresh hooks
- `app/agent/context.py`
  - agent message assembly now includes dynamic diet memory context
- `app/agent/service.py`
  - explicit remember/forget messages are synchronized before response generation
- `app/diet/tools/`
  - memory tools registered into existing AgentHub
- `app/main.py`
  - memory router registered without removing existing APIs
