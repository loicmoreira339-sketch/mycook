from types import SimpleNamespace

import pytest

from app.rag.ingestion.recipe_ingestion_service import RecipeIngestionService


class FakeRepository:
    def __init__(self):
        self.docs = {}

    async def get_by_source(self, *, source: str, user_id=None):
        return self.docs.get((source, user_id))

    async def create(self, **kwargs):
        doc = SimpleNamespace(id=kwargs["doc_id"], content_hash=kwargs.get("content_hash"), source=kwargs["source"], user_id=kwargs.get("user_id"))
        self.docs[(kwargs["source"], kwargs.get("user_id"))] = doc
        return doc

    async def update(self, doc_id: str, user_id=None, **updates):
        for key, doc in list(self.docs.items()):
            if str(doc.id) == doc_id and doc.user_id == user_id:
                for name, value in updates.items():
                    setattr(doc, name, value)
                return doc
        return None

    async def delete(self, doc_id: str, user_id=None):
        for key, doc in list(self.docs.items()):
            if str(doc.id) == doc_id and doc.user_id == user_id:
                del self.docs[key]
                return True
        return False


class FakeRAGService:
    def __init__(self):
        self.index_calls = []
        self.delete_calls = []

    async def index_recipe_document(self, recipe):
        self.index_calls.append(recipe)
        return [1, 2, 3]

    async def delete_document_chunks(self, *, source_name: str, document_id: str, user_id=None):
        self.delete_calls.append((source_name, document_id, user_id))


class FakeJobRepo:
    async def create(self, **kwargs):
        return SimpleNamespace(id="job-1")

    async def update(self, *args, **kwargs):
        return None


@pytest.mark.asyncio
async def test_ingestion_skips_unchanged_content():
    repo = FakeRepository()
    rag = FakeRAGService()
    service = RecipeIngestionService(repository=repo, rag_service=rag, job_repository=FakeJobRepo())
    markdown = "# 番茄炒蛋\n## 食材\n- 番茄 2个\n## 步骤\n1. 炒。\n"

    first = await service.ingest_markdown_document(
        markdown_text=markdown,
        source="a.md",
        source_type="personal",
        source_scope="personal",
        user_id="u1",
        file_name="a.md",
    )
    second = await service.ingest_markdown_document(
        markdown_text=markdown,
        source="a.md",
        source_type="personal",
        source_scope="personal",
        user_id="u1",
        file_name="a.md",
    )
    assert first.document_count == 1
    assert second.skipped_count == 1
    assert len(rag.index_calls) == 1


@pytest.mark.asyncio
async def test_ingestion_reindexes_when_content_changes_and_delete_personal_doc():
    repo = FakeRepository()
    rag = FakeRAGService()
    service = RecipeIngestionService(repository=repo, rag_service=rag, job_repository=FakeJobRepo())
    await service.ingest_markdown_document(
        markdown_text="# 面条\n## 步骤\n1. 煮。\n",
        source="b.md",
        source_type="personal",
        source_scope="personal",
        user_id="u1",
        file_name="b.md",
    )
    await service.ingest_markdown_document(
        markdown_text="# 面条\n## 步骤\n1. 煮。\n2. 拌。\n",
        source="b.md",
        source_type="personal",
        source_scope="personal",
        user_id="u1",
        file_name="b.md",
    )
    existing_doc = repo.docs[("b.md", "u1")]
    deleted = await service.delete_personal_document(user_id="u1", document_id=str(existing_doc.id))
    assert rag.delete_calls[0][0] == "personal"
    assert deleted is True


@pytest.mark.asyncio
async def test_personal_ingestion_keeps_user_scope():
    repo = FakeRepository()
    rag = FakeRAGService()
    service = RecipeIngestionService(repository=repo, rag_service=rag, job_repository=FakeJobRepo())
    result = await service.ingest_markdown_document(
        markdown_text="# 鸡胸肉\n## 步骤\n1. 煎。\n",
        source="c.md",
        source_type="personal",
        source_scope="personal",
        user_id="u1",
        file_name="c.md",
    )
    recipe = result.recipe
    assert recipe.user_id == "u1"
    assert recipe.source_scope == "personal"
