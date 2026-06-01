from app.rag.pipeline.recipe_chunker import recipe_chunker
from app.rag.recipe_parser import MarkdownRecipeParser


def test_recipe_chunker_emits_recipe_aware_chunks():
    parser = MarkdownRecipeParser()
    recipe = parser.parse(
        markdown_text="""# 煎蛋
## 食材
- 鸡蛋 2个
## 步骤
1. 热锅。
2. 煎蛋。
""",
        source="egg.md",
        source_type="personal",
        source_scope="personal",
        user_id="u1",
        file_name="egg.md",
    )
    chunks = recipe_chunker.chunk_recipe(recipe)
    chunk_types = {chunk.metadata["chunk_type"] for chunk in chunks}
    assert {"summary", "ingredients", "steps"}.issubset(chunk_types)
    for chunk in chunks:
        assert chunk.metadata["doc_id"] == recipe.doc_id
        assert chunk.metadata["parent_id"] == recipe.doc_id
        assert chunk.metadata["dish_name"] == "煎蛋"
        assert chunk.metadata["source_scope"] == "personal"
        assert chunk.metadata["user_id"] == "u1"
