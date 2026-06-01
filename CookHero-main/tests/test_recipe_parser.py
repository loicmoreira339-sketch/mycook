from app.rag.recipe_parser import MarkdownRecipeParser


def test_recipe_parser_extracts_basic_fields():
    parser = MarkdownRecipeParser()
    markdown = """# 番茄炒蛋

## 食材
- 番茄 2个
- 鸡蛋 3个
- 盐 2克

## 步骤
1. 番茄切块。
2. 鸡蛋打散后下锅翻炒。
"""
    result = parser.parse(
        markdown_text=markdown,
        source="test.md",
        source_type="personal",
        source_scope="personal",
        user_id="user-1",
        file_name="test.md",
    )
    assert result.dish_name == "番茄炒蛋"
    assert [item.name for item in result.ingredients][:2] == ["番茄", "鸡蛋"]
    assert len(result.steps) == 2
    assert "鸡蛋" in result.allergens


def test_recipe_parser_handles_missing_sections_without_error():
    parser = MarkdownRecipeParser()
    result = parser.parse(
        markdown_text="# 清炒生菜",
        source="lettuce.md",
        source_type="howtocook",
        source_scope="global",
        file_name="lettuce.md",
    )
    assert result.dish_name == "清炒生菜"
    assert result.ingredients == []
    assert result.steps == []
    assert "ingredients_missing" in result.parse_warnings
    assert "steps_missing" in result.parse_warnings


def test_recipe_parser_supports_howtocook_style_sections():
    parser = MarkdownRecipeParser()
    markdown = """# 可乐鸡翅
难度：★★★
准备时间：15 分钟

## 必备原料和工具
- 鸡翅 8个
- 可乐 1罐
- 生抽 2勺

## 操作
1. 鸡翅焯水。
2. 加可乐焖 20 分钟。

## 附加内容
- 出锅前大火收汁。
"""
    result = parser.parse(
        markdown_text=markdown,
        source="cola.md",
        source_type="howtocook",
        source_scope="global",
        file_name="cola.md",
    )
    assert result.difficulty == "medium"
    assert result.prep_time_minutes == 15
    assert result.steps[1].time_minutes == 20
    assert result.tips == ["出锅前大火收汁。"]
