"""extract_slots 城市抽取回归测试。

守住一条底线：抽不到真实地名就返回 None，绝不臆造（如"居住区市"）。
"""
import pytest

from core.router import extract_slots


@pytest.mark.parametrize("text,expect_city", [
    # 负例：不许造地名
    ("居住区绿地率不能低于30%", None),
    ("公园绿地率", None),
    ("商业用地容积率", None),
    ("本区绿地率不低于30%", None),
    # 正例：真实地名要抽准
    ("苏州市居住区绿地率", "苏州市"),
    ("上海市绿地率不低于35%", "上海市"),
    ("江苏省容积率规定", "江苏省"),
    ("昆山市绿地率标准", "昆山市"),
])
def test_city_extraction(text, expect_city):
    slots = extract_slots(text)
    if expect_city is None:
        assert "city" not in slots, f"不该抽 city，却得到: {slots.get('city')}"
    else:
        assert slots.get("city") == expect_city


def test_project_type_still_works():
    assert extract_slots("居住区绿地率")["project_type"] == "居住区"

def test_config_sanity():
    from common.config import get_settings
    geo = get_settings().geo
    assert "上海" in geo.city_set
    assert geo.city_set.isdisjoint(geo.stopword_set)  # 两表不许有交集