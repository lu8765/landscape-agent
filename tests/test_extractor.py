"""extract_slots 城市抽取回归测试。

守住一条底线：抽不到真实地名就返回 None，绝不臆造（如"居住区市"）。
"""
import pytest

from core.router import extract_slots
from modules.agent.schema import catalog_for

CATALOG = catalog_for("landscape")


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

@pytest.mark.parametrize("text,key,expect", [
    ("那绿地面积改成 2200㎡ 呢", "green_area", "2200"),
    ("绿地面积改为1900平方米", "green_area", "1900"),
    ("用地面积调整为 6500㎡", "total_area", "6500"),
    ("总用地面积调到 7000 ㎡", "total_area", "7000"),
])
def test_edit_followup_slot_update(text, key, expect):
    """追问修改动词（改成/改为/调整为/调到）必须能更新对应面积槽位。"""
    slots = extract_slots(text)
    assert slots.get(key) == expect, slots


def test_config_sanity():
    from common.config import get_settings
    geo = get_settings().geo
    assert "上海" in geo.city_set
    assert geo.city_set.isdisjoint(geo.stopword_set)  # 两表不许有交集


# ---------------------------------------------------------------- 话题识别黄金集
def test_topic_recognition_golden():
    for query, topic in [
        ("乔灌木种植面积占比", "种植结构"),
        ("乡土植物占比与入侵物种", "植物选择"),
        ("下凹绿地蓄水深度与溢流", "海绵设施"),
        ("绿地排水坡度与雨水口", "绿地排水"),
        ("公园内树木与管线最小水平距离", "树木与管线"),
        ("竣工验收苗木成活率", "养护"),
        ("综合公园绿化用地占比", "公园绿化占比"),
    ]:
        assert CATALOG.topic_of(query) == topic, query
