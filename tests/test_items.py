from tftrl.items import RECIPE, Component, Item, craft, fit
from tftrl.units import Role


def test_craft_table():
    assert craft(Component.AD, Component.DEF) == craft(Component.DEF, Component.AD) == Item.AD_BRUISER_ITEM
    assert craft(Component.AD, Component.AP) == Item.HYBRID_ITEM
    assert craft(Component.DEF, Component.DEF) == Item.TANK_ITEM


def test_recipe_matches_craft():
    assert len(RECIPE) == 6
    assert all(craft(*RECIPE[item]) == item for item in Item)


def test_fit():
    assert fit(Item.AP_CARRY_ITEM, Role.AP_CARRY) == "fit"
    assert fit(Item.AP_CARRY_ITEM, Role.CC_TANK) == "partial"
    assert fit(Item.HYBRID_ITEM, Role.AD_CARRY) == "partial"
    assert fit(Item.TANK_ITEM, Role.CC_TANK) == "fit"
    assert fit(Item.AD_CARRY_ITEM, Role.PURE_TANK) == "none"
