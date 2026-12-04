"""재료 3종, 완성템 6종, 기물 역할과의 궁합표 (spec §5.7)."""
from enum import Enum

from tftrl.units import Role


class Component(Enum):
    AD = 0
    AP = 1
    DEF = 2


class Item(Enum):
    AD_CARRY_ITEM = 0
    AP_CARRY_ITEM = 1
    HYBRID_ITEM = 2
    AD_BRUISER_ITEM = 3
    AP_BRUISER_ITEM = 4
    TANK_ITEM = 5


RECIPE: dict[Item, tuple[Component, Component]] = {
    Item.AD_CARRY_ITEM: (Component.AD, Component.AD),
    Item.AP_CARRY_ITEM: (Component.AP, Component.AP),
    Item.HYBRID_ITEM: (Component.AD, Component.AP),
    Item.AD_BRUISER_ITEM: (Component.AD, Component.DEF),
    Item.AP_BRUISER_ITEM: (Component.AP, Component.DEF),
    Item.TANK_ITEM: (Component.DEF, Component.DEF),
}
_CRAFT = {frozenset({a, b}) if a != b else frozenset({a}): item for item, (a, b) in RECIPE.items()}

# item → (궁합 맞음 역할, 부분 궁합 역할)
_FIT_TABLE: dict[Item, tuple[frozenset, frozenset]] = {
    Item.AD_CARRY_ITEM: (frozenset({Role.AD_CARRY}), frozenset({Role.AD_BRUISER})),
    Item.AP_CARRY_ITEM: (frozenset({Role.AP_CARRY}), frozenset({Role.AP_BRUISER, Role.CC_TANK})),
    Item.HYBRID_ITEM: (frozenset(), frozenset({Role.AD_CARRY, Role.AP_CARRY})),
    Item.AD_BRUISER_ITEM: (frozenset({Role.AD_BRUISER}), frozenset({Role.PURE_TANK})),
    Item.AP_BRUISER_ITEM: (frozenset({Role.AP_BRUISER}), frozenset({Role.CC_TANK})),
    Item.TANK_ITEM: (frozenset({Role.PURE_TANK, Role.CC_TANK}), frozenset({Role.AD_BRUISER, Role.AP_BRUISER})),
}


def craft(a: Component, b: Component) -> Item:
    """두 재료로 만든 완성템 (순서 무관)."""
    return _CRAFT[frozenset({a, b}) if a != b else frozenset({a})]


def fit(item: Item, role: Role) -> str:
    good, partial = _FIT_TABLE[item]
    if role in good:
        return "fit"
    if role in partial:
        return "partial"
    return "none"
