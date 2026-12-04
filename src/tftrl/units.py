"""가상 기물 30개 (코스트 1–5 × 역할 6). 실제 TFT 챔피언 이름은 쓰지 않는다."""
from dataclasses import dataclass
from enum import Enum

from tftrl import config


class Role(Enum):
    AD_CARRY = 0
    AP_CARRY = 1
    AD_BRUISER = 2
    AP_BRUISER = 3
    PURE_TANK = 4
    CC_TANK = 5

    @property
    def index(self) -> int:
        return self.value


ROLE_NAMES = {
    Role.AD_CARRY: "AD 딜러",
    Role.AP_CARRY: "AP 딜러",
    Role.AD_BRUISER: "AD 브루저",
    Role.AP_BRUISER: "AP 브루저",
    Role.PURE_TANK: "순수 탱커",
    Role.CC_TANK: "CC 탱커",
}
CARRY_ROLES = frozenset({Role.AD_CARRY, Role.AP_CARRY})


@dataclass(frozen=True)
class Unit:
    id: int
    cost: int
    role: Role
    name: str


UNITS: list[Unit] = [
    Unit(id=(cost - 1) * 6 + role.index, cost=cost, role=role, name=f"{cost}코 {ROLE_NAMES[role]}")
    for cost in range(1, 6)
    for role in Role
]


def unit_id(cost: int, role: Role) -> int:
    return (cost - 1) * 6 + role.index


def star_of(copies: int, cost: int) -> int:
    """보유 사본 수 → 별 (3사본 2성, 9사본 3성; 4·5코는 최대 2성)."""
    if copies <= 0:
        return 0
    star = 3 if copies >= 9 else 2 if copies >= 3 else 1
    return min(star, config.MAX_STAR_BY_COST[cost])


def unit_base_power(unit: Unit, star: int) -> float:
    if star <= 0:
        return 0.0
    power = config.COST_POWER[unit.cost] * config.STAR_MULT[star]
    if unit.cost <= 3 and star == 3:
        power *= config.REROLL_3STAR_BONUS
    return power
