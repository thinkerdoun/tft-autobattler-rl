import pytest

from tftrl.units import UNITS, Role, star_of, unit_base_power


def test_thirty_units_six_per_cost():
    assert len(UNITS) == 30 and all(sum(u.cost == c for u in UNITS) == 6 for c in range(1, 6))


def test_unit_ids_and_names():
    assert [u.id for u in UNITS] == list(range(30))
    assert all(u.id == (u.cost - 1) * 6 + list(Role).index(u.role) for u in UNITS)
    assert UNITS[0].name == "1코 AD 딜러"


def test_star_of():
    assert [star_of(n, 2) for n in (0, 1, 3, 8, 9)] == [0, 1, 2, 2, 3]
    assert star_of(9, 4) == 2


def test_unit_power_scaling():
    u2 = next(u for u in UNITS if u.cost == 2)
    assert unit_base_power(u2, 3) == pytest.approx(1.35 * 2.7 * 2.1)  # Task 6: REROLL_3STAR_BONUS 1.3 → 2.1
    u4 = next(u for u in UNITS if u.cost == 4)
    assert unit_base_power(u4, 2) == pytest.approx(4.2 * 1.64)  # Task 6: COST_POWER[4] 2.5 → 2.1, Task 11c(v3): → 4.2
