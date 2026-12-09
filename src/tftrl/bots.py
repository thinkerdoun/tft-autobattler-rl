"""규칙 기반 상대 봇 (spec §8) — 에이전트와 같은 행동 인터페이스(Policy.act)를 쓴다."""
import numpy as np

from tftrl import config
from tftrl.actions import COMPONENTS, HOLD_ACTION, ITEMS, Phase, RoundAction, encode_round
from tftrl.augments import Augment, combat_score, econ_score
from tftrl.items import Component, Item
from tftrl.player import PlayerState

ROLL_NONE, ROLL_50, ROLL_20, ROLL_0 = 0, 1, 2, 3  # player.ROLL_FLOORS index


def carry_dmg(p: PlayerState) -> int:
    """캐리 피해 유형: 보유 AD/AP(재료 + 딜템, 딜템 1개 = 재료 2개 몫) 중 많은 쪽. 동률이면 현재 라인 유지(처음엔 AD)."""
    ad = p.components.count(Component.AD) + 2 * p.items.count(Item.AD_CARRY_ITEM)
    ap = p.components.count(Component.AP) + 2 * p.items.count(Item.AP_CARRY_ITEM)
    if ad != ap:
        return int(ap > ad)
    return p.line % 2


def in_danger(p: PlayerState, stage: int) -> bool:
    """'질 수 있는 판이 2번 남음': hp ≤ 2 × (다음 스테이지 기본 피해 + 5)."""
    return p.hp <= 2 * (config.STAGE_DAMAGE[min(stage + 1, config.MAX_STAGE)] + 5)


def _target_level(plan: dict[tuple[int, int], int], stage: int, rnd: int) -> int:
    return max((lvl for sr, lvl in plan.items() if sr <= (stage, rnd)), default=0)


class RandomBot:
    def act(self, phase: Phase, p: PlayerState, ctx: dict, mask: np.ndarray, rng: np.random.Generator) -> int:
        return int(rng.choice(np.flatnonzero(mask)))


class _LineBot:
    kind = 0
    line_tag = ""
    prefer_econ = False
    top_augment: str | None = None
    level_plan: dict[tuple[int, int], int] = {}

    def __init__(self, dmg: int | None = None):
        self.fixed_dmg = dmg

    def act(self, phase: Phase, p: PlayerState, ctx: dict, mask: np.ndarray, rng: np.random.Generator) -> int:
        dmg = carry_dmg(p) if self.fixed_dmg is None else self.fixed_dmg
        if phase == Phase.AUGMENT:
            return self._augment(ctx["offers"])
        if phase == Phase.CRAFT:
            return self._craft(dmg, mask)
        if phase == Phase.CAROUSEL:
            return self._carousel(dmg, mask)
        return self._round(p, ctx["stage"], ctx["round"], dmg, mask)

    # 증강: 최우선 증강 > 자기 라인 태그 > 점수(고밸류는 경제, 나머지는 전투)
    def _augment(self, offers: list[Augment]) -> int:
        score = econ_score if self.prefer_econ else combat_score
        return max(range(len(offers)),
                   key=lambda i: (offers[i].name == self.top_augment, self.line_tag in offers[i].tags, score(offers[i])))

    # 조합: 자기 캐리 딜템 > 브루저템(자기 유형 먼저) > 탱템 > 보류
    def _craft(self, dmg: int, mask: np.ndarray) -> int:
        if dmg == 0:
            order = [Item.AD_CARRY_ITEM, Item.AD_BRUISER_ITEM, Item.AP_BRUISER_ITEM, Item.TANK_ITEM]
        else:
            order = [Item.AP_CARRY_ITEM, Item.AP_BRUISER_ITEM, Item.AD_BRUISER_ITEM, Item.TANK_ITEM]
        return next((ITEMS.index(it) for it in order if mask[ITEMS.index(it)]), HOLD_ACTION)

    # 회전초밥: 자기 캐리 유형 재료 > 방어 > 남은 것
    def _carousel(self, dmg: int, mask: np.ndarray) -> int:
        for c in (Component.AP if dmg else Component.AD, Component.DEF):
            if mask[COMPONENTS.index(c)]:
                return COMPONENTS.index(c)
        return int(np.flatnonzero(mask)[0])

    def _base_roll(self, p: PlayerState, stage: int, rnd: int, danger: bool) -> int:
        raise NotImplementedError

    def _target(self, stage: int, rnd: int, danger: bool) -> int:
        return _target_level(self.level_plan, stage, rnd)

    def _round(self, p: PlayerState, stage: int, rnd: int, dmg: int, mask: np.ndarray) -> int:
        danger = in_danger(p, stage)
        level_up = p.level < min(self._target(stage, rnd, danger), config.MAX_LEVEL)
        roll = self._base_roll(p, stage, rnd, danger)
        loss_mode = self.kind == 2 and stage == 2 and config.ENV_VERSION < 2  # v2 F6: 고밸류봇 강제 연패 제거
        if danger:
            loss_mode = False
            if roll != ROLL_0:
                roll = ROLL_20
        return encode_round(RoundAction(level_up, roll, self.kind * 2 + dmg, loss_mode))


class RerollBot(_LineBot):
    """리롤 라인: 3-2 L6, 스테이지 ≥3에서 50 초과분 슬로우롤, 4-1 L7. 리롤 뭉치 최우선."""
    kind = 0
    line_tag = "reroll"
    top_augment = "리롤 뭉치"
    level_plan = {(2, 1): 4, (2, 5): 5, (3, 2): 6, (4, 1): 7}

    def _base_roll(self, p, stage, rnd, danger):
        return ROLL_50 if stage >= 3 else ROLL_NONE


class FourCostBot(_LineBot):
    """4코 라인: 3-2 L6, 3-5 L7, 이자 유지, 4-2 L8 후 20까지 롤다운(위험 상태면 4-1), 이후 50 초과분 리롤."""
    kind = 1
    line_tag = "fourcost"
    level_plan = {(2, 1): 4, (2, 5): 5, (3, 2): 6, (3, 5): 7, (4, 2): 8}

    def _target(self, stage, rnd, danger):
        target = _target_level(self.level_plan, stage, rnd)
        if danger and (stage, rnd) >= (4, 1):
            target = max(target, 8)
        return target

    def _base_roll(self, p, stage, rnd, danger):
        if (stage, rnd) == (4, 2):
            return ROLL_20
        if (stage, rnd) > (4, 2):
            return ROLL_50
        return ROLL_NONE


class HighValueBot(_LineBot):
    """고밸류 라인: 리롤 없이 최대 이자, 4-2 L8, 5-2 L9, 레벨 9에서 0까지 리롤. 스테이지 2는 연패 운영."""
    kind = 2
    line_tag = "highvalue"
    prefer_econ = True
    level_plan = {(2, 1): 4, (2, 5): 5, (3, 2): 6, (3, 5): 7, (4, 2): 8, (5, 2): 9}

    def _base_roll(self, p, stage, rnd, danger):
        return ROLL_0 if p.level >= config.MAX_LEVEL else ROLL_NONE


class FastHighValueBot(_LineBot):
    """메타 반영 봇 (spec §10.0): 1차 파일럿 PPO 정책(runs/pilot_eval/ppo_3m*, 1000판)의 행동 통계를 옮긴 규칙.
    - 라인: 스테이지 ≤2 리롤 라인, 3-1~4-6 4코 라인, 4-7부터 고밸류 라인 (PPO: 고밸류 선택 4-6 24% → 4-7 50% → 5-1 87%).
    - 레벨: 2-1 L4, 2-5 L5, 3-2 L6, 3-5 L7, 4-1 L8, 4-5 L9 (PPO: 4-1 L8 45%, 5-1 평균 8.93).
    - 리롤: 4-6까지 안 함(이자 유지), 4-7~5단계 20까지, 6단계부터 전부 (PPO: 4-7 이후 20↑ 43–67%, 6단계 이후 전부 증가).
    - 연패 운영 안 함(PPO 0%). 증강은 PPO 선택 빈도 순 고정 우선순위. 캐리 유형은 공통 규칙(carry_dmg)."""
    kind = 2
    level_plan = {(2, 1): 4, (2, 5): 5, (3, 2): 6, (3, 5): 7, (4, 1): 8, (4, 5): 9}
    AUG_PRIORITY = ["패배의 미학", "목돈", "강화", "약화", "큰 그림", "급성장", "상징", "금고", "전리품", "황금 아이템",
                    "완성품", "이자 확장", "재료 꾸러미", "리롤 뭉치", "리롤 도우미"]

    def _augment(self, offers: list[Augment]) -> int:
        return min(range(len(offers)), key=lambda i: self.AUG_PRIORITY.index(offers[i].name))

    def _base_roll(self, p, stage, rnd, danger):
        if (stage, rnd) < (4, 7):
            return ROLL_NONE
        return ROLL_20 if stage <= 5 else ROLL_0

    def _round(self, p, stage, rnd, dmg, mask):
        danger = in_danger(p, stage)
        level_up = p.level < min(self._target(stage, rnd, danger), config.MAX_LEVEL)
        roll = self._base_roll(p, stage, rnd, danger)
        if danger and roll != ROLL_0:
            roll = ROLL_20
        kind = 0 if stage <= 2 else 1 if (stage, rnd) < (4, 7) else 2
        return encode_round(RoundAction(level_up, roll, kind * 2 + dmg, False))


class AdaptiveBot(_LineBot):
    """손으로 짠 적응형 기준선 (검토 rv2의 200판 스크래치 규칙 + 수정 A5). 매 결정마다 라인을 다시 고른다.
    - 종류: 리롤 도우미/리롤 뭉치 보유 → 리롤, 이자 확장/큰 그림 보유 → 고밸류, 그 외 4코 (앞 규칙 우선).
    - 캐리 유형: AD/AP(carry_dmg와 같은 셈, 딜템 1개 = 재료 2개) 차가 2 이상이면 많은 쪽(rv2 규칙).
      아니면 두 유형이 후보이고, 그 종류에서 경합(같은 라인을 쓰는 생존한 다른 플레이어 수)이 적은 쪽, 동률이면 carry_dmg.
    - 레벨·리롤·연패 운영: 고른 종류의 라인 봇 규칙(_round)을 그대로 쓴다. 증강·조합·회전초밥: 기본 라인 봇 규칙(전투 점수).
    경합은 다른 플레이어의 라인을 봐야 하므로 `self.lobby`를 쓴다. 평가 루프가 결정 전에 설정해야 하며(관측의
    line_contention과 같은 정보), 설정하지 않고 라운드 결정을 부르면 오류를 낸다(경합 없는 다른 봇으로 조용히 바뀌지 않게)."""
    kind = 1
    REROLL_AUGS = frozenset({"리롤 도우미", "리롤 뭉치"})
    HIGHVALUE_AUGS = frozenset({"이자 확장", "큰 그림"})

    def __init__(self, lobby=None):
        super().__init__()
        self.lobby = lobby
        self._line_bots = {0: RerollBot(), 1: FourCostBot(), 2: HighValueBot()}

    def choose_line(self, p: PlayerState) -> int:
        held = {aug.name for aug, _ in p.augments}
        kind = 0 if held & self.REROLL_AUGS else 2 if held & self.HIGHVALUE_AUGS else 1
        ad = p.components.count(Component.AD) + 2 * p.items.count(Item.AD_CARRY_ITEM)
        ap = p.components.count(Component.AP) + 2 * p.items.count(Item.AP_CARRY_ITEM)
        if abs(ad - ap) >= 2:
            return kind * 2 + int(ap > ad)
        if self.lobby is None:
            raise RuntimeError("AdaptiveBot.lobby is not set (needed for line contention)")
        cont = [sum(q.alive and q.pid != p.pid and q.line == kind * 2 + d for q in self.lobby.players) for d in (0, 1)]
        dmg = carry_dmg(p) if cont[0] == cont[1] else int(cont[1] < cont[0])
        return kind * 2 + dmg

    def act(self, phase: Phase, p: PlayerState, ctx: dict, mask: np.ndarray, rng: np.random.Generator) -> int:
        if phase == Phase.AUGMENT:
            return self._augment(ctx["offers"])
        line = self.choose_line(p)
        if phase == Phase.CRAFT:
            return self._craft(line % 2, mask)
        if phase == Phase.CAROUSEL:
            return self._carousel(line % 2, mask)
        return self._line_bots[line // 2]._round(p, ctx["stage"], ctx["round"], line % 2, mask)


class AdaptiveRv2Bot(AdaptiveBot):
    """보고서의 주 사람 규칙 기준선: 검토 rv2의 200판 스크래치 규칙. AdaptiveBot에서 종류 규칙만 줄인다
    (리롤 도우미 → 리롤, 그 외 4코; 리롤 뭉치·이자 확장·큰 그림 규칙 없음). 캐리·경합·레벨·증강 선택은 AdaptiveBot과 같다."""
    REROLL_AUGS = frozenset({"리롤 도우미"})
    HIGHVALUE_AUGS = frozenset()


BOT_TYPES = {"reroll": RerollBot, "fourcost": FourCostBot, "highvalue": HighValueBot, "fasthv": FastHighValueBot,
             "random": RandomBot, "adaptive": AdaptiveBot, "adaptive_rv2": AdaptiveRv2Bot}
LINE_BOT_NAMES = ["reroll", "fourcost", "highvalue", "fasthv"]
# 2차 기본 로비 (spec §10.0): 랜덤봇 제외, 지배 전략(fasthv)을 두 명이 쓰는 메타
DEFAULT_LOBBY = ["reroll", "reroll", "fourcost", "fourcost", "highvalue", "fasthv", "fasthv"]
LOBBIES: dict[str, list[str] | None] = {
    "default": DEFAULT_LOBBY,
    "reroll": ["reroll"] * 6 + ["random"],
    "fourcost": ["fourcost"] * 6 + ["random"],
    "highvalue": ["highvalue"] * 6 + ["random"],
    "fasthv": ["fasthv"] * 6 + ["random"],
    "random": None,  # 매 판 sample_random_lobby
}


def make_bots(names: list[str]) -> list:
    return [BOT_TYPES[n]() for n in names]


def sample_random_lobby(rng: np.random.Generator) -> list[str]:
    """7자리를 라인 봇 4종(LINE_BOT_NAMES)에서 균등 추출하고, 50% 확률로 1자리를 랜덤봇으로 바꾼다."""
    names = [LINE_BOT_NAMES[int(i)] for i in rng.integers(0, len(LINE_BOT_NAMES), size=7)]
    if rng.random() < 0.5:
        names[int(rng.integers(0, 7))] = "random"
    return names
