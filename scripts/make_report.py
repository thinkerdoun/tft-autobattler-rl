"""최종 보고서 PPT 생성 (Task 15).

    uv run python scripts/make_report.py            # report/report.pptx
    uv run python scripts/make_report.py --check    # 생성 후 도형 위치·이미지 경로 검사만 출력
    uv run python scripts/make_report.py --v2-results results/v21/v1_vs_v21.md   # 최종본: 슬라이드 31–33 = v2.1 환경 재실험

수치와 판정은 results/summary.md(사람이 다듬은 해석 블록), results/intervention.md, results/b1_ppo_mf.md,
figures/tab_stat_tests.md에서 그대로 옮겼다. 환경 감사 슬라이드(29–30)는 summary.md §13에서 옮겼다.
--v2-results가 있으면 슬라이드 31–32가 'v2.1 환경 재실험'(results/v21/v1_vs_v21.md, results/v21/balance_v21.md, v2 밸런스는
results/v2/balance_v2.md에서 옮김; v2.1 = v2 + PvE 연패 운영 금지, 이전 v2 결과는 results/v2/에 보존)이고
슬라이드 33이 '학습된 에이전트끼리 대결'(results/v21/agent_vs_agent.md)이며 본문 35장, 없으면 슬라이드 31이 '향후 과제: v2 수정 목록 F1–F6'(스펙 docs/superpowers/specs/2026-12-09-env-v2-design.md)이고
본문 33장이다. 그 뒤에 부록(구분 장, A1–A4, 참고문헌).
그림은 figures/*.png, 뷰어 화면은 viewer/screenshots/*.png를 쓴다. 16:9(13.333 × 7.5 in), 글꼴 맑은 고딕.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SHOT = ROOT / "viewer" / "screenshots"
OUT = ROOT / "report" / "report.pptx"
REPO_URL = "https://github.com/thinkerdoun/tft-autobattler-rl"

FONT = "맑은 고딕"
SW, SH = 13.333, 7.5            # 슬라이드 크기 (in)
MX = 0.55                       # 좌우 여백

# 색: 짙은 남색(지배) + 금색(경제·강조 하나) + 그림과 같은 DQN 파랑·PPO 주황
INK = RGBColor(0x17, 0x22, 0x36)
INK2 = RGBColor(0x2B, 0x3A, 0x55)
GOLD = RGBColor(0xE0, 0xA1, 0x1B)
MUTED = RGBColor(0x5E, 0x68, 0x78)
PANEL = RGBColor(0xF1, 0xF3, 0xF7)
LINE = RGBColor(0xD5, 0xDA, 0xE3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DQN_C = RGBColor(0x26, 0x7B, 0xE0)
PPO_C = RGBColor(0xF0, 0x73, 0x30)
GOOD = RGBColor(0x1E, 0x8A, 0x5A)
BAD = RGBColor(0xC0, 0x39, 0x2B)


# ------------------------------------------------------------------ 글자
def _style_run(run, size, color, bold=False, italic=False):
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    latin = rPr.find(qn("a:latin"))
    for tag in ("a:ea", "a:cs"):
        if rPr.find(qn(tag)) is None:
            el = etree.SubElement(rPr, qn(tag))
            el.set("typeface", FONT)
            latin.addnext(el) if tag == "a:ea" else rPr.find(qn("a:ea")).addnext(el)


def _runs(p, text, size, color, bold=False, accent=None):
    """'**굵게**' 표기를 굵은 run으로(accent가 있으면 그 색)."""
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run()
            r.text = part[2:-2]
            _style_run(r, size, accent or color, bold=True)
        else:
            r = p.add_run()
            r.text = part
            _style_run(r, size, color, bold=bold)


def _bullet(p, level=0, char="•"):
    pPr = p._p.get_or_add_pPr()
    mar = 0.24 + 0.28 * level
    pPr.set("marL", str(int(Inches(mar))))
    pPr.set("indent", str(-int(Inches(0.22))))
    for tag in ("a:buNone", "a:buChar", "a:buFont", "a:buClr"):
        el = pPr.find(qn(tag))
        if el is not None:
            pPr.remove(el)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", "E0A11B" if level == 0 else "5E6878")
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char if level == 0 else "–")


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, accent=None, space_after=6, line_spacing=1.08, margin=0.05,
         name=None):
    """paras: 문자열 또는 리스트. 항목이 ('-', s)면 글머리 기호, ('--', s)면 2단계, ('h', s)면 굵은 소제목."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    if isinstance(paras, str):
        paras = [paras]
    first = True
    for item in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        kind, s = ("", item) if isinstance(item, str) else item
        if kind == "h":
            _runs(p, s, size, accent or INK, bold=True)
            p.space_before = Pt(4)
        else:
            _runs(p, s, size, color, bold=bold, accent=accent)
            if kind in ("-", "--"):
                _bullet(p, 0 if kind == "-" else 1)
    return tb


def box(slide, x, y, w, h, fill=PANEL, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def label_box(slide, x, y, w, h, s, fill, color=WHITE, size=14, bold=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = box(slide, x, y, w, h, fill=fill, shape=shape, radius=0.15)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.04))
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        _runs(p, ln, size if i == 0 else size - 2, color, bold=bold if i == 0 else False)
    return b


def card(slide, x, y, w, h, title, paras, size=14, title_color=INK, fill=PANEL, accent=None):
    box(slide, x, y, w, h, fill=fill)
    text(slide, x + 0.18, y + 0.12, w - 0.36, 0.45, title, size=17, bold=True, color=title_color)
    text(slide, x + 0.18, y + 0.6, w - 0.36, h - 0.7, paras, size=size, accent=accent, space_after=5)


# ------------------------------------------------------------------ 표
def table(slide, x, y, w, col_w, rows, size=14, row_h=0.42, header_fill=INK, zebra=True,
          first_col_bold=True, col_align=None, highlight=None):
    """rows[0] = 머리글. col_w = 열 너비 비율. highlight = {행 번호: 배경색}."""
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gs.table
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(w * cw / tot)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
    # 기본 표 스타일의 띠·머리글 서식 끄기(직접 칠함)
    tblPr = gs._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "0")
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = header_fill
            elif highlight and i in highlight:
                c.fill.fore_color.rgb = highlight[i]
            else:
                c.fill.fore_color.rgb = PANEL if (zebra and i % 2 == 0) else WHITE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            if col_align and col_align[j]:
                p.alignment = col_align[j]
            if i == 0:
                _runs(p, str(val), size, WHITE, bold=True)
            else:
                _runs(p, str(val), size, INK, bold=(first_col_bold and j == 0), accent=INK)
    return gs


# ------------------------------------------------------------------ 그림
def picture(slide, path: Path, x, y, max_w, max_h, align="center"):
    """비율을 유지해 (max_w × max_h) 안에 맞춘다."""
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        iw, ih = im.size
    r = iw / ih
    w, h = max_w, max_w / r
    if h > max_h:
        h, w = max_h, max_h * r
    px = x + (max_w - w) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y), Inches(w), Inches(h))
    pic.name = path.name
    return pic, (px, y, w, h)


# ------------------------------------------------------------------ 차트
def bar_chart(slide, x, y, w, h, cats, series, colors, horizontal=False, number_format='0.0',
              legend=True, font_size=12, val_axis=None, title=None, gap=60, label_series=None):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.name = FONT
    ch.font.size = Pt(font_size)
    ch.font.color.rgb = INK
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(font_size)
        ch.legend.font.name = FONT
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        for p in ch.chart_title.text_frame.paragraphs:
            for r in p.runs:
                _style_run(r, font_size + 1, INK, bold=True)
    else:
        ch.has_title = False
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -10 if len(series) > 1 else 0
    targets = [plot] if label_series is None else [plot.series[k] for k in label_series]
    if label_series is None:
        plot.has_data_labels = True
    for t in targets:
        dl = t.data_labels
        dl.show_value = True
        dl.number_format = number_format
        dl.number_format_is_linked = False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(font_size)
        dl.font.name = FONT
    for s, c in zip(plot.series, colors):
        s.invert_if_negative = False
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(font_size)
    va.tick_labels.font.color.rgb = MUTED
    if val_axis:
        lo, hi = val_axis
        va.minimum_scale, va.maximum_scale = lo, hi
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(font_size)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = LINE
    ca.has_major_gridlines = False
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return gf


# ------------------------------------------------------------------ 슬라이드 틀
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(SW)
        self.prs.slide_height = Inches(SH)
        self.blank = self.prs.slide_layouts[6]
        self.slides = []          # (slide, title)

    def new(self, title, tag=None, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = INK if dark else WHITE
        if tag:
            text(s, MX, 0.32, 8, 0.32, tag, size=12, bold=True, color=GOLD, margin=0)
        if title:
            text(s, MX, 0.6, SW - 2 * MX, 0.75, title, size=26 if len(title) <= 40 else 23, bold=True,
                 color=WHITE if dark else INK, margin=0, anchor=MSO_ANCHOR.TOP, name="Title")
        self.slides.append((s, title))
        return s

    def finish(self):
        n = len(self.slides)
        for i, (s, _) in enumerate(self.slides, 1):
            if i == 1:
                continue
            dark = s.background.fill.fore_color.rgb == INK
            text(s, SW - MX - 1.0, SH - 0.36, 1.0, 0.26, f"{i} / {n}", size=10,
                 color=LINE if dark else MUTED, align=PP_ALIGN.RIGHT, margin=0)
            text(s, MX, SH - 0.36, 6, 0.26, "TFT식 오토배틀러 RL · DQN vs PPO", size=10,
                 color=LINE if dark else MUTED, margin=0)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# ================================================================== 슬라이드
APPX = "부록"


def build(v2_results: Path | None = None) -> Deck:
    d = Deck()
    CW = SW - 2 * MX          # 본문 너비 12.233
    TOP = 1.5                 # 제목 아래 본문 시작
    HL = RGBColor(0xE6, 0xF0, 0xFB)

    # 1. 표지 ---------------------------------------------------------
    s = d.new(None, dark=True)
    text(s, 0.9, 1.15, 11, 0.4, "강화학습개론 최종 프로젝트 · 새 환경 설계 트랙", size=16, color=GOLD, bold=True, margin=0)
    text(s, 0.9, 1.7, 11.5, 1.9, ["증강·아이템에 맞춰 운영을 바꾸도록", "RL이 학습하는가 — DQN vs PPO"],
         size=40, bold=True, color=WHITE, margin=0, space_after=2)
    text(s, 0.9, 3.65, 11.5, 0.5, "TFT식 8인 로비 시뮬레이터를 직접 설계하고 DQN과 PPO를 비교한다",
         size=20, color=LINE, margin=0)
    box(s, 0.9, 4.55, 5.2, 0.8, fill=INK2)
    text(s, 1.1, 4.6, 4.8, 0.7, "20221520 권도운", size=24, bold=True, color=GOLD,
         anchor=MSO_ANCHOR.MIDDLE, margin=0)
    tb = text(s, 0.9, 5.65, 11.5, 0.45, "GitHub  **" + REPO_URL + "**", size=18, color=LINE, accent=WHITE, margin=0)
    tb.click_action.hyperlink.address = REPO_URL   # 글자색을 유지하려고 도형 단위 링크
    text(s, 0.9, 6.25, 11.5, 0.4, "1인 프로젝트 · 2026년 12월 · 코드·학습된 모델·리플레이 뷰어는 저장소에 공개",
         size=14, color=LINE, margin=0)

    # 2. 주제·목표 -----------------------------------------------------
    s = d.new("상위권 실력 = 증강·아이템에 맞춘 운영 — RL이 이것을 배우는가", "1 · 주제와 목표")
    text(s, MX, TOP, 6.3, 3.3, [
        ("h", "동기"),
        "상위권과 일반 유저의 차이는 판마다 무작위인 **증강·아이템에 맞춰 운영을 바꾸는 능력**이다. 정답 운영은 하나가 아니다.",
        ("h", "목표"),
        ("-", "**최적화 목표**: 에피소드 끝 랭커식 순위 보상 기대값 최대화 → 평균 등수↓ · 4등 이내↑ · 7·8등↓"),
        ("-", "운영 결정만 추상화한 **8인 로비 시뮬레이터** 직접 설계 (reset/step)"),
        ("-", "**DQN·PPO**를 PyTorch로 직접 구현, 규칙 봇·적응형 봇과 비교"),
        ("-", "시드 5개, 짝지은 비교·Welch t·Holm 보정, 행동 분석·개입 실험"),
    ], size=15)
    text(s, MX, 5.05, 6.3, 1.3, [
        ("h", "전제"),
        "한 덱이 항상 우월하면 적응할 이유가 없다. **환경 밸런스가 실험의 전제**라 환경을 세 번 고쳤다(슬라이드 10–11). 용어는 슬라이드 3.",
    ], size=15)
    box(s, 7.25, TOP, 5.53, 4.95, fill=PANEL)
    text(s, 7.45, TOP + 0.12, 5.1, 0.4, "연구 질문", size=18, bold=True, margin=0)
    text(s, 7.45, TOP + 0.62, 5.15, 2.9, [
        "**RQ1.** 증강(경제/전투)·아이템·경합에 따라 덱 라인, AD/AP 캐리, 레벨업·리롤 타이밍, 연패 운영을 **스스로 바꾸도록** 학습하는가?",
        "**RQ2.** 고정 전략 규칙 봇보다 나은가?",
        "**RQ3.** 랭커식 비대칭 보상이 7·8등 회피와 연패 운영을 늘리는가?",
    ], size=15, space_after=10)
    box(s, 7.45, 4.4, 5.13, 1.9, fill=WHITE, line=LINE)
    text(s, 7.6, 4.47, 4.85, 1.8, [
        ("h", "한 줄 답 (결과 요약)"),
        "RQ1 DQN **부분적으로 예**, PPO **아니오**(greedy 기준) · RQ2 (v1) DQN 3.55등 < 최강 봇 4.03등(같은 판 5/5 시드, Holm 후 p = 0.11; v2.1은 슬라이드 32) · RQ3 보상 모양 효과 **검출되지 않음**",
    ], size=14, space_after=3)

    # 3. TFT 용어집 ------------------------------------------------------
    s = d.new("TFT 용어 12개는 시뮬레이터에서 단순화된 형태로 쓰인다", "1 · 용어")
    table(s, MX, TOP - 0.1, CW, [1.9, 4.6, 5.0], [
        ["용어", "실제 TFT에서의 뜻", "이 시뮬레이터에서"],
        ["증강", "2-1 · 3-2 · 4-2에 3개 중 1개를 고르는 영구 효과", "15종 × 등급 3(실버·골드·프리즘)"],
        ["덱 라인 · 캐리", "노리는 조합, 아이템을 몰아줄 주력 딜러", "리롤 · 4코 · 고밸류 × AD/AP 캐리 = 라인 6종"],
        ["리롤 덱 / 4코 / 고밸류", "저코스트 3성 / 4코스트 2성 / 9레벨 5코스트 덱", "라인 3종의 목표"],
        ["리롤", "2골드로 상점 5칸을 새로 뽑기", "라운드 결정의 '리롤 기준' 4단계"],
        ["슬로우롤", "50골드(이자 상한)를 지키며 초과분만 리롤", "리롤 기준 '50 초과분'"],
        ["롤다운", "목표 골드까지 한 번에 리롤해 덱을 완성", "리롤 기준 '20까지' · '0까지'"],
        ["3성 (별)", "같은 기물 3개 → 2성, 9개 → 3성", "보유 사본 수로 별이 정해진다(공유 풀)"],
        ["이자", "10골드당 1골드, 상한 5", "실제 수치 그대로"],
        ["연승 · 연패", "연속 승리·패배에 보너스 골드", "'연패 운영' = 보드 파워 ×0.5로 일부러 짐"],
        ["회전초밥", "x-4 공동 선택, 체력 낮은 순으로 고름", "재료 1개 선택(AD · AP · 방어)"],
        ["순방 · LP", "4등 이내(랭크 점수 LP를 얻음)", "지표 '4등 이내 비율', 보상 모양의 근거"],
        ["PvE · PvP", "몬스터전 · 다른 플레이어와 대전", "PvE: 1-2~1-4, x-7 (연패 운영 무의미)"],
    ], size=13, row_h=0.4)

    # 4. 로비·라운드 ----------------------------------------------------
    s = d.new("환경: 8인 로비에서 라운드마다 한 번 운영을 결정한다 (한 판 약 50스텝)", "2 · 환경 — 게임 진행")
    text(s, MX, TOP - 0.05, 6, 0.35, "스테이지 1과 스테이지 2–7의 라운드 구성", size=15, bold=True, margin=0)
    y0 = TOP + 0.4
    stage1 = [("1-2", "PvE"), ("1-3", "PvE"), ("1-4", "PvE")]
    stageN = [("x-1", "PvP"), ("x-2", "PvP"), ("x-3", "PvP"), ("x-4", "회전초밥"), ("x-5", "PvP"), ("x-6", "PvP"), ("x-7", "PvE")]
    col = {"PvE": RGBColor(0x8A, 0x94, 0xA6), "PvP": INK2, "회전초밥": GOLD}
    bw, gap = 0.98, 0.1
    xx = MX
    for nm, kd in stage1:
        label_box(s, xx, y0, bw, 0.78, f"{nm}\n{kd}", col[kd], size=15)
        xx += bw + gap
    xx += 0.35
    for nm, kd in stageN:
        label_box(s, xx, y0, bw, 0.78, f"{nm}\n{kd}", col[kd], color=INK if kd == "회전초밥" else WHITE, size=15)
        xx += bw + gap
    text(s, MX, y0 + 0.85, 12, 0.35,
         "증강 선택: 2-1 · 3-2 · 4-2 (3개 중 1개)   |   마지막 라운드 7-6 (그때까지 남으면 체력 순)   |   x = 2…7",
         size=14, color=MUTED, margin=0)
    cy, ch_, cw = 3.25, 3.4, (CW - 0.6) / 3
    card(s, MX, cy, cw, ch_, "순위와 매칭", [
        ("-", "8명, 체력 100. **탈락 순서가 순위**"),
        ("-", "에이전트 1명 + 규칙 봇 7명"),
        ("-", "PvP: 생존자끼리 무작위 매칭(홀수면 복제본)"),
        ("-", "에이전트 탈락 시 에피소드 종료"),
    ], size=17)
    card(s, MX + cw + 0.3, cy, cw, ch_, "전투와 피해", [
        ("-", "승률 = P_me^k / (P_me^k + P_opp^k), **k = 3**"),
        ("-", "패배 피해 = 스테이지 기본 + 승자 레벨 × (파워 격차 비율)^0.5"),
        ("-", "실제 규칙 '기본 + 남은 적 기물 수'의 근사"),
    ], size=17)
    card(s, MX + 2 * (cw + 0.3), cy, cw, ch_, "왜 연패 운영이 의미 있나", [
        ("-", "회전초밥: **체력 낮은 순**으로 재료 선택"),
        ("-", "연패 보너스 골드(패배의 미학 포함)"),
        ("-", "대가는 체력 — 잘못하면 8등"),
        ("-", "**PvP에서만** 의미(PvE는 연패·체력 불변)"),
    ], size=17)
    notes(s, "승리 확률은 Bradley–Terry 형태이며 k=3. 패배 피해 = 스테이지 기본 피해 + 승자 레벨 × (파워 격차 비율)^0.5로, 실제 규칙 '기본 피해 + 살아남은 적 기물 수'의 근사다. PvP는 생존자끼리 무작위 매칭하고 홀수면 1명은 복제본과 대결한다. PvE 라운드에서는 연패·체력이 바뀌지 않고 몬스터전 보상만 준다.")

    # 5. 경제 -----------------------------------------------------------
    s = d.new("경제는 실제 TFT 수치를 그대로 쓴다 (Set 19 패치 19.1, 일부 Set 18)", "2 · 환경 — 경제")
    table(s, MX, TOP, 8.1, [1.25, 4.2], [
        ["항목", "시뮬레이터 값 (= 실제 TFT)"],
        ["기본 수입", "1-2: 2 · 1-3: 2 · 1-4: 3 · 2-1: 4 · 이후 5, PvP 승리 +1"],
        ["이자", "10골드당 1, 상한 5 (이자 확장 증강 시 7)"],
        ["연승·연패 보너스", "2–4연속 +1 · 5연속 +2 · 6연속 이상 +3"],
        ["경험치", "라운드마다 자동 +2, 4골드 = 4 XP → 1 XP = 1골드"],
        ["레벨 필요 XP", "→3: 2 · →4: 6 · →5: 10 · →6: 20 · →7: 36 · →8: 60 · →9: 68"],
        ["상점 확률 (1–5코)", "L6 30/40/25/5/0 · L8 15/20/32/30/3 · L9 10/17/25/33/15"],
        ["리롤·풀", "리롤 2골드, 상점 5칸, 기물당 복제 30/25/18/10/9"],
        ["표준 레벨 곡선", "2-1 L4 · 2-5 L5 · 3-2 L6 · 3-5 L7 · 4-1 L8 · 5-1 L9"],
    ], size=14, row_h=0.5)
    card(s, 8.95, TOP, 3.83, 4.5, "설계 근거", [
        ("-", "레벨업·리롤·이자 판단이 **실제와 같은 비용 구조**에서 일어나야 '운영'을 학습했다고 말할 수 있다"),
        ("-", "추상화는 기물·전투에만 두고 경제 수치는 조사(r1·r3)에서 옮김"),
        ("-", "최대 레벨 9 (실제 10)"),
    ])
    text(s, MX, 6.15, CW, 0.7, [
        "출처 충돌: 연승 '2연속 +1' 지급 여부는 출처마다 다름. 표준 레벨 곡선은 봇 규칙·분석 기준선에만 쓴다.",
    ], size=13, color=MUTED, margin=0)
    notes(s, "레벨업·리롤·이자 판단이 실제와 같은 비용 구조에서 일어나야 '운영'을 학습했다고 말할 수 있다. 그래서 추상화는 기물·전투 쪽에만 두고 경제 수치는 docs/research r1·r3 조사로 옮겼다. 최대 레벨은 9(실제 10)이고 대부분 판이 9에서 끝난다. 연승 보너스의 2연속 +1 지급 여부는 출처마다 달라 보고서에 기록했다.")

    # 6. 기물·아이템·증강 ------------------------------------------------
    s = d.new("기물 6역할 × 아이템 6종 × 증강 15종으로 '판마다 다른 상황'을 만든다", "2 · 환경 — 기물·아이템·증강")
    cw = (CW - 0.5) / 3
    card(s, MX, TOP, cw, 4.4, "기물 30종 · 덱 라인 6종", [
        "코스트 1–5 × 역할 6, 가상 이름",
        ("-", "AD 딜러 · AP 딜러"),
        ("-", "AD 브루저 · AP 브루저"),
        ("-", "순수 탱커 · CC 탱커(상대 파워 감소)"),
        ("h", "덱 라인 = 3 × 캐리 AD/AP"),
        ("-", "**리롤**: 1–3코 캐리 3성"),
        ("-", "**4코 운영**: 4코 2성"),
        ("-", "**9레벨 고밸류**: 5코"),
    ], size=14)
    card(s, MX + cw + 0.25, TOP, cw, 4.4, "아이템: 재료 3 → 완성 6", [
        "재료 AD : AP : 방어 = **3 : 2 : 3** (AP가 귀함)",
        ("-", "AD+AD AD 딜템 · AP+AP AP 딜템"),
        ("-", "AD+AP 범용 딜템"),
        ("-", "AD+방어 AD 브루저템"),
        ("-", "AP+방어 AP 브루저템"),
        ("-", "방어+방어 탱템"),
        "궁합 배율: 딱 맞음 **×1.4** · 부분 ×1.15 · 안 맞음 ×1.05 → 아이템이 AD/AP 캐리 선택을 가른다",
    ], size=14)
    card(s, MX + 2 * (cw + 0.25), TOP, cw, 4.4, "증강 15종 × 등급 3", [
        ("-", "**경제**: 목돈 · 급성장 · 이자 확장 · 금고 · 리롤 뭉치"),
        ("-", "**전투**: 재료 꾸러미 · 완성품 · 강화 · 약화 · 리롤 도우미 · 상징"),
        ("-", "**혼합**: 전리품 · 황금 아이템 · 패배의 미학 · 큰 그림"),
        "등급 실버 ×0.7 · 골드 ×1.2 · 프리즘 ×1.9. 판마다 3라운드 등급 패턴을 뽑는다 → **고점 판 / 망한 판**",
    ], size=14)
    text(s, MX, 6.05, CW, 0.85, [
        ("-", "**리롤 도우미**: 라인 타깃 구매 시 확률 0.5 × 등급 배율(골드 60%, 프리즘 95%)로 사본 1개 무료 → 리롤 라인에서만 가치"),
        ("-", "**리롤 뭉치**: 무료 리롤 10회 × 등급 배율(골드 12회), 리롤 모드 첫 라운드에 소진"),
    ], size=13, color=MUTED, margin=0, space_after=2)

    # 7. 보드 파워 v3 ----------------------------------------------------
    s = d.new("보드 파워 v3: 기물 수가 아니라 덱 완성도·아이템 궁합·증강이 힘을 정한다", "2 · 환경 — 보드 파워")
    box(s, MX, TOP, 6.35, 0.95, fill=INK)
    text(s, MX + 0.2, TOP + 0.05, 6.0, 0.85,
         "보드 파워 = 캐리 파워 × 전열 계수 × 시너지 계수 × 증강 배율 + 보조 기물 항(상한 12)",
         size=16, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, margin=0)
    text(s, MX, TOP + 1.15, 6.35, 4.1, [
        ("-", "**캐리 파워** = 덱 캐리 2명의 Σ 코스트 기본값 {1, 1.35, 1.8, 4.2, 7.5} × 별 배율 {1, 1.64, 2.7} × Π 아이템 배율"),
        ("-", "**전열 계수** 0.6–1.3: 탱커·브루저의 별 수준과 전열 아이템"),
        ("-", "**시너지 계수** = 1 + 0.30 × 덱 핵심 기물을 갖춘 비율 (+0.10 상징)"),
        ("-", "**레벨은 상점 확률과 보조 기물 항에만** 영향: 같은 캐리·아이템이면 L7과 L9 파워 동일 → 레벨업 타이밍은 실제와 다름(한계)"),
        ("-", "별 배율 = 실제 체력·공격력 배율의 √(체력×DPS)"),
    ], size=14)
    notes(s, "학습 정책의 레벨이 표준보다 1–2 낮은 것은 이 설계에서 합리적이다(표준 곡선 강제 시 +0.5–0.8등 악화, 슬라이드 30).")
    bar_chart(s, 7.15, TOP - 0.05, 5.65, 4.55,
              ["미완성 리롤 L7\n(캐리 1성)", "리롤 L7\n아이템 불일치", "완성 4코 L8", "완성 리롤 L7", "완성 고밸류 L9"],
              [("보드 파워", (13.7, 34.6, 43.6, 57.2, 77.8))],
              [DQN_C], horizontal=True, legend=False, font_size=12, title="예시 보드의 파워 (증강 없음)", gap=45)
    text(s, 7.2, 6.0, 5.6, 0.85, "아이템이 안 맞으면 0.60배, 캐리가 1성이면 0.24배. 덱을 완성하고 아이템을 맞춰야 강해진다 → 상황마다 최적 덱이 바뀐다.",
         size=13, color=MUTED, margin=0)

    # 8. 상대 봇 ---------------------------------------------------------
    s = d.new("상대는 규칙 봇 7명 — 1차 학습 정책을 흉내 낸 메타 봇을 포함한다", "2 · 환경 — 상대 봇과 로비")
    table(s, MX, TOP, CW, [1.35, 1.4, 5.6, 1.15], [
        ["봇", "주력 라인", "운영 규칙", "기본 로비"],
        ["리롤봇", "리롤", "3-2 L6에서 50 초과분 슬로우롤, 4-1 L7, 딜템 우선", "2명"],
        ["4코봇", "4코", "이자 유지, 4-2 L8 롤다운(20골드까지)", "2명"],
        ["고밸류봇", "고밸류", "최대 이자, 5-2 L9 후 올인, L9 전에는 리롤하지 않음", "1명"],
        ["빠른고밸류봇", "고밸류 (빠른 템포)", "1차 파일럿 학습 정책의 행동 통계를 옮긴 **메타 반영 봇** (4-1 L8, 4-5 L9)", "2명"],
        ["랜덤봇", "—", "유효 행동 중 무작위", "기준선만"],
    ], size=14, row_h=0.5, col_align=[None, None, None, PP_ALIGN.CENTER])
    cw = (CW - 0.3) / 2
    card(s, MX, 4.75, cw, 1.95, "모든 봇의 공통 규칙", [
        ("-", "AD/AP 캐리 = 보유 재료가 많은 쪽"),
        ("-", "체력 ≤ 2 × (다음 스테이지 피해 + 5)면 롤다운하고 연패 중단"),
    ])
    card(s, MX + cw + 0.3, 4.75, cw, 1.95, "랜덤 로비 (로비 암기 검사용)", [
        ("-", "7자리를 라인 봇 4종에서 무작위, 50% 확률로 랜덤봇 1자리"),
        ("-", "봇 보드 파워에 판 단위 로그정규 노이즈 σ = 0.1"),
    ])

    # 9. 추상화 비율 -----------------------------------------------------
    s = d.new("실제 TFT를 의도적으로 줄였다 — 기물·풀은 약 46%·45%, 완성템은 1/6로", "2 · 환경 — 추상화")
    table(s, MX, TOP - 0.05, CW, [1.7, 2.6, 2.6, 3.1], [
        ["항목", "실제 TFT", "시뮬레이터", "비율 · 처리"],
        ["코스트별 기물 종류", "10–22 (Set 18: 14/13/14/14/10)", "6", "상점 희석(6/N)으로 적중률 보정"],
        ["기물 총수 · 풀 총량", "65 · 1,227 (Set 18)", "30 · 552", "약 46% · 45% (복제 수는 동일)"],
        ["최대 레벨", "10", "9", "대부분 판이 9에서 끝남"],
        ["재료 / 완성템", "8 / 36", "3 / 6", "1/2.7 · 1/6"],
        ["증강 풀", "수백 개", "15종 × 등급 3", "의도적 축소"],
        ["별 합성", "같은 기물 3개 → 2성", "사본 수로 별 결정 (공유 풀)", "구매·판매가 풀을 바꾼다"],
        ["벤치 · 아이템 배치 · 포지셔닝", "직접 조작", "자동 (슬라이드 13)", "포지셔닝은 비목표"],
        ["전투", "시간 기반 자동 전투", "파워 + Bradley–Terry", "'전투를 예측으로 대체'(Riot GDC 2023) 계열"],
        ["결정 단위", "라운드 안에서 수십 행동", "라운드당 1결정 (96행동)", "한 판 약 50스텝, 15 ms/판"],
    ], size=13, row_h=0.43)
    text(s, MX, 5.88, CW, 1.15, [
        ("-", "근거: 46개 run·다중 시드를 1인 일정에 돌리려면 한 판이 ms 단위여야 했다(유닛 단위는 디버깅만 2–3일)."),
        ("-", "가정: 재료 8종 균등 드랍(→ 3:2:3), 증강 등급 분포의 비공개 부분은 설계자 선택. 결론은 이 시뮬레이터 안으로 한정."),
        ("-", "**데이터셋·전처리**: 외부 데이터셋 없음 — 실제 수치 조사(r1–r4) → 추상화·상점 희석 보정(6/N), 관측 115차원 스케일 정규화·무효 행동 마스크(슬라이드 13)."),
    ], size=13, color=MUTED, margin=0, space_after=3)

    # 10. 환경 설계 반복 ---------------------------------------------------
    s = d.new("환경을 세 번 고쳤다: 지배 전략 발견 → 메타 봇 → 기물 수 파워 제거", "2 · 환경 — 설계 반복")
    steps = [
        ("1차 파일럿", "보드 파워 v1", "76.7% / 59.0%", "'고밸류 + 4-1 L8' 하나로 수렴. 조건부 행동 없음", BAD),
        ("2차 파일럿", "메타 반영 봇 추가", "39.8% / 22.2%", "원인은 경합이 아니라 '레벨 = 기물 수'의 템포 이점", BAD),
        ("3차 파일럿", "v3: 기물 수·레벨 파워 제거", "12.1% / 11.0%", "DQN에서 조건부 선택이 처음 보임 (시드 1)", GOLD),
        ("본 실험", "v3, 4M 스텝, 시드 5", "11.0% / 12.2%", "DQN: 아이템·경합 5/5 시드, 리롤 도우미 4/5 시드", GOOD),
    ]
    sw_, sg = 2.82, 0.32
    for i, (nm, chg, first, find, c) in enumerate(steps):
        x0 = MX + i * (sw_ + sg)
        label_box(s, x0, TOP, sw_, 0.55, nm, INK, size=16)
        box(s, x0, TOP + 0.6, sw_, 2.55, fill=PANEL)
        text(s, x0 + 0.12, TOP + 0.68, sw_ - 0.24, 0.6, chg, size=14, bold=True, margin=0)
        text(s, x0 + 0.12, TOP + 1.25, sw_ - 0.24, 0.3, "1등 비율 PPO / DQN", size=12, color=MUTED, margin=0)
        text(s, x0 + 0.12, TOP + 1.5, sw_ - 0.24, 0.45, first, size=20, bold=True, color=c, margin=0)
        text(s, x0 + 0.12, TOP + 2.0, sw_ - 0.24, 1.1, find, size=14, margin=0)
        if i < 3:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x0 + sw_ + 0.03), Inches(TOP + 1.65),
                                   Inches(sg - 0.06), Inches(0.4))
            a.fill.solid()
            a.fill.fore_color.rgb = GOLD
            a.line.fill.background()
    text(s, MX, TOP + 3.22, CW, 0.3, "1등 비율 읽는 법: 차수마다 환경이 달라 같은 정책의 성능 변화가 아니다. 76.7% → 11.0%는 성능 저하가 아니라 "
         "**지배 전략이 사라진 것**이다(균형이면 12.5% 근처).", size=13, color=MUTED, margin=0, accent=INK)
    text(s, MX, 5.35, CW, 1.6, [
        ("-", "**봇이 균형이어도 학습 정책에겐 지배 전략이 있을 수 있다** (1차: 게이트 통과, 1등 59–77%)"),
        ("-", "**메타 봇만으론 부족** — 원인(파워 공식의 템포 이점)을 고쳐야 했다"),
        ("-", "**판정 기준은 RQ 결과가 아니라 사전 봇 게이트** (다음 슬라이드)"),
    ], size=14, space_after=4, margin=0)

    # 11. 근거 상자: 환경 반복 ≠ 결과 맞추기 --------------------------------
    s = d.new("환경 반복은 결과 맞추기가 아니다 — 무엇을 결과 전에 고정했는가", "2 · 환경 — 사전 고정 근거")
    tl = [("12-04 23:52", "c0ca1c0", "밸런스 게이트 정의\n(봇 4종 [4.0, 5.0],\n최고–최저 ≤ 0.6)"),
          ("12-05 01:06", "08b4178", "보드 파워 v3 결정\n(같은 게이트 +\n조건별 최적 라인 상이)"),
          ("02:02", "06521f1", "본 실험 설정 고정\n(4M 스텝, 시드 5,\n그룹·평가 판)"),
          ("02:43", "e079b92", "분석 코드 커밋\n(이중차분 event_study,\n재료 구간 분석)"),
          ("08:13", "20536f6", "본 실험 결과\n커밋"),
          ("08:32 이후", "a5056f2 …", "그림·요약 +\n사후 분석 추가")]
    tw, tg = 1.82, 0.26
    for i, (t, h, what) in enumerate(tl):
        x0 = MX + i * (tw + tg)
        fill = GOOD if i < 4 else (GOLD if i == 4 else RGBColor(0x8A, 0x94, 0xA6))
        label_box(s, x0, TOP - 0.05, tw, 0.62, f"{t}\n{h}", fill, color=WHITE if i != 4 else INK, size=13)
        text(s, x0, TOP + 0.62, tw, 0.95, what, size=12, color=INK, align=PP_ALIGN.CENTER, margin=0, space_after=0,
             line_spacing=1.0)
        if i < len(tl) - 1:
            text(s, x0 + tw, TOP + 0.03, tg, 0.45, "→", size=18, bold=True, color=GOLD, align=PP_ALIGN.CENTER, margin=0)
    text(s, MX, TOP + 1.6, CW, 0.3, "커밋 시각(git log, 2026-12-04~05, KST). 분석 코드는 본 실험 결과보다 **5.5시간 먼저** 커밋됐다.",
         size=13, color=MUTED, margin=0, accent=INK)
    cw = (CW - 0.3) / 2
    card(s, MX, 3.55, cw, 3.35, "결과 전에 고정한 것 (확증적)", [
        ("-", "판정 기준 = **봇 게이트**(봇 4종 평균 [4.0, 5.0], 차이 ≤ 0.6, 최적 라인 상이)"),
        ("-", "사전 가설: **리롤 도우미 → 리롤 라인, 재료 → 캐리**"),
        ("-", "시드 1–4 새 시드, 평가 판 seed 12345–13344 공유"),
    ], size=17, title_color=GOOD)
    card(s, MX + cw + 0.3, 3.55, cw, 3.35, "결과를 본 뒤 추가한 것 (탐색적으로 표시)", [
        ("-", "획득 20판 미만 시드 제외, 경합 × 재료 층화"),
        ("-", "PvP 기준 연패 재계산, 짝지은 비교·Holm (외부 검토)"),
        ("-", "관측 개입, 적응형 봇, 출력 분리 PPO (외부 검토)"),
        ("-", "재현 안 된 파일럿 결과도 그대로 보고"),
    ], size=17, title_color=MUTED)
    notes(s, "분석 코드 e079b92(02:43)가 결과 20536f6(08:13)보다 먼저 커밋됐다. 본 실험 시드 0만 파일럿과 겹친다. 사후 추가: 랜덤 로비 라인 종류 경합 분석, 재현되지 않은 파일럿 결과(리롤 뭉치, 라인 종류 경합).")

    # 12. 밸런스 검증 -----------------------------------------------------
    s = d.new("밸런스 검증(v3): 조건마다 최적 라인이 바뀌고, 결과는 k에 둔감하다", "2 · 환경 — 검증")
    table(s, MX, TOP, 7.45, [2.1, 3.3, 1.5], [
        ["기준 (봇끼리 2000판)", "결과", "판정"],
        ["라인 봇 평균 등수 ∈ [4, 5]", "리롤 4.40 · 4코 4.18 · 빠른고밸류 4.04 · 고밸류 6.08", "고밸류봇만 미달"],
        ["조건별 최적 라인 (9조건)", "리롤 2 · 4코 3 · 고밸류 라인 4 조건", "통과"],
        ["경합 조건", "붐비는 라인을 피한 라인이 최적", "통과"],
        ["탈락 라운드 중앙값", "8등 5-2 · 4등 6-3 · 우승 7-1 (실제 5-1 · 6-1 · 6-5)", "1–3라운드 늦음"],
        ["전투 승률 vs 이론값", "파워 비율 구간별 차이 ≤ 0.003", "일치"],
        ["k ∈ {2, 3, 4}", "봇 평균 등수 변화 ≤ 0.17", "둔감"],
    ], size=14, row_h=0.6)
    bar_chart(s, 8.2, TOP - 0.05, 4.6, 3.9, ["리롤봇", "4코봇", "고밸류봇", "빠른\n고밸류봇"],
              [("k = 2", (4.41, 4.14, 6.00, 4.12)), ("k = 3", (4.40, 4.18, 6.08, 4.04)), ("k = 4", (4.31, 4.17, 6.17, 4.09))],
              [RGBColor(0xA9, 0xC4, 0xEB), DQN_C, INK], font_size=11, val_axis=(0, 7), title="봇 평균 등수 (k 민감도)", gap=50)
    text(s, MX, 5.95, CW, 0.9, [
        ("-", "고밸류봇 미달 원인은 봇 규칙으로 보인다: 스테이지 2 강제 연패(빼면 6.00 → 5.28, 여전히 기준 밖, 슬라이드 29)와 L9 전 리롤 안 함(검증 안 함). 규칙은 바꾸지 않고 미달을 기록했다. 어느 로비에서나 약 6등인 고정 하위 자리다."),
        ("-", "상수를 봇 기준으로 맞췄으므로 고정 라인 봇 대비 우위는 일부 설계로 보장된다(순환성) → 적응형 봇 기준선으로 확인(슬라이드 20)."),
    ], size=13, color=MUTED, margin=0, space_after=3)

    # 13. State · Action --------------------------------------------------
    s = d.new("관측 115차원 · 행동 96개 + phase 마스크 — 행동이 실제로 하는 일", "3 · MDP — state와 action")
    card(s, MX, TOP, 4.75, 5.35, "State (115차원, 전처리·스케일 정규화)", [
        ("-", "스테이지·라운드, phase one-hot"),
        ("-", "체력, 골드, 레벨, XP, 연승·연패 수"),
        ("-", "주력 라인 one-hot(6), 라인별 진행도, 보드 파워, 캐리·전열 별 수준"),
        ("-", "재료 3종, 완성템 6종, 보유 증강 15종(값 = 등급 배율)"),
        ("-", "제시된 증강 3개 + 등급, 남은 무료 리롤"),
        ("-", "다른 7명 체력(정렬), 생존자 수, **라인별 경합 수**"),
        ("-", "없는 것: 상대 보드 파워·골드·레벨, 풀 잔량, 라운드 종류 one-hot(한계)"),
    ], size=15)
    x1 = MX + 5.05
    rw = CW - 5.05
    text(s, x1, TOP, rw, 0.4, "라운드 결정 = 4가지 선택의 곱", size=17, bold=True, margin=0)
    parts = [("레벨업", "2", "안 함 /\n다음 레벨까지"), ("리롤 기준", "4", "안 함·50 초과분·\n20까지·0까지"),
             ("라인 × 캐리", "6", "리롤·4코·고밸류\n× AD·AP"), ("보드 운용", "2", "전력 / 연패")]
    pw, pg = 1.27, 0.33
    for i, (nm, n, sub) in enumerate(parts):
        x0 = x1 + i * (pw + pg)
        label_box(s, x0, TOP + 0.45, pw, 0.85, f"{nm}\n×{n}", INK2, size=14)
        text(s, x0 - 0.15, TOP + 1.35, pw + 0.3, 0.6, sub, size=12, color=MUTED, align=PP_ALIGN.CENTER, margin=0,
             space_after=0, line_spacing=1.0)
        if i < 3:
            text(s, x0 + pw, TOP + 0.6, pg, 0.5, "×", size=22, bold=True, color=GOLD, align=PP_ALIGN.CENTER, margin=0)
    text(s, x1 + 4 * (pw + pg) - 0.15, TOP + 0.6, 0.95, 0.55, "= 96", size=22, bold=True, color=GOLD, margin=0)
    text(s, x1, TOP + 1.98, rw, 0.55, "다른 phase: 증강 선택(2-1 · 3-2 · 4-2, 제시 3개) · 아이템 조합(재료 2개 이상, 완성 6종 + 보류) · "
         "회전초밥(x-4, 재료 3종). 무효 행동은 마스크.", size=12, color=MUTED, margin=0)
    box(s, x1, TOP + 2.6, rw, 2.75, fill=PANEL)
    text(s, x1 + 0.15, TOP + 2.66, rw - 0.3, 0.35, "라운드 결정이 실제로 하는 일 (나머지는 자동)", size=15, bold=True,
         color=GOLD, margin=0)
    text(s, x1 + 0.15, TOP + 3.04, rw - 0.3, 2.3, [
        ("-", "**라인 × 캐리** = 자동 구매 대상·캐리 2명 지정"),
        ("-", "**벤치 없음**: 기물 종류가 레벨을 넘으면 약한 비타깃부터 자동 판매"),
        ("-", "**아이템은 매 전투 자동 재배정** (피벗 손실 없음)"),
        ("-", "**연패 운영** = 그 라운드 보드 파워 ×0.5 (분석은 PvP만 집계)"),
    ], size=16, space_after=6, margin=0)
    notes(s, "라인×캐리: 목표 사본 미만인 라인 타깃은 보드가 덜 찼으면 가장 비싼 새 기물 순으로 자동 구매한다. 벤치가 없어 라인을 바꾸면 이전 라인 기물이 팔린다. 아이템은 매 전투 자동 재배정되고 라인 라벨이 그 라운드 전투 파워를 바로 정한다. 연패 운영은 PvE에도 적용되지만 손해만 있어 분석은 PvP 라운드만 센다.")

    # 14. Reward ----------------------------------------------------------
    s = d.new("보상: 랭커식 비대칭 — 7·8등의 손실을 1등의 이득만큼 크게 잡는다", "3 · MDP — reward")
    bar_chart(s, MX, TOP - 0.05, 6.6, 3.55, ["1등", "2등", "3등", "4등", "5등", "6등", "7등", "8등"],
              [("랭커식 비대칭 (기본)", (1.0, 0.7, 0.45, 0.2, -0.35, -0.65, -1.0, -1.4)),
               ("대칭 LP (비교)", (1.0, 0.71, 0.43, 0.14, -0.14, -0.43, -0.71, -1.0))],
              [INK, RGBColor(0xA9, 0xC4, 0xEB)], font_size=11, number_format='+0.0#;-0.0#', val_axis=(-1.6, 1.4),
              gap=40, label_series=[0])
    table(s, MX, 5.05, 6.6, [2.0] + [1] * 8, [
        ["순위", "1", "2", "3", "4", "5", "6", "7", "8"],
        ["랭커식", "+1.0", "+0.7", "+0.45", "+0.2", "−0.35", "−0.65", "−1.0", "−1.4"],
        ["대칭 LP", "+1.0", "+0.71", "+0.43", "+0.14", "−0.14", "−0.43", "−0.71", "−1.0"],
    ], size=13, row_h=0.4, col_align=[None] + [PP_ALIGN.CENTER] * 8)
    text(s, 7.45, TOP, 5.33, 5.3, [
        ("h", "왜 이 모양인가"),
        ("-", "실제 랭크 LP: 5–8등 손실이 1–4등 이득보다 크고 8등은 더 잃는다"),
        ("-", "랭커 목표 = 순방, 고점 판 1등, 7·8등 회피"),
        ("h", "왜 중간 보상이 없나"),
        ("-", "체력 패널티는 연패 운영 학습을 막는다 → 게임 끝 순위 보상만"),
        ("-", "γ = 0.995: 50스텝 뒤 할인 0.78 → 초반 결정까지 신호 도달"),
        ("h", "검증할 예상 (RQ3)"),
        ("-", "하위권 손실이 크면 7·8등 회피·연패 운영이 늘 것이다"),
        ("-", "비교군: 대칭 LP, ranker_centered(랭커식 − 평균 −0.13)"),
    ], size=15, space_after=6, margin=0)
    notes(s, "ranker_centered는 '평균 이동'과 '손실 모양' 효과를 분리하기 위한 비교군이다. 실제 랭크 LP 구조는 1–4등에서 얻는 점수보다 5–8등에서 잃는 점수가 크고, 1등의 이득과 7등의 손실 폭이 비슷하며 8등은 더 잃는다.")

    # 15. 알고리즘 ---------------------------------------------------------
    s = d.new("DQN(Double, 마스크)과 PPO(마스크, GAE)를 PyTorch로 직접 구현했다", "4 · 알고리즘과 하이퍼파라미터")
    cw = (CW - 0.3) / 2
    card(s, MX, TOP, cw, 2.15, "Double DQN", [
        ("-", "타깃 y = r + γ Q_target(s′, argmax_{a∈valid(s′)} Q_online(s′, a))"),
        ("-", "경험 재생, 타깃 네트워크, ε-greedy (1.0 → 0.05)"),
        ("-", "무효 행동 Q = −∞ — 탐험·greedy·타깃 계산 모두"),
    ], size=14)
    card(s, MX + cw + 0.3, TOP, cw, 2.15, "PPO (actor-critic)", [
        ("-", "clipped objective (ε = 0.2), GAE, 엔트로피 보너스"),
        ("-", "무효 행동 로짓 = −1e9, **마스크를 롤아웃에 저장**해 같은 마스크로 log π 재계산"),
        ("-", "공유 트렁크 + policy/value 헤드 (확장: 출력 분리 PPO-MF, 슬라이드 28)"),
    ], size=14)
    table(s, MX, TOP + 2.3, CW, [2.2, 3.3, 3.8], [
        ["하이퍼파라미터", "DQN", "PPO"],
        ["네트워크 · γ", "MLP 256×256 · 0.995", "MLP 256×256 (공유) · 0.995"],
        ["학습률 (기본)", "1e-4", "3e-4"],
        ["탐험", "ε 감소 구간 = 전체 스텝의 30%", "엔트로피 계수 0.01"],
        ["배치", "버퍼 200k, 배치 256, 전이 16개마다 업데이트 (train.py 기본값)", "env당 256스텝, 4 epoch, 미니배치 512, GAE λ 0.95"],
        ["업데이트 수 (4M 스텝)", "약 250k회 × 배치 256", "약 31k회 × 미니배치 512 (1,953 iter × 16)"],
        ["안정화", "타깃 복사 2,000 업데이트마다, grad clip 10", "value 계수 0.5, grad clip 0.5, advantage 정규화"],
        ["공통", "4M 스텝, 병렬 로비 8개, GPU(RTX 4060), 평가는 greedy", "4M 스텝, 병렬 로비 8개, GPU(RTX 4060), 평가는 greedy"],
    ], size=13, row_h=0.38)

    # 16. 실험 셋업 ---------------------------------------------------------
    s = d.new("실험 셋업: 41개 run + 확장 5개, 4M 스텝, 같은 1000판 평가", "5 · 실험 셋업")
    table(s, MX, TOP, 7.1, [1.3, 4.5, 0.8], [
        ["그룹", "내용 (×시드 수)", "run"],
        ["main", "DQN · PPO 랭커식 보상 ×5", "10"],
        ["reward", "DQN 대칭 LP ×5", "5"],
        ["lobby-gen", "DQN 랜덤 로비 학습 ×3", "3"],
        ["hp-min", "PPO 엔트로피 0.03 · 0.05 ×3, DQN ε 감소 0.1 ×3", "9"],
        ["hp-extra", "PPO lr 1e-4 · 1e-3 ×3, DQN lr 3e-4 ×3, DQN ranker_centered ×5", "14"],
        ["ppo-mf (확장)", "행동 출력 분리 PPO 랭커식 ×5 (외부 검토 후)", "5"],
        ["합계", "본 실험 41 (모두 1회 시도로 성공) + 확장 5", "**46**"],
    ], size=14, row_h=0.5, col_align=[None, None, PP_ALIGN.CENTER])
    card(s, 7.95, TOP, 4.83, 5.35, "평가 지표와 방법", [
        ("-", "**평균 등수** (1 = 최고, 로비 평균 4.5)"),
        ("-", "**4등 이내**(순방) · **1등** · **7·8등** 비율 — 랭커 목표와 1:1 대응"),
        ("-", "기본 로비 1000판(4M 최종 모델, greedy): 평가 seed 12345–13344 공유, 학습 판 seed ≥ 10⁶로 분리"),
        ("-", "에이전트 CI = 시드 단위, 봇 CI = 판 단위"),
        ("-", "비교는 **검정**으로: 같은 판 짝지은 비교, Welch t, Holm 보정 (슬라이드 17)"),
        ("-", "행동 분석: 결정 로그 + 같은 판 재실행(결정 시점 경합·제시 증강), 관측 개입"),
    ], size=14)
    text(s, MX, 5.65, 7.1, 1.2, "기준선: 규칙 봇·적응형 봇 2종을 에이전트 자리에 넣은 같은 1000판. "
         "로비 변형: 리롤봇만 / 4코봇만 / 빠른고밸류봇만 / 랜덤.", size=13, color=MUTED, margin=0)

    # 17. 통계 방법 ---------------------------------------------------------
    s = d.new("통계 방법: CI 겹침이 아니라 검정으로 판단한다", "5 · 실험 셋업 — 통계")
    cw = (CW - 0.3) / 2
    ch2 = 2.2
    card(s, MX, TOP - 0.05, cw, ch2, "시드 CI와 판 CI", [
        ("-", "에이전트: 시드별 1000판 평균 → 시드 간 t-CI (시드 5개 t = 2.78, 3개 t = 4.30)"),
        ("-", "봇: run이 1개라 판 단위 CI. 판 단위는 시드 간 분산을 빼므로 더 좁다(DQN 시드 ±0.240 vs 판 합산 ±0.052)"),
    ], size=13)
    card(s, MX + cw + 0.3, TOP - 0.05, cw, ch2, "같은 판 짝지은 비교 (정책 vs 봇)", [
        ("-", "모든 정책이 같은 1000판을 같은 자리에서 치른다 → 판별 등수 차이 → 시드별 평균 → 시드 간 t"),
        ("-", "예: DQN − 빠른고밸류봇 −0.48 ± 0.24등, p = 0.005, 5/5 시드가 판 단위로 0 미만"),
    ], size=13)
    card(s, MX, TOP + 2.3, cw, ch2, "Welch t (두 학습 조건)", [
        ("-", "시드 평균끼리, 분산이 달라도 된다. 차이 ± 95% CI, p, Cohen's d를 함께 적는다"),
        ("-", "예: DQN − PPO −0.41 ± 0.62등, p = 0.15, d = −1.07 → 검출되지 않음"),
    ], size=13)
    card(s, MX + cw + 0.3, TOP + 2.3, cw, ch2, "다중 비교: Holm 보정", [
        ("-", "성능 비교 24개를 한 가족으로 보정: 보정 전 p < 0.05 **8개 → 보정 후 4개**"),
        ("-", "행동 분석(증강·재료·경합·연패)과 사후 기준선은 가족 밖 탐색 분석으로 따로 표시"),
    ], size=13)
    box(s, MX, TOP + 4.65, CW, 0.75, fill=INK)
    text(s, MX + 0.2, TOP + 4.67, CW - 0.4, 0.7,
         "p ≥ 0.05는 '효과 없음'이 아니라 **'이 시드 수로는 검출되지 않음'**. 'CI 겹침 = 차이 없음' 규칙은 버렸다.",
         size=14, color=WHITE, accent=GOLD, anchor=MSO_ANCHOR.MIDDLE, margin=0)

    # ---- 결과 슬라이드 공통: 그림 + 핵심 수치 + 해석
    def result(title, tag, fig, nums, interp, fig_h=3.1, wide=True, side_w=5.0, note=None, size=14, caption=None, nums_h=2.25):
        s = d.new(title, tag)
        if wide:
            _, (px, py, pw_, ph) = picture(s, FIG / fig, MX, TOP - 0.05, CW, fig_h)
            y = py + ph + 0.08
            if caption:
                text(s, MX, y, CW, 0.26, caption, size=11, color=MUTED, align=PP_ALIGN.CENTER, margin=0)
                y += 0.3
            nw = 5.35
            box(s, MX, y, nw, SH - 0.45 - y, fill=PANEL)
            text(s, MX + 0.15, y + 0.06, nw - 0.3, 0.32, "핵심 수치", size=15, bold=True, color=GOLD, margin=0)
            text(s, MX + 0.15, y + 0.4, nw - 0.3, SH - 0.9 - y, nums, size=size, space_after=2, margin=0)
            text(s, MX + nw + 0.25, y + 0.06, CW - nw - 0.25, 0.32, "해석", size=15, bold=True, color=GOLD, margin=0)
            text(s, MX + nw + 0.25, y + 0.4, CW - nw - 0.25, SH - 0.9 - y, interp, size=size, space_after=3, margin=0)
        else:
            fw = CW - side_w - 0.3
            _, (px, py, pw_, ph) = picture(s, FIG / fig, MX, TOP - 0.05, fw, SH - 0.65 - TOP - (0.3 if caption else 0),
                                           align="left")
            if caption:
                text(s, MX, py + ph + 0.05, fw, 0.26, caption, size=11, color=MUTED, margin=0)
            x0 = MX + fw + 0.3
            box(s, x0, TOP - 0.05, side_w, nums_h, fill=PANEL)
            text(s, x0 + 0.15, TOP + 0.03, side_w - 0.3, 0.35, "핵심 수치", size=15, bold=True, color=GOLD, margin=0)
            text(s, x0 + 0.15, TOP + 0.4, side_w - 0.3, nums_h - 0.5, nums, size=size, space_after=3, margin=0)
            text(s, x0, TOP + nums_h + 0.1, side_w, 0.35, "해석", size=15, bold=True, color=GOLD, margin=0)
            text(s, x0, TOP + nums_h + 0.47, side_w, SH - 0.6 - TOP - nums_h - 0.47, interp, size=size, space_after=4, margin=0)
        if note:
            notes(s, note)
        return s

    # 18. 학습 곡선
    result("학습 곡선: DQN은 4M 스텝에도 개선 중, PPO는 2M 이후 평탄", "6 · 결과 — 학습 곡선",
           "fig_learning_curves.png",
           [("-", "DQN 4M: **3.46 ± 0.29**등 (3.6M 3.70 → 4.0M 3.46)"),
            ("-", "PPO 4M: 3.90 ± 0.77등"),
            ("-", "체크포인트마다 **앞 200판**(seed 12345–12544), 시드 5개")],
           [("-", "DQN은 끝까지 개선 중 → 학습량을 늘릴 여지(한계)"),
            ("-", "PPO는 2M 이후 3.9–4.3등에서 평탄, 시드별 4M은 3.30–4.89등(슬라이드 27)"),
            ("-", "3.46은 앞 200판, 본 평가 3.551은 1000판 — 같은 모델, 표본 차이(0.09등)"),
            ], wide=False, side_w=4.3, nums_h=2.0, size=15,
           note="3.46과 본 평가 3.551은 같은 모델의 다른 평가다. 학습 곡선은 앞 200판, 본 평가는 1000판이고, 차이(0.09등)는 판 표본 차이다. 표의 수치는 1000판 값을 쓴다. "
                "PPO는 2M 이후 3.9–4.3등 사이에서 거의 평탄하다. 시드별 4M 체크포인트는 3.30–4.89등으로 넓게 퍼진다(슬라이드 27).")

    # 19. 에이전트 vs 봇
    result("DQN은 최강 봇보다 평균 등수가 좋다(v1) — 1등 비율은 그 봇의 절반", "6 · 결과 — 알고리즘·봇 비교 (RQ2)",
           "fig_main_bars.png",
           [("-", "DQN **3.551 ± 0.240** · 순방 71.5% · 1등 12.2% · 7·8등 8.9%"),
            ("-", "PPO 3.962 ± 0.631 · PPO-MF 4.104 ± 0.571"),
            ("-", "빠른고밸류봇 4.027 ± 0.155 · 1등 **23.5%** · 7·8등 24.1%"),
            ("-", "적응형 봇 4.198(rv2 규칙) · 4.516(과제 규칙)")],
           [("-", "DQN − 빠른고밸류봇 **−0.48 ± 0.24등, p = 0.005**, 5/5 시드 (Holm 후 p = 0.11)"),
            ("-", "DQN − PPO −0.41 ± 0.62등(p = 0.15) → **검출되지 않음**, PPO는 시드 분산이 큼(3.28–4.67)"),
            ("-", "'봇보다 낫다'는 평균 등수·순방·7·8등 기준에만 쓴다")],
           fig_h=3.2, size=14,
           note="DQN − 빠른고밸류봇(같은 판 짝지은 비교) −0.48 ± 0.24등, p = 0.005, 5/5 시드가 0 미만. 24개 비교 Holm 보정 후 p = 0.11(4코·리롤·고밸류봇과의 차이는 보정 후에도 유의). "
                "DQN은 '꾸준한 순방형', 봇은 '고점·저점형'. DQN − PPO −0.41 ± 0.62등(Welch p = 0.15)은 이 시드 수로는 검출되지 않음. "
                "최강 봇의 강함은 지배 증강 패배의 미학(피하면 +0.73등)과 이 환경 특유의 4-5 L9 전략(표준 곡선이면 +1.39등)에 기댄다(summary.md §13).")

    # 20. 적응형 봇 기준선
    s = d.new("손으로 짠 적응형 봇도 DQN에 진다(v1) — 순환성 비판에 대한 확인",
              "6 · 결과 — 적응형 봇 기준선")
    bar_chart(s, MX, TOP - 0.05, 6.2, 4.3,
              ["리롤봇", "적응형(과제)", "적응형(rv2)", "4코봇", "빠른고밸류봇", "DQN (시드 5)"],
              [("평균 등수", (4.669, 4.516, 4.198, 4.182, 4.027, 3.551))],
              [DQN_C], horizontal=True, legend=False, font_size=12, number_format='0.000', val_axis=(1, 5),
              title="평균 등수 (같은 1000판, 낮을수록 좋음)", gap=45)
    text(s, MX, 5.85, 6.2, 1.0, "봇은 판 단위 CI ±0.12–0.16, DQN은 시드 단위 ±0.240. 적응형 봇 = 매 결정 라인을 다시 고르는 규칙 봇(주: rv2 규칙).",
         size=12, color=MUTED, margin=0)
    x0 = MX + 6.5
    rw = CW - 6.5
    text(s, x0, TOP - 0.05, rw, 5.35, [
        ("h", "결과 (적응형 − DQN, 같은 판 짝지은 차이)"),
        ("-", "rv2 규칙 **+0.647 ± 0.240등**, 과제 규칙 +0.965 ± 0.240등"),
        ("-", "둘 다 **5/5 시드**에서 DQN이 판 단위로 뚜렷이 좋다"),
        ("-", "단순 적응 규칙은 4코봇 수준, 최강 고정 봇도 못 넘는다"),
        ("h", "적응형 봇 규칙"),
        ("-", "**rv2 규칙(주 기준선)**: 리롤 도우미 보유 → 리롤, 그 외 4코"),
        ("-", "**과제 규칙**: + 리롤 뭉치 → 리롤, 이자 확장·큰 그림 → 고밸류"),
        ("h", "한계"),
        ("-", "라인 적응과 운영의 기여를 나누지 못한다(운영은 봇 규칙 차용)"),
        ("-", "결과를 본 뒤 더 강한 규칙을 주 기준선으로 골랐다(보수적), Holm 가족 밖"),
    ], size=14, space_after=4, margin=0)
    notes(s, "왜 필요한가: 환경 상수를 '조건마다 최적 라인이 갈리도록' 봇 기준으로 맞췄다 → 라인을 못 바꾸는 고정 봇을 이기는 것은 일부 설계로 보장된다. "
             "그래서 순환성 비판에 답하려고 라인을 매번 다시 고르는 적응형 봇을 추가했다. "
             "캐리 = 재료 차 ≥ 2면 많은 쪽, 아니면 덜 붐비는 쪽. 레벨·리롤·연패는 라인 봇 규칙. "
             "운영(레벨·리롤·연패)은 봇 규칙을 빌려 와 '라인 적응'과 '운영'의 기여를 나누지 못한다.")

    # 21. 연구 질문 판정 표
    s = d.new("RQ1 판정: DQN은 부분적으로 적응했고, PPO는 적응하지 않았다(greedy 기준)", "6 · 결과 — RQ1 판정")
    table(s, MX, TOP - 0.1, CW, [3.0, 5.6, 2.9], [
        ["근거", "DQN (시드 5)", "PPO (시드 5, greedy)"],
        ["증강 → 라인: 도우미 획득 전후 이중차분", "**+9.7 ± 6.1%p** (4/4 양수) · 획득 전 초과분 +3.5 ± 3.8%p (선택 편향 일부)", "+4.3 ± 9.7%p, 검출되지 않음"],
        ["증강 → 라인: 관측 개입 (도우미 칸)", "**+8.6 ± 5.9%p** (5/5) · 대조 칸(목돈) −4.5%p", "+3.1 ± 10.1%p, 검출되지 않음"],
        ["아이템 → 캐리 (무작위 재료)", "**+28.2 ± 8.2%p** (5/5) · 개입 직접 효과 +7.2 ± 3.6%p", "시드마다 한쪽 고정 (0%p)"],
        ["경합 → 캐리 유형 (5-1, 층화)", "**+29.1 ± 10.6%p** (5/5, 층화 전 +41.4) · 개입으로는 확인 안 됨", "시드마다 한쪽 고정"],
        ["경합 → 라인 종류 (랜덤 로비)", "검출되지 않음 (−0.3 ± 0.9%p / 경쟁자 1명, 부록 A1)", "검출되지 않음"],
        ["위험 관리 (PvP 연패 운영)", "약한 판에서 +0.04라운드 (5/5) · 등급 합별 1등·7·8등 차이 검출되지 않음, 연패는 오히려 고등급 판에서 많음(p = 0.044, 보정 전)", "PvP 연패 운영 안 씀"],
    ], size=13, row_h=0.62, highlight={1: HL, 3: HL, 4: HL})
    text(s, MX, 5.95, CW, 0.95, [
        ("-", "리롤 도우미 효과는 **4/5 시드**: s1은 600번 중 **2번(0.3%)**만 골라 시드 CI에서 제외(결과를 본 뒤 정한 규칙)"),
        ("-", "PPO 판정은 greedy 기준이고, 확률적 정책도 한 라인에 몰려 있다(슬라이드 27)"),
    ], size=13, color=MUTED, margin=0, space_after=3)
    notes(s, "리롤 도우미 효과는 4/5 시드다. s1은 600번 제시받아 2번(0.3%)만 골라 시드 CI에서 뺐다(획득 20판 미만 제외 규칙은 결과를 본 뒤 정함). 저장한 '최고 DQN'(s1)이 바로 이 시드다. "
             "PPO 판정은 greedy(argmax) 기준이다. 확률적 정책도 라인 엔트로피 0.44 ± 0.27 nats(최대 1.79)로 한 라인에 몰려 있다(슬라이드 27). "
             "도우미 획득 전후 이중차분은 시드 4개 모두 양수, 획득 전 초과분도 4/4 양수 → 주로 증강 → 라인이지만 선택 편향이 일부 섞인다. "
             "개입의 형식이 같은 대조 칸(목돈)은 반대 방향 −4.5%p. 재료 교환 개입의 직접 효과는 +7.2 ± 3.6%p로 관찰 연관(+28.2)보다 훨씬 작다. "
             "경합 → 캐리 유형은 층화 전 +41.4, 5/5 시드, 모든 층 양수. 증강 등급 합별 1등·7·8등 차이는 검출되지 않음.")

    # 22. 결정 시점 조건부
    result("DQN은 리롤 도우미를 얻은 뒤 리롤 라인으로 더 옮기는 경향 (4/5 시드)",
           "6 · 결과 — 증강·아이템 조건부 행동",
           "fig_decision_time_conditioning.png",
           [("-", "획득 전 71.9% (미획득 68.3%) → 획득 후 **87.2%** (74.0%)"),
            ("-", "이중차분 **+9.7 ± 6.1%p** (p = 0.015), 시드별 +4.7 / +9.1 / +11.2 / +13.7"),
            ("-", "획득 전 초과분 +3.5 ± 3.8%p, 4/4 양수 (+0.9 / +2.2 / +5.0 / +6.1)")],
           [("-", "획득 뒤 변화가 획득 전 경향보다 크다 → **주로 증강 → 라인** (선택 편향 일부, 역인과 배제 아님)"),
            ("-", "관측 개입이 같은 방향의 직접 근거(슬라이드 23)"),
            ("-", "리롤 뭉치 +0.9 ± 4.2%p는 검출되지 않음 — 4코가 최적이라 실패가 아니다(4코봇 4.05 vs 리롤봇 4.65)")],
           fig_h=3.1, size=13,
           note="획득 전에도 리롤로 기운 판이 섞여 있어(선택 편향) '역인과가 없다'고는 말하지 않는다. 리롤 뭉치 +0.9 ± 4.2%p(검출되지 않음)는 실패가 아니다: 이 환경에서는 리롤 뭉치가 있어도 4코가 최적(강제 평가 4코봇 4.05 vs 리롤봇 4.65)이고, 무료 리롤은 한 라운드에 다 쓰인다.",
           caption="왼쪽 두 패널: 라운드별 점은 시드 평균 ± 95% CI — 시드 4개라 구간이 넓다. 오른쪽: 결정 시점 재료 균형별 AP 캐리 선택.")

    # 23. 개입 실험
    result("개입 실험: DQN은 리롤 도우미·재료 칸에 반응한다 — 경합 칸은 확인 안 됨",
           "6 · 결과 — 관측 개입 실험",
           "fig_intervention.png",
           [("-", "리롤 도우미 칸 켜기 → 리롤 라인: DQN **+8.6 ± 5.9%p** (5/5) · PPO +3.1 ± 10.1%p"),
            ("-", "재료 AD↔AP 교환 → 많아진 쪽 캐리: DQN **+7.2 ± 3.6%p** (5/5) · PPO +0.1"),
            ("-", "경합 +2명: DQN 라인이 바뀐 상태 23.6% = 대조(목돈 칸) 23.6%")],
           [("-", "방법: 관측의 **한 칸만** 바꿔 다시 계산하는 **관측 민감도 실험**(환경 수준 반사실 아님)"),
            ("-", "DQN은 두 칸을 기대 방향으로 쓴다. 대조 칸은 반대 방향(−4.5%p)"),
            ("-", "경합 칸은 무관한 입력과 구별되지 않아 근거로 쓰지 않는다")],
           fig_h=3.3, size=14,
           note="방법: 정책 10개가 직접 둔 500판의 2단계 이후 라운드 상태에서 관측의 한 칸만 바꾸고 같은 마스크로 다시 계산. 환경 상태는 그대로 → 관측 민감도 실험(환경 수준 반사실 아님, 분포 밖 입력 가능). "
                "재료 직접 효과(+7%p)는 관찰 연관(+28%p)보다 훨씬 작다 → 대부분 경로 의존. PPO는 greedy 선택이 거의 바뀌지 않는다.")

    # 24. 아이템·경합
    result("DQN은 재료로 층화해도 덜 붐비는 AD/AP 캐리를 고른다", "6 · 결과 — 아이템·경합",
           "fig_contention.png",
           [("-", "무작위 재료(첫 회전초밥 전)가 AP 쪽이면 AP 캐리 **+28.2 ± 8.2%p** (5/5)"),
            ("-", "5-1 경합 효과: 층화 전 +41.4 ± 12.1%p → 재료 부호로 층화 후 **+29.1 ± 10.6%p** (p = 0.002, 5/5, 모든 층 양수)"),
            ("-", "규칙 봇은 층화 후 −0.7 ~ +1.3%p")],
           [("-", "재료 교란을 층화하면 효과가 줄지만 남는다"),
            ("-", "왼쪽 패널의 '고른 라인 경합 < 평균'은 고정 봇도 같아 근거에서 뺐다"),
            ("-", "관측 개입으로는 경합 직접 효과가 확인되지 않음 → 상관 수준의 근거")],
           fig_h=3.3, size=14,
           note="회전초밥은 공유되고 봇은 재료가 많은 쪽 캐리를 고른다 → AP 쪽이 붐비면 에이전트에 AD 재료가 남는 교란. 층화하면 효과가 줄지만 남는다. 2-1 이후 전체 +55%p는 역인과 포함이라 근거로 쓰지 않는다. "
                "왼쪽 패널 '고른 라인 경합 < 다른 라인 평균'은 고정 봇도 같은 모양이라 적응 근거에서 뺐다.")

    # 25. 보상 비교
    result("보상 모양에 따른 차이는 시드 5개로 검출되지 않았다", "6 · 결과 — 보상 비교 (RQ3)",
           "fig_reward_ablation.png",
           [("-", "랭커식 **3.551 ± 0.240** · 1등 12.2% · 7·8등 8.9% · PvP 연패 29.6%"),
            ("-", "대칭 LP 3.416 ± 0.192 · 14.5% · 7.3% · 27.6%"),
            ("-", "ranker_centered 3.516 ± 0.355 · 13.0% · 7.4% · 25.4%")],
           [("-", "대칭 − 랭커식: 평균 등수 −0.13 ± 0.26등(p = 0.26), 7·8등 −1.7 ± 3.7%p(p = 0.31) → **검출되지 않음**"),
            ("-", "예상(비대칭 → 7·8등↓·연패↑)은 지지되지 않았다"),
            ("-", "연패 운영은 **PvP 라운드 기준** 29.6 ± 7.9%(판당 0.41라운드); 약한 판에서 +0.044 ± 0.023라운드(5/5), 방향은 맞지만 작다")],
           fig_h=3.3, size=14,
           note="이보다 작은 효과는 판별할 수 없다. 연패 운영은 PvP 라운드 기준: DQN 판의 29.6 ± 7.9%, 판당 0.41라운드(이전의 '73%'는 효과 없는 PvE 선택까지 센 값). "
                "위험 관리: 초반 파워 하위 판에서 PvP 연패를 조금 더 쓴다(+0.044 ± 0.023라운드, 5/5 시드).")

    # 26. 하이퍼파라미터
    s = d.new("DQN 학습률만 성능을 바꿨다 — 나머지 설정의 차이는 검출되지 않았다", "6 · 결과 — 하이퍼파라미터")
    _, (px, py, pw_, ph) = picture(s, FIG / "fig_hparams.png", MX, TOP - 0.05, CW, 2.7)
    y = py + ph + 0.15
    table(s, MX, y, 8.4, [2.4, 0.75, 2.4, 2.85], [
        ["설정 (굵게 = 기본값)", "시드", "평균 등수", "기본값 대비 (Welch)"],
        ["DQN ε 감소 **0.3** / 0.1", "5 / 3", "3.551 / 3.484", "−0.07 ± 0.37, p = 0.66"],
        ["DQN lr **1e-4** / 3e-4", "5 / 3", "3.551 / 4.027", "**+0.48 ± 0.27, p = 0.005**"],
        ["PPO ent **0.01** / 0.03 / 0.05", "5/3/3", "3.962 / 4.180 / 3.941", "p = 0.69 / 0.94"],
        ["PPO lr 1e-4 / **3e-4** / 1e-3", "3/5/3", "4.561 / 3.962 / 3.851", "p = 0.29 / 0.76"],
    ], size=13, row_h=0.44, col_align=[None, PP_ALIGN.CENTER, None, None])
    text(s, MX + 8.65, y, CW - 8.65, SH - 0.45 - y, [
        ("-", "DQN lr 3e-4: 0.48등 나쁨(Holm 후 0.11), 1등 12.2% → 5.4%(p = 0.001, **Holm 후 0.028**)"),
        ("-", "PPO는 시드 3개·큰 분산이라 차이 CI ±0.6–1.6등"),
    ], size=14, space_after=5, margin=0)
    notes(s, "이전 판의 '뚜렷하지 않다'는 CI 겹침 규칙의 오류였다(그 규칙이 DQN 학습률 효과를 놓쳤다).")

    # 27. PPO 붕괴
    result("PPO 붕괴: 17개 run 모두 greedy 기준 한 라인 — 확률적 정책도 한 라인에 몰린다", "6 · 결과 — PPO 붕괴",
           "fig_ppo_entropy.png",
           [("-", "PPO 17 run 모두 greedy 1000판의 **96.9% 이상**을 한 라인으로 끝냄"),
            ("-", "확률적 정책(run마다 100판 샘플링) 라인 엔트로피 **0.44 ± 0.27 nats**(최대 1.79), 샘플링해도 최종 라인 99.8%가 같다"),
            ("-", "DQN은 run마다 4–6개 라인, 최다 라인 36–63%")],
           [("-", "**argmax 착시가 아니다**: 엔트로피 계수 0.05면 엔트로피 1.18 nats, 상호정보량 0.32 → 0.26 nats로 늘지 않음 → 상태와 무관한 잡음"),
            ("-", "4코 고정 8개 중 7개 3.28–3.84등, 리롤 고정 9개 4.00–4.67등 → **PPO의 시드 분산 = 어느 국소 최적에 빠졌는가**"),
            ("-", "그림의 PPO-MF(보라)는 다음 슬라이드")],
           fig_h=3.2, size=14,
           note="엔트로피 계수 0.05면 엔트로피가 1.18 nats로 커지지만 상태–라인 상호정보량은 0.32 → 0.26 nats로 늘지 않는다 → 상태와 무관한 잡음(판당 라인 전환 6.7 → 15.2회, 샘플링 등수 4.06 → 4.96). "
                "고정 라인은 시드마다 다르다.")

    # 28. PPO 붕괴 진단 + B1
    s = d.new("붕괴 원인 진단: '단일 softmax' 가설을 실험으로 기각했다", "6 · 결과 — PPO 붕괴 진단 (확장 B1)")
    flow = [("① 구현 결함?", "마스크 엔트로피·GAE done·롤아웃 마스크로 log π 재계산 — 결함 없음(외부 검토 확인)", INK2),
            ("② 가설", "96개 조합을 하나의 softmax로 뽑아 라인 선택에 따로 탐색이 걸리지 않는다", INK2),
            ("③ 실험", "정책 출력만 레벨업·리롤·라인·연패 4개 헤드로 분리(PPO-MF). 나머지 설정 동일, 시드 5", INK2),
            ("④ 판정", "기각 — 분리해도 5/5 붕괴, 라인 분포는 오히려 더 좁다", BAD)]
    fw4, fg = 2.85, 0.27
    for i, (h, b, c) in enumerate(flow):
        x0 = MX + i * (fw4 + fg)
        label_box(s, x0, TOP - 0.05, fw4, 0.5, h, c, size=15)
        box(s, x0, TOP + 0.5, fw4, 1.25, fill=PANEL)
        text(s, x0 + 0.1, TOP + 0.55, fw4 - 0.2, 1.15, b, size=13, margin=0, anchor=MSO_ANCHOR.MIDDLE)
        if i < 3:
            text(s, x0 + fw4, TOP + 0.0, fg, 0.4, "→", size=18, bold=True, color=GOLD, align=PP_ALIGN.CENTER, margin=0)
    table(s, MX, TOP + 1.95, 7.6, [2.6, 1.7, 1.7, 1.6], [
        ["지표 (시드 5)", "PPO", "PPO-MF", "DQN"],
        ["평균 등수", "3.962 ± 0.631", "4.104 ± 0.571", "3.551 ± 0.240"],
        ["greedy 최다 라인", "100% (한 라인)", "100% (모두 리롤)", "44.6 ± 13.4%"],
        ["확률적 라인 엔트로피 (nats)", "0.44 ± 0.27", "**0.11 ± 0.07**", "— (결정적)"],
        ["결합 엔트로피 < 1.0 도달", "0.16–0.26M 스텝", "0.15–0.62M 스텝", "—"],
        ["재료 → 캐리 / 도우미 DiD", "0 / +4.3%p", "0 / 0.0%p", "+28.2 / +9.7%p"],
    ], size=13, row_h=0.5, col_align=[None, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    text(s, MX + 7.9, TOP + 1.95, CW - 7.9, 3.45, [
        ("-", "PPO-MF − PPO **+0.14 ± 0.38등**(p = 0.66): 구별되지 않음"),
        ("-", "DQN보다 +0.55등(짝지은 CI ±0.47; 짝지은 CI는 0을 겨우 제외, Welch p = 0.053, 경계)"),
        ("-", "라인 헤드는 0.2M 스텝 전후에 붕괴(5개 중 4개)"),
        ("-", "**남은 가설(검증 안 함)**: 라인을 바꾸면 이전 기물이 자동 판매되어 탐색 비용이 크다"),
    ], size=14, space_after=4, margin=0)
    notes(s, "라인 헤드는 따로 보너스를 받아도 0.2M 스텝 전후에 붕괴(5개 중 4개). 연패 헤드는 0으로 가 연패 운영 0%. "
             "남은 가설(검증 안 함): 매 라운드 라인을 다시 고르고, 바꾸면 이전 라인 기물이 자동 판매된다 → on-policy 탐색으로 라인을 흔드는 비용이 크다. 시험하려면 라인 결정을 판 초반 한 번으로 묶어야 한다.")

    # 29. 환경 감사: 문제 표 ------------------------------------------------
    s = d.new("실제와 6곳 달라도 순위 비교는 공정하나, 실제 TFT로는 일반화 불가", "7 · 토의 — 환경 감사")
    table(s, MX, TOP - 0.15, CW, [2.05, 3.6, 3.2, 3.3], [
        ["문제", "실제와의 차이 · 크기", "결론에 미치는 영향", "공정성 근거 → 그 한계"],
        ["PvE 몬스터 과강", "스테이지 1 PvE 승률 16–28%, 4-7까지 재료 7.4개(의도의 ~70%)",
         "아이템 압력 약함. 2-1 전 재료 0–1개 31%",
         "PvE 동일 → 공정 / 아이템 경제 일반화 불가"],
        ["패배의 미학 = 지배 증강", "피해 ×0.8이 **모든 패배**에 적용. 선택률 DQN 96 · PPO 94 · PPO-MF 90%",
         "빠른고밸류봇이 피하면 +0.73등(4.03 → 약 4.78)",
         "모두에게 제시 → 공정 / 봇 대비 우위 일부(약 0.2등)와 증강 결론 상당 부분이 이 증강"],
        ["패배 피해 ~70%", "생존 기물 항이 실제의 ~1/3 → 종료 중앙값 7-1(실제 6-5)",
         "연패·위험 관리의 체력 비용이 실제보다 작다(RQ3)",
         "같은 피해식 → 공정 / 체력 압박 일반화 불가"],
        ["초반 2성 부재 · 아이템 기여 0", "덱 밖 기물 1장만 구매 → 4-1에도 2성 0–3%. 스테이지 2 아이템 보유자 78%는 파워 기여 0",
         "스테이지 2 PvP 51%가 승률 35–65%(동전 던지기)",
         "같은 자동 구매 → 공정 / 초반 결정 결론은 일반화 안 함"],
        ["덱 전환 시 보드 붕괴", "라인 라벨을 바꾸면 완성 덱 파워 절반 미만. DQN 판당 0.37회, 71%는 바로 복귀",
         "두 라운드 체력 손실 14.8 vs 8.9. DQN 피벗 통계에 섞임",
         "금지해도 등수 개선 없음(슬라이드 30) → 영향 작음 / '자주 피벗 = 적응'은 과대해석"],
        ["고밸류봇 강제 연패", "스테이지 2 내내(2-7 PvE 포함) 연패 운영 → 거의 항상 6등",
         "규칙을 빼면 −0.72등(6.00 → 5.28)",
         "같은 로비·좌석 → 공정 / 고밸류봇 대비 우위는 과장"],
    ], size=12, row_h=0.62, first_col_bold=True, zebra=True)
    text(s, MX, 6.05, CW, 0.5, "**모두 v1 규칙이라 모든 run에 똑같이 적용됐다. 공정 = 같은 v1 게임 안의 순위 비교이며, 순위 차이가 실제 TFT 운영 실력 차이를 뜻하지는 않는다.** "
         + ("고친 환경(v2.1)에서 다시 학습한 결과는 슬라이드 31–32." if v2_results is not None else "고치려면 재학습이 필요하다(슬라이드 31)."),
         size=12, color=MUTED, margin=0, accent=INK)
    notes(s, "근거: 환경 감사 3건(봇 시뮬레이션 400–1,000판, 결정 로그 집계, 반사실 실험 — 봇 변형 1,500–2,000판, 정책 덮어쓰기 시드당 400판 × 5; 2026-12-09, 학습 없음, 감사 스크립트는 저장소 밖). "
             "표에서 줄인 세부: 패배의 미학 피해 ×0.8(골드 ×0.76, 프리즘 ×0.62), 4코봇이 항상 고르면 −0.23등, 1순위로 고르는 봇은 빠른고밸류봇뿐. "
             "PvE 몬스터: 연패 운영 봇은 PvE도 ×0.5라 더 잃는다. 패배 피해: 약 3라운드 길고 스테이지 6–7 결정이 많다. "
             "초반 2성: 4코·고밸류 라인 기준, 중후반(라인·아이템 → 캐리)은 영향 작음. 덱 전환: 손해는 거의 DQN만 보며(PPO 0.002, 적응형 봇 0.04회) 라벨 변경 시 완성 덱이 보조 기물 항(상한 12)으로 계산된다. "
             "고밸류봇: 로비에 고정된 약한 자리가 하나 있어 봇 순위 해석에 주의. 그 밖에 전열 계수가 중반 이후 1.3에 포화 → 아이템 결론은 AD/AP 축으로만 읽는다.")

    # 30. 환경 감사: 반사실 근거 ---------------------------------------------
    s = d.new("이상해 보이는 행동 대부분은 이 환경에서 합리적이다", "7 · 토의 — 환경 감사")
    text(s, MX, TOP - 0.1, CW, 0.35, "반사실 실험: 행동 하나만 규칙으로 강제하고 같은 판을 다시 둔다 (+ = 나빠짐)",
         size=14, bold=True, margin=0)
    table(s, MX, TOP + 0.3, CW, [3.7, 4.2, 4.3], [
        ["숙련자가 '이상하다'고 볼 행동", "강제한 대안", "결과"],
        ["레벨이 표준보다 1–2 낮다(4-2 L6.1–6.8)", "표준 곡선 강제(2-1 L4 … 4-2 L8 · 5-2 L9)",
         "DQN **+0.63** · PPO **+0.51** · PPO-MF **+0.84**등 (각 5/5 시드 악화)"],
        ["재료를 오래 쥔다(보류율 69–75%)", "즉시 조합 강제", "**+0.14 ~ +0.19**등 (DQN·MF 5/5, PPO 4/5 악화)"],
        ["이자 확장을 거의 안 고른다(1%)", "4코봇이 항상 고름", "**+0.28**등"],
        ["봇이 골드를 80–148 쌓아 둔다", "4코봇 5-1 L9 + 0까지 리롤 / 리롤봇 4-5 L8 · 5-5 L9",
         "4.19 → **4.57** / 4.62 → **5.37**등 (덱 완성·60골드↑일 때만 레벨업: −0.06)"],
        ["연패 운영을 적게 쓴다(DQN 판당 0.41라운드)", "고밸류봇 연패 규칙 제거 / DQN 연패 금지", "−0.72등(스테이지 2 전체 연패는 손해) / −0.04 ± 0.05(검출되지 않음)"],
    ], size=12, row_h=0.5, col_align=[None, None, None])
    cw = (CW - 0.3) / 2
    card(s, MX, 4.95, cw, 1.95, "왜 그런가 (원인은 추정)", [
        ("-", "레벨은 파워에 없고 보조 기물 항은 12에서 막혀, 라인 완성 뒤 골드 가치 ≈ 0"),
        ("-", "단 4코 라인은 L8이 중요(L7 제한 +0.81등)"),
        ("-", "골드 비축이 DQN 우위의 주된 이유라는 근거 없음(최대 개선 0.06등)"),
    ], size=11)
    card(s, MX + cw + 0.3, 4.95, cw, 1.95, "학습 실패 후보 (성적 손실은 검출 안 됨)", [
        ("-", "DQN 라벨 깜빡임(판당 0.37회): 파워 30% 이상 떨어지는 전환 금지 +0.21 ± 0.32등"),
        ("-", "4코 라인인데 5-1에 L7 이하 · 덱 미완성: DQN 17%(직접 검증 안 함)"),
    ], size=12, title_color=MUTED)
    notes(s, "원인은 추정이다. 레벨업 직후 빈 칸 결함도 강제 곡선의 손해에 섞였을 수 있다. 시험한 소비 규칙 중 최대 개선이 0.06등이라 골드 비축이 DQN 우위의 주된 이유라는 근거는 없다.")

    # 31–32. v2.1 환경 재실험 (results/v21/v1_vs_v21.md) 또는 향후 과제 ------------
    if v2_results is not None:
        src = f"출처: {v2_results.as_posix()}, results/v21/balance_v21.md, results/v2/balance_v2.md (이전 v2 학습 결과는 results/v2/에 보존)"
        s = d.new("v2.1 환경: 감사 결함 F1–F6을 고치고 PvE 연패를 막아 처음부터 다시 학습했다", "7 · 토의 — v2.1 환경 재실험")
        text(s, MX, TOP - 0.15, CW, 0.3, "**v2.1 = v2 + PvE 연패 모드 금지** — 크립 라운드에서 일부러 약하게 싸우는 비현실적 선택 제거",
             size=12, margin=0)
        table(s, MX, TOP + 0.2, CW, [2.1, 4.3, 5.8], [
            ["수정", "내용", "v1 → v2.1 (봇 로비 2000판, seed 0)"],
            ["F1 PvE 몬스터 약화", "스테이지 1·x-7 몬스터 파워 재조정",
             "PvE 승률 1-2·1-3·1-4 17·29·21% → **93·94·94%**, x-7 16–68% → 80–82%. 4-7까지 재료 7.47 → **10.12개**(의도 약 10.5)"],
            ["F2 패배의 미학", "받는 피해 감소를 연패 중(streak ≤ −2)일 때만",
             "2-1 강제 시 3.57등(15종 중 1위) → **4.24등(6위)**. v2 1위는 목돈 3.72(2–7위 구별 안 됨)"],
            ["F3 패배 피해 확대", "가산항 = 승자 레벨 × (0.3 + 0.7·r^0.5)",
             "탈락 중앙값 8등 5-2 → **5-1**, 우승 확정 7-1 → **6-5**(실제 TFT 5-1 / 6-5)"],
            ["F4 보유 기물 기준 파워", "6개 라인 중 보유 기물로 가장 강한 라인. 라벨은 구매·리롤 목표만",
             "라벨을 한 라운드 바꿔도 보드가 무너지지 않는다(v1: 완성 덱 파워 70 → 18)"],
            ["F5 초반 2성·아이템", "스테이지 ≤ 3 사본 구매, 덱 캐리 없으면 최강 기물에 아이템",
             "2-1 보드에 2성이 있는 비율 0 → **29%**"],
            ["F6 고밸류봇", "스테이지 2 강제 연패 운영 제거",
             "6.08 → **5.61 ± 0.09등** — G1 기준 [4.0, 5.0] 미달(아래)"],
            ["v2.1 PvE 연패 금지", "PvE 라운드(1-2~1-4, x-7)에서 연패 모드 행동을 마스크",
             "PvE 연패 선택 DQN 13.9%(v2) → **0%**. 봇 기준선은 v2와 같다"],
        ], size=11, row_h=0.47, first_col_bold=True, zebra=True)
        text(s, MX, 5.7, CW, 1.15, [
            ("-", "**G1 판정**: 고밸류봇만 미달 — 봇 규칙 탓으로 보이고 F1–F6 밖이라 **면제하고 진행**. 나머지는 통과"),
            ("-", "경제 증강 사이 강제 등수 차 0.88 → 1.21(목돈이 새 강자 후보)"),
            ("-", "**재실험 설정은 v1과 같다**: DQN·PPO 시드 0–4, 4M 스텝, 랭커식 보상, 기본 로비 학습·1000판 평가"),
        ], size=12, space_after=3, margin=0)
        notes(s, "G1: 고밸류봇 원인은 봇 규칙(5-2 L9 전에는 리롤 안 함)으로 보이며 기본 로비 7명 중 약한 좌석 1명이다. 봇 기준선도 v2.1에서 다시 평가했다. "
                 "`TFTRL_ENV_VERSION=3`(v2.1); 기본값 1은 v1 커밋과 같은 판을 낸다(골든 테스트). F2: 2-1 강제 3.57등은 2위와 0.66등 차, v2 1위 목돈 3.72는 CI ±0.2라 2–7위는 구별 안 됨. "
                 "표 머리글: 봇만 있는 로비 2000판, seed 0; v2.1 봇 대전은 v2와 같다. 기존 v2 결과는 results/v2/에 보존.")
        text(s, MX, 6.9, CW, 0.22, src, size=10, color=MUTED, margin=0)

        s = d.new("v2.1 결과: 증강 결론은 v1에 한정, DQN은 최강 봇보다 좋다(경계)", "7 · 토의 — v2.1 환경 재실험")
        table(s, MX, TOP - 0.1, 7.0, [2.55, 2.15, 2.3], [
            ["지표 (시드 5, 기본 로비 1000판)", "v1", "v2.1"],
            ["평균 등수 DQN / PPO", "3.55 / 3.96", "3.91 / 4.10"],
            ["DQN − 빠른고밸류봇 (짝지은)", "−0.48, p = 0.005 (5/5)", "**−0.45, p = 0.003 (5/5)**"],
            ["DQN − 적응형 봇 rv2 (v2.1 최강)", "−0.65, p = 0.002 (5/5)", "**−0.40, p = 0.004 (5/5)**"],
            ["PPO − 빠른고밸류봇 / 적응형", "−0.07 / −0.24 (검출 안 됨)", "−0.26 / −0.21 (검출 안 됨)"],
            ["패배의 미학 선택률 DQN / PPO", "95.8 / 93.9%", "**34.3 / 21.5%** (p < 0.001)"],
            ["재료 → 캐리, DQN 2-1~2-3", "+28.2%p (5/5 시드)", "+38.6%p (5/5 시드)"],
            ["리롤 도우미 DiD, DQN", "+9.7%p (시드 4개)", "+18.9%p (시드 4, 검출 안 됨)"],
            ["PPO greedy 최다 라인 비율", "100% (5/5 한 라인)", "60.2% (F4로 비교 불가)"],
            ["PvE 연패 선택 DQN (v2 13.9%)", "13.0%", "**0%** (마스크)"],
        ], size=11, row_h=0.42, col_align=[None, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
        x0 = MX + 7.25
        rw = CW - 7.25
        card(s, x0, TOP - 0.1, rw, 1.75, "유지되는 결론", [
            ("-", "DQN은 빠른고밸류봇·적응형 봇 rv2보다 좋다(둘 다 5/5)"),
            ("-", "DQN은 무작위 재료에 맞춰 캐리 유형을 고른다(5/5)"),
            ("-", "PPO는 상위 봇(빠른고밸류·적응형)과 구별되지 않는다"),
        ], size=12, title_color=GOOD)
        card(s, x0, TOP + 1.75, rw, 2.4, "바뀌거나 약해진 결론", [
            ("-", "증강: 패배의 미학 90%+는 상시 적용 결함과 일치 → v2.1 22–34%(원인 분리 안 됨)"),
            ("-", "리롤 도우미 → 리롤 반응: 시드 2/4만 뚜렷, 평균 검출 안 됨"),
            ("-", "적응형 봇 대비: v2 재학습 −0.27(p = 0.071)·v2.1 − v2 −0.13 ± 0.31 모두 검출 안 됨 → 마스크 효과 근거 없음, 결론은 경계"),
        ], size=11, title_color=BAD)
        text(s, MX, 5.95, CW, 0.95, [
            ("-", "**라벨**: DQN은 연속 결정의 58.9%에서 라벨을 바꾸지만, 고정·무작위로 바꾸면 +1.0–1.35등 나빠져 허점이 아니다"),
            ("-", "**주의**: p는 보정 전. 환경 간 평균 등수 차(DQN +0.36, p = 0.013)는 로비 안 위치 차다"),
        ], size=11, color=MUTED, space_after=2, margin=0)
        notes(s, "라벨: F4 이후 라벨은 구매·리롤 목표만 정한다. 감사에서 라벨을 고정하거나 무작위로 바꾸면 +1.0–1.35등 나빠져 공짜 이득(허점)이 아니다. "
                 "주의: 짝지은 = 같은 판 (에이전트 − 봇) 등수의 시드별 평균, 시드 단위 t. DiD는 사후 규칙(획득 판 ≥ 20).")
        text(s, MX, 6.9, CW, 0.22, src, size=10, color=MUTED, margin=0)

        # 33. 학습된 에이전트끼리 대결 (results/v21/agent_vs_agent.md) ----------------
        s = d.new("학습된 에이전트끼리 대결: 봇 로비의 강약 순서가 유지된다", "7 · 토의 — v2.1 환경 재실험")
        table(s, MX, TOP - 0.1, CW, [3.2, 4.3, 1.1, 3.6], [
            ["로비 구성 (각 500판, 좌석 무작위)", "평균 등수 (판 단위 95% CI)", "4등 안", "판별 짝지은 차이"],
            ["A. DQN s0–4 + PPO s0–2", "DQN 5석 4.40 ± 0.06 / PPO 3석 4.66 ± 0.10", "52 / 47%", "DQN − PPO **−0.26 ± 0.15**"],
            ["", "ppo_s0 5.06 · ppo_s1 5.24 · dqn 4.22–4.59", "", "순위는 봇 로비와 같음 (ρ = 0.97)"],
            ["B. DQN s2 × 8 (미러)", "라인 6종 비율 봇 로비 대비 −5.3 ~ +4.3%p", "—", "경쟁자 1명당 **+0.09등** (0.03–0.15)"],
            ["", "캐리 2성 이상 21.5% (A·C 로비 24–29%)", "", "레벨·연패 모드·게임 길이 거의 같음"],
            ["C. DQN s0, s2 + PPO s0, s1 + 봇 4", "DQN 2석 3.94 ± 0.13 / PPO 2석 5.04 ± 0.12", "63 / 39%", "DQN − 적응형 rv2 **−0.68 ± 0.26**"],
            ["", "학습 4석 4.49 ± 0.07 / 봇 4석 4.51 ± 0.07", "51 / 49%", "PPO − 빠른고밸류 +0.51 ± 0.26"],
            ["", "학습 − 봇 (짝지은)", "", "−0.02 ± 0.15 (차이 없음)"],
        ], size=12, row_h=0.42, first_col_bold=True, zebra=False, highlight={3: PANEL, 4: PANEL})
        text(s, MX, 5.35, CW, 1.4, [
            ("-", "**(a) DQN 대 PPO**: DQN이 0.26등 앞서나 시드 차이가 더 크다(1위 ppo_s2 3.70)"),
            ("-", "**(b) 미러**: 같은 정책 8명도 라인이 4–5종으로 퍼진다"),
            ("-", "**(c) 봇과 한 로비**: DQN은 모든 봇보다 앞, PPO s0·s1은 뒤"),
            ("-", "**한계**: 고정 봇으로만 학습 — **셀프 플레이 학습은 향후 과제**"),
        ], size=13, space_after=4, margin=0)
        notes(s, "(a) ppo_s2가 1위, ppo_s0·s1이 최하위. 봇 상대로 강했던 정책이 학습 정책 상대로도 강하다. "
                 "(b) 덱 경합 손해는 작지만(경쟁자 1명당 +0.09등) 정책이 피하지 않는다. 판마다 라인 4–5종. "
                 "한계: 모두 고정 봇 상대로만 학습해 학습 정책은 분포 밖 상대다(일반화 측정). 학습 상대를 넣는 셀프 플레이 학습은 향후 과제다.")
        text(s, MX, 6.9, CW, 0.22,
             "출처: results/v21/agent_vs_agent.md, agent_vs_agent_{A,B,C}.csv (scripts/agent_league_eval.py, v2.1, greedy, 재학습 없음, 보정 전)",
             size=10, color=MUTED, margin=0)
    else:
        s = d.new("향후 과제: v2 환경 수정 목록 F1–F6", "7 · 토의 — 향후 과제")
        table(s, MX, TOP - 0.1, CW, [0.55, 5.2, 6.4], [
            ["#", "문제 (환경 감사)", "v2 수정"],
            ["F1", "PvE 몬스터 과강 — 스테이지 1 PvE 승률 16–28%, 재료 공급 의도의 ~70%",
             "PVE_POWER 재조정: 1-2~1-4 일반적 보드 승률 ≥ 90%, x-7은 표준 보드 기준 70–85%"],
            ["F2", "패배의 미학 피해 감소가 모든 패배에 적용 → 지배 증강(선택률 90–96%)",
             "피해 감소를 연패 중(streak ≤ −2)에만 적용 — 골드 보너스 조건과 같게"],
            ["F3", "패배 피해가 실제의 ~70% → 종료 중앙값 7-1(실제 6-5)",
             "생존 기물 근사항을 키워 탈락 시점 중앙값을 실제(8등 5-1, 우승 6-5) ±2라운드로"],
            ["F4", "라인을 한 라운드 바꾸면 완성 보드가 무너짐(리플레이 (c) 파워 72 → 17.9)",
             "보드 파워는 보유 기물로 계산(가장 강한 라인 기준). 라인 행동은 구매·리롤 목표만 정한다"],
            ["F5", "초반 2성 거의 없음 + 스테이지 2 아이템 기여 0인 경우 78%",
             "스테이지 ≤ 3에서 보드 기물 사본을 추가 구매해 2성. 덱 캐리가 없으면 가장 강한 기물에 아이템 배정"],
            ["F6", "고밸류봇의 스테이지 2 강제 연패(−0.72등 손해)", "강제 연패 제거(기준선 봇 품질)"],
        ], size=12, row_h=0.56, col_align=[PP_ALIGN.CENTER, None, None])
        text(s, MX, 5.6, CW, 1.3, [
            ("-", "**유지**: 실제 TFT 경제 수치, 행동 공간(96 + phase 마스크), 관측(115차원), 랭커식 보상, 로비 구성, 알고리즘·하이퍼파라미터, 레벨이 파워에 들어가지 않는 v3 원칙"),
            ("-", "모두 환경 규칙을 바꾸므로 **본 실험 전체를 다시 학습**해야 한다. 이번 제출의 결과는 v1(보드 파워 v3) 환경 기준이다."),
        ], size=13, space_after=4, margin=0)

    # 32. 결론 (어두운 배경) ------------------------------------------------
    s = d.new("결론: 환경 설계가 RL 결과를 좌우했다", "7 · 토의와 결론", dark=True)
    verdicts = [
        ("RQ1 적응", "DQN 부분적으로 예", "아이템·경합 → 캐리 5/5 시드(경합은 상관 수준). 리롤 도우미 → 라인 4/5 시드(v1; v2.1은 2/4 시드) + 관측 개입. PPO는 아니오(한 라인 고정)."),
        ("RQ2 봇 대비", "DQN 3.55 < 4.03등", "짝지은 비교 5/5 시드, p = 0.005(Holm 후 0.11). 적응형 봇(4.20)도 5/5. 1등 비율은 최강 봇의 절반."
         + (" v2.1: 적응형 rv2 대비 −0.40등 5/5, v2 재학습은 검출 안 됨(경계)." if v2_results is not None else "")),
        ("RQ3 보상", "검출되지 않음", "랭커식·대칭·centered 차이가 시드 5개 검정력 안. 위험 관리는 약한 신호(+0.04라운드)뿐. 연패가 손해이고 패배 피해가 작아 검정 조건 불리(슬라이드 29)."),
    ]
    vw = (CW - 0.6) / 3
    for i, (q, a, dsc) in enumerate(verdicts):
        x0 = MX + i * (vw + 0.3)
        box(s, x0, TOP, vw, 2.4, fill=INK2)
        text(s, x0 + 0.18, TOP + 0.12, vw - 0.36, 0.35, q, size=14, bold=True, color=GOLD, margin=0)
        text(s, x0 + 0.18, TOP + 0.48, vw - 0.36, 0.5, a, size=21, bold=True, color=WHITE, margin=0)
        text(s, x0 + 0.18, TOP + 1.05, vw - 0.36, 1.3, dsc, size=13, color=LINE, margin=0)
    text(s, MX, 4.1, CW, 0.4, "배운 점", size=18, bold=True, color=GOLD, margin=0)
    learned = [
        ("-", "**봇끼리 균형 ≠ 학습 정책에게 균형**: 지배 전략의 원인(레벨 = 기물 수)을 고친 뒤에야 조건부 행동이 나왔다"),
        ("-", "**PPO는 국소 최적**: 엔트로피·학습률·출력 분리로도 안 풀렸고, DQN은 4–6개 라인을 썼다"),
        ("-", "**연관은 개입으로 확인**: 재료 직접 효과 +7%p ≪ 관찰 연관 +28%p, 경합 칸은 미확인"),
    ]
    if v2_results is not None:
        learned.append(("-", "**v2.1(슬라이드 31–33)**: 증강 결론은 v1 한정. 재료 → 캐리 반응과 최강 봇 대비 우위(−0.40등, 5/5)는 유지(v2 재학습은 경계). 학습 정책끼리도 강약 순서는 같음 → **셀프 플레이는 향후 과제**"))
    text(s, MX, 4.55, CW, 2.35, learned, size=13 if v2_results is not None else 14, color=WHITE,
         space_after=4 if v2_results is not None else 6, margin=0)
    if v2_results is not None:
        text(s, MX, 6.5, CW, 0.5, [
            "연패·반등(v2.1): DQN은 3연패 이상 판의 60%에서 3연승으로 반등(PPO 63%, 봇 51–62%와 비슷; 반등 판 평균 3.58등, 4등 안 71%). "
            "그러나 일부러 고른 연패 운영은 이득 없음(사용한 판 3.97등 vs 3.89등, PPO 사용 0%). "
            "회전초밥 보상이 약하고 패배 피해가 실제 수준이라 '하이리턴'이 구현되지 않은 환경 한계. 출처: results/v21/loss_streak_comeback.md",
        ], size=11, color=LINE, margin=0)
    notes(s, "배운 점 보충: 1차 환경은 게이트를 통과했지만 지배 전략이 있었다. 원인(레벨 = 기물 수)을 찾아 공식을 고친 뒤에야 조건부 행동이 나타났다. "
             "시드 1개 파일럿의 결론은 다중 시드에서 약해졌다. v2.1 재학습의 최강 봇 대비 우위는 v2 재학습에서는 검출 안 돼 경계다.")

    # 30. 한계와 개선 --------------------------------------------------------
    s = d.new("한계는 시드 수와 단순화된 환경이다 — 다음 단계는 시드 추가와 셀프 플레이", "7 · 토의와 결론")
    cw = (CW - 0.3) / 2
    card(s, MX, TOP - 0.05, cw, 5.45, "한계", [
        ("-", "**검정력**: 시드 3–5개, PPO ±0.63등. 24개 비교 중 Holm 후 유의 4개"),
        ("-", "**순환성**: 상수를 봇 기준으로 맞췄다. 적응형 봇 우위는 v1·v2.1 5/5, v2 검출 안 됨"),
        ("-", "**레벨이 파워에 없음**: 레벨업 결론은 실제와 다르다(4-2 DQN L6.8 vs 표준 L8, 슬라이드 30)"),
        ("-", "**환경 감사(슬라이드 29)**: 같은 v1 게임 안의 비교일 뿐 실제 TFT로 일반화 불가"),
        ("-", "**관측 부족**: 상대 파워·풀 잔량·라운드 종류 없음 → 경합 미학습 후보"),
        ("-", "**인과 범위**: 행동 분석은 관찰 연구, 개입은 관측 민감도 실험"),
        ("-", "**설계 불일치**: 리롤 뭉치는 4코가 최적 → 시험 장치 불발. 이자 확장 선택 1%"),
        ("-", "**추상화·학습량**: BT 전투, DQN은 4M에서도 개선 중, 평가는 greedy"),
    ], size=13)
    card(s, MX + cw + 0.3, TOP - 0.05, cw, 5.45, "개선 방향", [
        ("-", "**환경 수준 개입**: 2-1 증강에서 환경을 복제해 같은 판끼리 비교"),
        ("-", "**PPO**: 라인 결정을 판 초반 한 번으로 묶기, 라인 헤드 엔트로피 계수, 엔트로피 스케줄, 상대 풀"),
        ("-", "관측에 상대 파워·라운드 종류 one-hot 추가 후 재학습"),
        ("-", "랜덤 로비 학습 시드 5개 이상으로 경합 반응 재현 확인"),
        ("-", "DQN 6–8M 스텝·시드 추가, **셀프 플레이 학습**(학습 정책끼리 대결은 평가만, 슬라이드 33)" if v2_results is not None
         else "DQN 6–8M 스텝·시드 추가, 학습 정책을 상대로 넣는 자기 대전 평가"),
        ("-", "**v2.1 후속(슬라이드 31–32)**: 시드 추가, 로비 변형 평가, 고밸류봇 규칙 보완, 목돈 점검, 실제 보드 구성 로그" if v2_results is not None
         else "**v2 환경**: 감사 수정 F1–F6 적용 후 본 실험 재학습(슬라이드 31)"),
        ("-", "환경: 레벨을 파워에 일부 반영, 학습된 전투 예측기로 BT 대체"),
    ], size=13)
    notes(s, "한계 보충: 검정력은 hp·lobby-gen 시드 3개 기준. 순환성은 '조건별 최적이 갈리게' 상수를 맞췄고 운영은 봇 규칙을 차용했다는 뜻이다. "
             "환경 감사 항목: PvE 과강, 패배의 미학 상시 적용, 패배 피해 ~70%, 초반 2성 부재, 전열 계수 포화. 낮은 레벨이 표준 곡선보다 낫다는 결과는 슬라이드 30. "
             "설계 불일치: PPO 고밸류 라인 0%. 개선 보충: 랜덤 로비 경합 반응은 현재 3개 시드 중 2개. v2.1 후속의 시드 추가는 봇 대비 결론이 재학습마다 경계이기 때문이다. 인과: 환경 수준 반사실이 아니다.")

    # 31. 부록 구분 -----------------------------------------------------------
    s = d.new("부록", None, dark=True)
    text(s, MX, 2.3, CW, 3.5, [
        ("-", "A1 · 라인 종류 경합 (랜덤 로비)"),
        ("-", "A2 · 증강 선택률"),
        ("-", "A3 · 로비 일반화"),
        ("-", "A4 · 리플레이 뷰어"),
        ("-", "참고문헌"),
    ], size=20, color=WHITE, space_after=10, margin=0)
    text(s, MX, 5.9, CW, 0.5, "모든 수치의 출처: results/summary.md, results/intervention.md, results/b1_ppo_mf.md, figures/tab_*.md, v2.1은 results/v21/v1_vs_v21.md, results/v21/balance_v21.md (이전 v2는 results/v2/)",
         size=14, color=LINE, margin=0)

    # 32. A1 라인 종류 경합 -----------------------------------------------------
    s = d.new("A1 · 라인 종류 경합 반응은 검출되지 않는다 — 랜덤 로비 학습 DQN만 약한 신호", APPX)
    bar_chart(s, MX, TOP - 0.05, 6.9, 4.4, ["DQN\n기본 로비 학습 (시드 5)", "PPO\n기본 로비 학습 (시드 5)", "DQN\n랜덤 로비 학습 (시드 3)"],
              [("3-2 (외생적)", (-0.2, 0.5, -0.8)), ("5-1", (-0.3, -0.0, -1.9))],
              [RGBColor(0xA9, 0xC4, 0xEB), INK], font_size=12, number_format='+0.0;-0.0;0.0', val_axis=(-3, 1),
              title="같은 종류 경쟁자 1명당 그 종류 선택 변화 (%p, 시드 평균)", gap=60)
    x0 = MX + 7.2
    rw = CW - 7.2
    text(s, x0, TOP - 0.05, rw, 5.3, [
        ("h", "지표"),
        "결정을 라인 종류 3행으로 펼쳐 종류 고정효과를 둔 선형 기울기. 랜덤 로비 1000판 평가.",
        ("h", "시드 평균 ± 95% CI (5-1)"),
        ("-", "DQN 기본 학습 −0.3 ± 0.9 (음수 3/5)"),
        ("-", "PPO 기본 학습 −0.0 ± 0.0 (라인 고정)"),
        ("-", "DQN 랜덤 학습 **−1.9 ± 3.0** (음수 3/3; s0 −2.8, s1 −2.5는 판 단위 구간이 0 제외)"),
        ("h", "해석"),
        ("-", "기본 로비 학습 정책에서는 **검출되지 않음**. 3차 파일럿(시드 1)의 반응은 재현되지 않았다."),
        ("-", "랜덤 로비 학습 DQN은 조건 CI가 0을 포함해 '뚜렷하다'고 쓰지 않는다."),
    ], size=13, space_after=3, margin=0)
    text(s, MX, 6.15, 6.9, 0.7, "**요약**: 기본 로비 학습 정책의 경합 반응은 검출되지 않음",
         size=13, margin=0)
    notes(s, "5-1 경합 수에는 생존 여부가 섞인다. 시드별 그림·표: figures/fig_kind_contention.png, tab_kind_contention.md (탐색 분석, 결과를 본 뒤 추가)")

    # 33. A2 증강 선택 ---------------------------------------------------------
    s = d.new("A2 · 증강 선호는 두 알고리즘이 비슷하다 — 리롤 도우미만 시드별로 갈린다", APPX)
    aug = [("이자 확장", 1.2, 0.6), ("큰 그림", 7.9, 11.6), ("전리품", 8.2, 11.1), ("완성품", 10.2, 17.6),
           ("황금 아이템", 13.7, 17.3), ("재료 꾸러미", 14.4, 14.2), ("금고", 22.4, 16.6), ("리롤 뭉치", 24.9, 10.0),
           ("급성장", 33.4, 50.1), ("강화", 34.3, 28.9), ("목돈", 58.2, 56.8), ("리롤 도우미", 59.8, 58.0),
           ("약화", 66.2, 64.2), ("상징", 77.6, 79.6), ("패배의 미학", 95.8, 93.9)]
    bar_chart(s, MX, TOP - 0.1, 7.3, 5.45, [a[0] for a in aug],
              [("DQN", tuple(a[1] for a in aug)), ("PPO", tuple(a[2] for a in aug))],
              [DQN_C, PPO_C], horizontal=True, font_size=11, number_format='0', val_axis=(0, 110),
              title="제시됐을 때 고른 비율 (%, 시드 평균; 무작위 33%)", gap=40)
    x0 = MX + 7.6
    rw = CW - 7.6
    text(s, x0, TOP - 0.05, rw, 5.3, [
        ("h", "핵심"),
        ("-", "많이 고름: 패배의 미학 94–96%, 상징 78–80%, 약화 64–66%"),
        ("-", "거의 안 고름: 이자 확장 1%, 큰 그림·전리품 8–12%"),
        ("-", "리롤 도우미는 시드 평균은 비슷하지만 시드별로 0–4% 또는 61–99%로 갈린다"),
        ("h", "해석"),
        ("-", "PPO의 리롤 도우미 선택은 고정 라인을 따른다: 리롤 고정 시드 92–99%, 4코 고정 시드 0–4% (라인 → 증강)."),
        ("-", "DQN에서 '현재 라인이 리롤일 때 vs 아닐 때' 선택률 차이 +13.5 ± 30.8%p는 검출되지 않는다."),
        ("-", "**패배의 미학 94–96%는 환경 결함 때문으로 보인다**(봇 실험: 피하면 +0.73등): 피해 감소가 연패와 무관하게 모든 패배에 적용돼 지배 증강이 됐다(슬라이드 29). 밸런스 검증에서도 가장 강한 증강이었다(강제 시 3.57등)."
         + (" 고친 v2.1에서는 선택률이 22–34%로 내려갔다(슬라이드 32)." if v2_results is not None else "")),
    ], size=13, space_after=3, margin=0)

    # 34. A3 로비 일반화 ---------------------------------------------------------
    s = d.new("A3 · 로비 일반화: 처음 보는 로비에서도 좋다 — 랜덤 로비 학습 이점 검출 안 됨", APPX)
    lob = ["기본", "리롤봇만", "4코봇만", "빠른고밸류봇만", "랜덤 로비"]
    bar_chart(s, MX, TOP - 0.05, 7.2, 3.6, lob,
              [("DQN 기본 로비 학습 (시드 5)", (3.551, 2.846, 3.280, 3.879, 3.459)),
               ("DQN 랜덤 로비 학습 (시드 3)", (3.895, 3.167, 3.536, 3.976, 3.630)),
               ("PPO 기본 로비 학습 (시드 5)", (3.962, 2.960, 3.496, 3.962, 3.693))],
              [DQN_C, RGBColor(0xA9, 0xC4, 0xEB), PPO_C], font_size=11, number_format='0.00', val_axis=(0, 5),
              title="평가 로비별 평균 등수 (낮을수록 좋음)", gap=60)
    table(s, MX, 5.15, 7.2, [2.6, 1.1, 1.1, 1.1, 1.3, 1.1], [
        ["± 95% CI", "기본", "리롤봇만", "4코봇만", "빠른고밸류", "랜덤"],
        ["DQN 기본 학습", "±0.24", "±0.36", "±0.15", "±0.10", "±0.14"],
        ["DQN 랜덤 학습", "±0.31", "±0.32", "±0.57", "±0.39", "±0.15"],
        ["PPO 기본 학습", "±0.63", "±0.84", "±0.30", "±0.23", "±0.45"],
    ], size=13, row_h=0.4, col_align=[None] + [PP_ALIGN.CENTER] * 5)
    text(s, 8.05, TOP, CW - 7.5, 5.3, [
        ("h", "해석"),
        ("-", "랜덤 − 기본 로비 학습(Welch): 기본 로비 평가 +0.34 ± 0.28등(p = 0.023), 랜덤 로비 평가 +0.17 ± 0.15등(p = 0.030)은 보정 전에만 유의하고, Holm 보정 후 다섯 로비 모두 **검출되지 않음**."),
        ("-", "기본 로비로 학습한 DQN은 처음 보는 로비에서도 로비 평균(4.5)보다 크게 좋다(2.85–3.88) → '로비 암기'만은 아니다."),
        ("-", "랜덤 로비 학습은 4M 스텝에서 약간 나쁠 수 있다(분포가 넓어 덜 수렴했을 가능성)."),
        ("-", "로비마다 봇 구성이 달라 로비끼리의 절대 등수는 비교하지 않는다."),
    ], size=13, space_after=5, margin=0)

    # 35. A4 리플레이 뷰어 ---------------------------------------------------------
    s = d.new("A4 · 리플레이 뷰어: 학습된 정책의 한 판을 브라우저에서 재생한다", APPX)
    iw = (CW - 0.3) / 2
    for i, (fn, cap) in enumerate([
            ("3_dqn_s3_reroll_helper_3star.png", "DQN s3: 2-1 리롤 도우미 선택 직후 리롤-AP로 전환, 3성 달성 (1위)"),
            ("4_ppo_final_standings_dark.png", "비교용 PPO: 4코-AP 고정, 최종 순위 화면 (다크 모드)")]):
        x0 = MX + i * (iw + 0.3)
        _, (px, py, pw_, ph) = picture(s, SHOT / fn, x0, TOP, iw, 3.4)
        frame = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(px), Inches(py), Inches(pw_), Inches(ph))
        frame.fill.background()
        frame.line.color.rgb = LINE
        text(s, x0, py + ph + 0.08, iw, 0.35, cap, size=13, color=MUTED, align=PP_ALIGN.CENTER, margin=0)
    text(s, MX, 5.4, CW, 1.4, [
        ("-", "실행: **viewer/index.html**을 브라우저로 연다 (외부 라이브러리 없음, file://로 동작). 기록: uv run python scripts/record_game.py --policy <model.pt> --seed N --out <경로>.js"),
        ("-", "기물(역할 = 도형, 코스트 = 색), 골드·체력·보드 파워·승률·피해는 모두 시뮬레이터 기록 값 그대로다. 샘플 리플레이 4개(예시용으로 고른 판, 통계는 1000판 평가 기준): DQN 1위 판, DQN 연패 운영 후 롤다운, 리롤 도우미 직후 리롤 전환(s3), PPO 비교."),
        ("-", "**(c)의 6-1 파워 붕괴(72 → 17.9, −15HP)**: 3성 2개를 든 DQN이 라인 라벨을 한 라운드 4코-AP로 바꿔 완성 덱이 보조 기물 항(상한 12)으로 계산됐다. 6-2에 복귀(72), 6-3은 4코-AD + 연패로 6.0. 버그가 아니라 정책 결함 × 환경 규칙(슬라이드 29)."),
    ], size=13, space_after=4, margin=0)

    # 36. 참고문헌 -------------------------------------------------------------
    s = d.new("참고문헌", APPX)
    refs1 = [
        ("h", "알고리즘과 선행 사례"),
        "[1] Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529–533.",
        "[2] van Hasselt, Guez & Silver (2016). Deep reinforcement learning with double Q-learning. AAAI-16. arXiv:1509.06461",
        "[3] Schulman et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347",
        "[4] Huang & Ontañón (2020). A closer look at invalid action masking in policy gradient algorithms. arXiv:2006.14171",
        "[5] Schulman et al. (2015). High-dimensional continuous control using generalized advantage estimation. arXiv:1506.02438",
        "[6] Ma & Wang (2026). Build, Don't Play. arXiv:2610.33845 — 미심사 프리프린트, 서지 재확인 안 함",
        "[7] silverlight6. TFTMuZeroAgent (GitHub)",
        "[8] Cao (2023). Machine Learning: Simulating Teamfight. GDC 2023 (Riot Games) — 초록만 확인",
        "[9] hubkrieb. tft-round-prediction (GitHub)   ·   [10] Ludus (GitHub, EAAI 2022)",
        "[11] Schmidt et al. (2019) arXiv:1912.07557; Zap et al. (2019) arXiv:1905.02005; Fernando et al. (2025) arXiv:2510.24515 — 순위 보상, 초록 수준",
    ]
    refs2 = [
        ("h", "게임 수치 출처"),
        "[13] Riot Games. Teamfight Tactics Patch 19.1 Notes (2026-12-01)",
        "[14] Riot Games. Roles Revamped and Item Changes (Set 15, 2025-07-15)",
        "[15] Riot Games. Patch 17.1 / 17.2 Notes (증강 등급 분포)",
        "[16] Riot Games. Patch 13.12 / 14.5 / 18.1 / 18.6 Notes",
        "[17] Riot Games Support. Teamfight Tactics Ranked FAQ",
        "[18] tftflow — Set 18·19 상점 확률·풀·XP 표, 피해 계산기",
        "[19] TFT Ninja — 스테이지, 경제, 피해, LP, 별 수준, 기물 풀",
        "[20] TFTSense — 게임 길이, 경제, 연승·연패, 레벨링, 리롤",
        "[21] SenseOS — 라운드·XP·증강   ·   [22] TFTComps/Blitz — 레벨링",
        "[23] tactics.tools — Set 19 아이템·증강   ·   [24] metabot — 조합표",
        "[25] League of Legends Wiki — TFT 경험치·골드 (일부 검색 요약)",
        "[26] MetaTFT 앱 안내, Mobalytics 회전초밥 가이드 — 검색 요약만",
    ]
    cw = (CW - 0.4) / 2
    text(s, MX, TOP - 0.1, cw, 5.3, refs1, size=12, space_after=4, margin=0)
    text(s, MX + cw + 0.4, TOP - 0.1, cw, 5.3, refs2, size=12, space_after=4, margin=0)
    text(s, MX, 6.55, CW, 0.35, "전체 서지·URL과 확인 수준: docs/related_work.md §5 · 조사 원문: docs/research/r1–r4 ([12]는 서지 미확인으로 뺐다)",
         size=12, color=MUTED, margin=0)

    d.finish()
    return d


# ================================================================== 검사
def check(path: Path) -> int:
    prs = Presentation(str(path))
    W, H = prs.slide_width, prs.slide_height
    bad = 0
    for i, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.left < 0 or sh.top < 0 or sh.left + sh.width > W or sh.top + sh.height > H:
                print(f"  [밖] 슬라이드 {i}: {sh.name} ({Emu(sh.left).inches:.2f}, {Emu(sh.top).inches:.2f}, "
                      f"{Emu(sh.width).inches:.2f} × {Emu(sh.height).inches:.2f})")
                bad += 1
            if sh.shape_type == 13:  # PICTURE
                if not sh.image.blob:
                    print(f"  [이미지 없음] 슬라이드 {i}: {sh.name}")
                    bad += 1
            if sh.has_text_frame:
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if r.font.size is not None and r.font.size < Pt(10):
                            print(f"  [작은 글자] 슬라이드 {i}: {r.text[:20]}")
                            bad += 1
    print(f"슬라이드 {len(prs.slides)}장, 경계·이미지·글자 크기 문제 {bad}건")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="이미 만든 report.pptx만 검사")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--v2-results", type=Path, default=None,
                    help="v2.1 결과 파일(results/v21/v1_vs_v21.md). 주면 슬라이드 31–32가 'v2.1 환경 재실험', 없으면 31이 향후 과제(F1–F6)")
    args = ap.parse_args()
    if args.v2_results is not None and not args.v2_results.exists():
        sys.exit(f"--v2-results 파일 없음: {args.v2_results}")
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.out)
    if not args.check:
        out.parent.mkdir(parents=True, exist_ok=True)
        d = build(args.v2_results)
        d.prs.save(str(out))
        print(f"저장: {out}")
        for i, (_, t) in enumerate(d.slides, 1):
            print(f"  {i:2d}. {t or '표지'}")
    sys.exit(1 if check(out) else 0)


if __name__ == "__main__":
    main()
