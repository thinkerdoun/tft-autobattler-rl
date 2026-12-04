"""최종 보고서 PPT 생성 (Task 15).

    uv run python scripts/make_report.py            # report/report.pptx
    uv run python scripts/make_report.py --check    # 생성 후 도형 위치·이미지 경로 검사만 출력

수치와 판정은 results/summary.md(사람이 다듬은 해석 블록)에서 그대로 옮겼다. 그림은 figures/*.png,
뷰어 화면은 viewer/screenshots/*.png를 쓴다. 16:9(13.333 × 7.5 in), 글꼴 맑은 고딕.
첫 슬라이드의 [학번 / 이름]은 사용자가 직접 채운다.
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
def build() -> Deck:
    d = Deck()
    CW = SW - 2 * MX          # 본문 너비 12.233
    TOP = 1.5                 # 제목 아래 본문 시작

    # 1. 표지 ---------------------------------------------------------
    s = d.new(None, dark=True)
    text(s, 0.9, 1.15, 11, 0.4, "강화학습개론 최종 프로젝트 · 새 환경 설계 트랙", size=16, color=GOLD, bold=True, margin=0)
    text(s, 0.9, 1.7, 11.5, 1.9, ["증강·아이템에 맞춰 운영하는", "오토배틀러 RL 에이전트"],
         size=42, bold=True, color=WHITE, margin=0, space_after=2)
    text(s, 0.9, 3.65, 11.5, 0.5, "TFT식 8인 로비 시뮬레이터를 직접 설계하고 DQN과 PPO를 비교한다",
         size=20, color=LINE, margin=0)
    box(s, 0.9, 4.55, 5.2, 0.8, fill=INK2)
    text(s, 1.1, 4.6, 4.8, 0.7, "[학번 / 이름]", size=24, bold=True, color=GOLD,
         anchor=MSO_ANCHOR.MIDDLE, margin=0)
    tb = text(s, 0.9, 5.65, 11.5, 0.45, "GitHub  **" + REPO_URL + "**", size=18, color=LINE, accent=WHITE, margin=0)
    tb.click_action.hyperlink.address = REPO_URL   # 글자색을 유지하려고 도형 단위 링크
    text(s, 0.9, 6.25, 11.5, 0.4, "1인 프로젝트 · 2026년 12월 · 코드·학습된 모델·리플레이 뷰어는 저장소에 공개",
         size=14, color=LINE, margin=0)
    notes(s, "[학번 / 이름]을 직접 채운다.")

    # 2. 주제·목표 -----------------------------------------------------
    s = d.new("상위권 실력 = 증강·아이템에 맞춘 운영 — RL이 이것을 배우는가", "1 · 주제와 목표")
    text(s, MX, TOP, 6.3, 2.2, [
        ("h", "동기"),
        "TFT 상위권과 일반 유저의 차이는 매 판 무작위로 주어지는 **증강과 아이템에 맞춰 운영을 바꾸는 능력**에서 나온다. 고정된 정답 운영은 없다.",
        ("h", "목표"),
        ("-", "운영 의사결정만 추상화한 **8인 로비 시뮬레이터**를 직접 설계·구현 (reset/step 인터페이스)"),
        ("-", "**DQN·PPO**를 PyTorch로 직접 구현하고 규칙 봇 5종과 비교"),
        ("-", "시드 5개 95% CI, 보상·하이퍼파라미터·로비 구성 비교, 조건별 행동 분석"),
    ], size=15)
    text(s, MX, 5.05, 6.3, 1.3, [
        ("h", "반목표"),
        "한 덱이 항상 우월한 환경이면 적응할 이유가 없다. 그래서 **환경 밸런스가 실험의 전제**이고, 이를 맞추려고 환경을 세 번 고쳤다(슬라이드 9).",
    ], size=15)
    box(s, 7.25, TOP, 5.53, 4.95, fill=PANEL)
    text(s, 7.45, TOP + 0.12, 5.1, 0.4, "연구 질문", size=18, bold=True, margin=0)
    text(s, 7.45, TOP + 0.62, 5.15, 2.9, [
        "**RQ1.** 증강(경제/전투)·아이템·경합에 따라 덱 라인, AD/AP 캐리, 레벨업·리롤 타이밍, 연패 운영을 **스스로 바꾸도록** 학습하는가?",
        "**RQ2.** 고정 전략 규칙 봇보다 나은가?",
        "**RQ3.** 랭커식 비대칭 보상이 7·8등 회피와 연패 운영을 늘리는가?",
    ], size=15, space_after=10)
    box(s, 7.45, 4.55, 5.13, 1.75, fill=WHITE, line=LINE)
    text(s, 7.6, 4.62, 4.85, 1.65, [
        ("h", "한 줄 답 (결과 요약)"),
        "RQ1 DQN **부분적으로 예**, PPO **아니오** · RQ2 DQN 3.55등 < 최강 봇 4.03등 · RQ3 보상 모양 효과 **보이지 않음**",
    ], size=14, space_after=3)

    # 3. 로비·라운드 ----------------------------------------------------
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
    cy, ch_, cw = 3.25, 3.25, (CW - 0.6) / 3
    card(s, MX, cy, cw, ch_, "순위와 매칭", [
        ("-", "8명, 체력 100. **탈락 순서가 순위**"),
        ("-", "에이전트 1명 + 규칙 봇 7명"),
        ("-", "PvP는 생존자끼리 무작위 매칭, 홀수면 1명은 복제본과 대결"),
        ("-", "에이전트가 탈락하면 에피소드 종료"),
    ])
    card(s, MX + cw + 0.3, cy, cw, ch_, "전투와 피해", [
        ("-", "승리 확률 = Bradley–Terry: P_me^k / (P_me^k + P_opp^k), **k = 3**"),
        ("-", "패배 피해 = 스테이지 기본 피해 + 승자 레벨 × (파워 격차 비율)^0.5"),
        ("-", "실제 규칙 '기본 피해 + 살아남은 적 기물 수'의 근사"),
    ])
    card(s, MX + 2 * (cw + 0.3), cy, cw, ch_, "왜 연패 운영이 의미 있나", [
        ("-", "회전초밥은 **체력 낮은 순**으로 재료 선택"),
        ("-", "연패 보너스 골드 + 패배의 미학 증강"),
        ("-", "대가는 체력 — 잘못하면 그대로 8등 (하이리스크 하이리턴)"),
    ])

    # 4. 경제 -----------------------------------------------------------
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
        ("-", "그래서 추상화는 기물·전투 쪽에만 두고, 경제 수치는 조사(docs/research r1·r3)로 옮겼다"),
        ("-", "최대 레벨은 9 (실제 10, 대부분 판이 9에서 끝남)"),
    ])
    text(s, MX, 6.15, CW, 0.7, [
        "출처 충돌: 연승 보너스의 '2연속 +1' 지급 여부는 출처마다 다르다(보고서에 기록). 표준 레벨 곡선은 봇 규칙과 분석 기준선으로만 쓴다.",
    ], size=13, color=MUTED, margin=0)

    # 5. 기물·아이템·증강 ------------------------------------------------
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
    text(s, MX, 6.1, CW, 0.4, "리롤 도우미(리롤당 리롤 라인 진행 +50%)와 리롤 뭉치(무료 리롤 10회)는 덱에 따라 가치가 달라 '증강에 맞춘 라인 선택'을 직접 시험한다.",
         size=13, color=MUTED, margin=0)

    # 6. 보드 파워 v3 ----------------------------------------------------
    s = d.new("보드 파워 v3: 기물 수가 아니라 덱 완성도·아이템 궁합·증강이 힘을 정한다", "2 · 환경 — 보드 파워")
    box(s, MX, TOP, 6.35, 0.95, fill=INK)
    text(s, MX + 0.2, TOP + 0.05, 6.0, 0.85,
         "보드 파워 = 캐리 파워 × 전열 계수 × 시너지 계수 × 증강 배율 + 보조 기물 항(상한 12)",
         size=16, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, margin=0)
    text(s, MX, TOP + 1.15, 6.35, 4.1, [
        ("-", "**캐리 파워** = 덱 캐리 2명의 Σ 코스트 기본값 {1, 1.35, 1.8, 4.2, 7.5} × 별 배율 {1, 1.64, 2.7} × Π 아이템 배율"),
        ("-", "**전열 계수** 0.6–1.3: 탱커·브루저의 별 수준과 전열 아이템"),
        ("-", "**시너지 계수** = 1 + 0.30 × 덱 핵심 기물을 갖춘 비율 (+0.10 상징)"),
        ("-", "**레벨은 상점 확률에만** 영향: 같은 기물·아이템이면 L7과 L9의 파워가 같다"),
        ("-", "별 배율은 실제 TFT 체력·공격력 배율에서 √(체력×DPS)로 계산"),
    ], size=14)
    bar_chart(s, 7.15, TOP - 0.05, 5.65, 4.55,
              ["미완성 리롤 L7\n(캐리 1성)", "리롤 L7\n아이템 불일치", "완성 4코 L8", "완성 리롤 L7", "완성 고밸류 L9"],
              [("보드 파워", (13.7, 34.6, 43.6, 57.2, 77.8))],
              [DQN_C], horizontal=True, legend=False, font_size=12, title="예시 보드의 파워 (증강 없음)", gap=45)
    text(s, 7.2, 6.0, 5.6, 0.85, "아이템이 안 맞으면 0.60배, 캐리가 1성이면 0.24배. 덱을 완성하고 아이템을 맞춰야 강해진다 → 상황마다 최적 덱이 바뀐다.",
         size=13, color=MUTED, margin=0)

    # 7. 상대 봇 ---------------------------------------------------------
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

    # 8. 추상화 비율 -----------------------------------------------------
    s = d.new("실제 TFT를 의도적으로 줄였다 — 무엇을 얼마나 줄였는지 표로 밝힌다", "2 · 환경 — 추상화")
    table(s, MX, TOP, CW, [1.7, 2.6, 2.4, 3.3], [
        ["항목", "실제 TFT", "시뮬레이터", "비율 · 처리"],
        ["코스트별 기물 종류", "10–22 (Set 18: 14/13/14/14/10)", "6", "상점 희석(6/N)으로 적중률 보정"],
        ["기물 총수 · 풀 총량", "65 · 1,227 (Set 18)", "30 · 552", "약 46% · 45% (복제 수는 동일)"],
        ["최대 레벨", "10", "9", "대부분 판이 9에서 끝남"],
        ["재료 / 완성템", "8 / 36", "3 / 6", "1/2.7 · 1/6"],
        ["증강 풀", "수백 개", "15종 × 등급 3", "의도적 축소"],
        ["별 합성 · 포지셔닝", "있음", "없음 (라인 진행도로 근사)", "비목표"],
        ["전투", "시간 기반 자동 전투", "파워 + Bradley–Terry", "'전투를 예측으로 대체'(Riot GDC 2023)와 같은 계열"],
        ["결정 단위", "라운드 안에서 수십 행동", "라운드당 1결정 (96행동)", "한 판 약 50스텝, 15 ms/판"],
    ], size=14, row_h=0.47)
    text(s, MX, 5.95, CW, 0.9, [
        ("-", "근거: 1인·5일 일정에서 41개 run과 다중 시드를 돌리려면 한 판이 ms 단위여야 했다. 유닛 단위 시뮬레이터는 환경 디버깅만 2–3일이 걸린다."),
        ("-", "가정: 재료 8종 균등 드랍(→ 3:2:3), 증강 등급 분포 중 Riot 비공개 부분은 설계자 선택. 결론은 이 시뮬레이터 안의 운영 판단에 한정된다."),
    ], size=13, color=MUTED, margin=0, space_after=3)

    # 9. 환경 설계 반복 ---------------------------------------------------
    s = d.new("환경을 세 번 고쳤다: 지배 전략 발견 → 메타 봇 → 기물 수 파워 제거", "2 · 환경 — 설계 반복 (핵심 서사)")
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
    text(s, MX, 4.85, CW, 1.95, [
        ("-", "**봇끼리 균형이 맞아도 학습 정책에게는 지배 전략이 있을 수 있다.** 1차는 밸런스 게이트(봇 vs 봇)를 통과했지만 두 알고리즘 모두 한 전략으로 1등 59–77%를 했다."),
        ("-", "**메타 봇만으로는 부족했다.** 지배 전략의 원인(파워 공식의 템포 이점)을 찾아 환경 규칙을 고쳐야 했다."),
        ("-", "**조건마다 최적 전략이 다른 환경이어야 조건부 행동이 학습된다.** v3에서 천장 효과가 사라진(77% → 12%) 뒤에야 DQN의 조건부 선택이 나타났다. PPO는 매 차수 한 라인으로 수렴했다."),
    ], size=14, space_after=4, margin=0)

    # 10. 밸런스 검증 -----------------------------------------------------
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
        ("-", "고밸류봇 미달 원인은 봇 규칙(L9 전에 리롤하지 않아 3–4단계에 덱 캐리가 없음, 4-3 평균 체력 40)이다. 봇은 기준선이라 규칙을 바꾸지 않고 미달을 그대로 기록했다."),
        ("-", "게이트는 봇끼리의 균형만 본다. 학습 정책의 최적 대응은 걸러내지 못한다(슬라이드 9)."),
    ], size=13, color=MUTED, margin=0, space_after=3)

    # 11. State · Action --------------------------------------------------
    s = d.new("관측 115차원 · 행동 96개 + phase 마스크로 네 종류 결정을 한다", "3 · MDP — state와 action")
    card(s, MX, TOP, 5.0, 5.2, "State (115차원, 정규화)", [
        ("-", "스테이지·라운드, phase one-hot"),
        ("-", "체력, 골드, 레벨, XP, 연승·연패 수"),
        ("-", "주력 라인 one-hot(6), 라인별 진행도, 보드 파워, 캐리·전열 별 수준"),
        ("-", "재료 3종, 완성템 6종, 보유 증강 15종(값 = 등급 배율)"),
        ("-", "제시된 증강 3개 + 등급, 남은 무료 리롤"),
        ("-", "'질 수 있는 판 수', 다른 7명 체력(정렬), 생존자 수"),
        ("-", "**라인별 경합 수**(같은 라인을 노리는 생존자)"),
    ], size=14)
    x1 = MX + 5.3
    rw = CW - 5.3
    text(s, x1, TOP, rw, 0.4, "라운드 결정 = 4가지 선택의 곱", size=17, bold=True, margin=0)
    parts = [("레벨업", "2", "안 함 /\n다음 레벨까지"), ("리롤 기준", "4", "안 함·50 초과분·\n20까지·0까지"),
             ("라인 × 캐리", "6", "리롤·4코·고밸류\n× AD·AP"), ("보드 운용", "2", "전력 / 연패")]
    pw, pg = 1.27, 0.33
    for i, (nm, n, sub) in enumerate(parts):
        x0 = x1 + i * (pw + pg)
        label_box(s, x0, TOP + 0.5, pw, 0.9, f"{nm}\n×{n}", INK2, size=14)
        text(s, x0 - 0.15, TOP + 1.45, pw + 0.3, 0.6, sub, size=12, color=MUTED, align=PP_ALIGN.CENTER, margin=0,
             space_after=0, line_spacing=1.0)
        if i < 3:
            text(s, x0 + pw, TOP + 0.68, pg, 0.5, "×", size=22, bold=True, color=GOLD, align=PP_ALIGN.CENTER, margin=0)
    text(s, x1 + 4 * (pw + pg) - 0.15, TOP + 0.68, 0.95, 0.55, "= 96", size=22, bold=True, color=GOLD, margin=0)
    table(s, x1, TOP + 2.35, rw, [2.0, 1.9, 2.6], [
        ["phase", "시점", "유효 행동 (마스크)"],
        ["라운드 결정", "매 라운드", "96개 중 골드·레벨상 가능한 것"],
        ["증강 선택", "2-1 · 3-2 · 4-2", "제시된 3개"],
        ["아이템 조합", "재료 2개 이상", "완성템 6종 + 보류"],
        ["회전초밥", "x-4", "AD · AP · 방어 재료"],
    ], size=14, row_h=0.42)
    text(s, x1, TOP + 4.6, rw, 0.75,
         "근거: '행동 여러 번 + 턴 종료' 방식은 한 판 150스텝 이상이 된다. 라운드당 1결정 + 단일 이산 공간 + 마스크로 DQN과 PPO가 같은 인터페이스를 쓴다.",
         size=13, color=MUTED, margin=0)

    # 12. Reward ----------------------------------------------------------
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
        ("-", "실제 랭크 LP 구조: 1–4등에서 얻는 점수보다 5–8등에서 잃는 점수가 크고, 1등의 이득과 7등의 손실 폭이 비슷하며 8등은 더 잃는다"),
        ("-", "랭커의 목표 = 꾸준한 순방, 고점 판 1등, 망한 판 7·8등 회피"),
        ("h", "왜 중간 보상이 없나"),
        ("-", "라운드별 체력 패널티는 '일부러 지는' 연패 운영 학습을 막는다 → 게임 끝 순위 보상만"),
        ("-", "γ = 0.995: 50스텝 뒤 보상의 할인 0.78 → 초반 결정까지 순위 신호가 닿는다"),
        ("h", "검증할 예상 (RQ3)"),
        ("-", "하위권 손실이 크면 7·8등 회피와 연패 운영이 늘 것이다"),
        ("-", "비교군: 대칭 LP, ranker_centered(랭커식 − 평균 −0.13; '평균 이동'과 '손실 모양' 분리)"),
    ], size=14, space_after=4, margin=0)

    # 13. 알고리즘 ---------------------------------------------------------
    s = d.new("DQN(Double, 마스크)과 PPO(마스크, GAE)를 PyTorch로 직접 구현했다", "4 · 알고리즘과 하이퍼파라미터")
    cw = (CW - 0.3) / 2
    card(s, MX, TOP, cw, 2.15, "Double DQN", [
        ("-", "타깃 y = r + γ Q_target(s′, argmax_{a∈valid(s′)} Q_online(s′, a))"),
        ("-", "경험 재생, 타깃 네트워크, ε-greedy (1.0 → 0.05)"),
        ("-", "무효 행동 Q = −∞ — 탐험·greedy·타깃 계산 모두"),
    ], size=14)
    card(s, MX + cw + 0.3, TOP, cw, 2.15, "PPO (actor-critic)", [
        ("-", "clipped objective (ε = 0.2), GAE, 엔트로피 보너스"),
        ("-", "무효 행동 로짓 = −1e9, **마스크를 롤아웃에 저장**해 업데이트 때 같은 마스크로 log π 재계산"),
        ("-", "공유 트렁크 + policy/value 헤드"),
    ], size=14)
    table(s, MX, TOP + 2.35, CW, [2.2, 3.3, 3.8], [
        ["하이퍼파라미터", "DQN", "PPO"],
        ["네트워크 · γ", "MLP 256×256 · 0.995", "MLP 256×256 (공유) · 0.995"],
        ["학습률 (기본)", "1e-4", "3e-4"],
        ["탐험", "ε 감소 구간 = 전체 스텝의 30%", "엔트로피 계수 0.01"],
        ["배치", "버퍼 200k, 배치 256, 전이 16개마다 업데이트", "env당 256스텝, 4 epoch, 미니배치 512, GAE λ 0.95"],
        ["안정화", "타깃 복사 2,000 업데이트마다, grad clip 10", "value 계수 0.5, grad clip 0.5, advantage 정규화"],
        ["공통", "4M 스텝, 병렬 로비 8개, GPU(RTX 4060)", "4M 스텝, 병렬 로비 8개, GPU(RTX 4060)"],
    ], size=14, row_h=0.42)

    # 14. 실험 셋업 ---------------------------------------------------------
    s = d.new("실험 셋업: 41개 run × 4M 스텝, 1000판 평가, 시드 단위 95% CI", "5 · 실험 셋업")
    table(s, MX, TOP, 7.1, [1.2, 4.6, 0.8], [
        ["그룹", "내용 (×시드 수)", "run"],
        ["main", "DQN · PPO 랭커식 보상 ×5", "10"],
        ["reward", "DQN 대칭 LP ×5", "5"],
        ["lobby-gen", "DQN 랜덤 로비 학습 ×3", "3"],
        ["hp-min", "PPO 엔트로피 0.03 · 0.05 ×3, DQN ε 감소 0.1 ×3", "9"],
        ["hp-extra", "PPO lr 1e-4 · 1e-3 ×3, DQN lr 3e-4 ×3, DQN ranker_centered ×5", "14"],
        ["합계", "모두 1회 시도로 성공 (학습 6시간 3분, 4개 동시)", "**41**"],
    ], size=14, row_h=0.55, col_align=[None, None, PP_ALIGN.CENTER])
    card(s, 7.95, TOP, 4.83, 5.15, "평가 지표와 방법", [
        ("-", "**평균 등수** (1 = 최고, 로비 평균 4.5)"),
        ("-", "**4등 이내**(순방) · **1등** · **7·8등** 비율 — 랭커 목표와 1:1 대응"),
        ("-", "기본 로비 1000판, 판 seed 12345–13344를 모든 정책이 공유, greedy"),
        ("-", "95% CI: 시드 ≥ 2면 시드별 값의 t-CI (시드 3개는 t = 4.30), 봇은 판 단위"),
        ("-", "**두 CI가 겹치면 '뚜렷하지 않다'**고 쓴다"),
        ("-", "행동 분석: 결정 로그 + 같은 판 재실행(결정 시점 경합·제시 증강)"),
    ], size=14)
    text(s, MX, 5.6, 7.1, 1.0, "기준선: 각 규칙 봇을 에이전트 자리에 넣은 같은 1000판. 로비 변형 평가: 리롤봇만 / 4코봇만 / 빠른고밸류봇만 / 랜덤 로비.",
         size=13, color=MUTED, margin=0)

    # ---- 결과 슬라이드 공통: 그림 + 핵심 수치 + 해석
    def result(title, tag, fig, nums, interp, fig_h=3.1, wide=True, side_w=5.0, note=None):
        s = d.new(title, tag)
        if wide:
            _, (px, py, pw_, ph) = picture(s, FIG / fig, MX, TOP - 0.05, CW, fig_h)
            y = py + ph + 0.12
            nw = 5.35
            box(s, MX, y, nw, SH - 0.45 - y, fill=PANEL)
            text(s, MX + 0.15, y + 0.06, nw - 0.3, 0.32, "핵심 수치", size=15, bold=True, color=GOLD, margin=0)
            text(s, MX + 0.15, y + 0.4, nw - 0.3, SH - 0.9 - y, nums, size=14, space_after=2, margin=0)
            text(s, MX + nw + 0.25, y + 0.06, CW - nw - 0.25, 0.32, "해석", size=15, bold=True, color=GOLD, margin=0)
            text(s, MX + nw + 0.25, y + 0.4, CW - nw - 0.25, SH - 0.9 - y, interp, size=14, space_after=3, margin=0)
        else:
            fw = CW - side_w - 0.3
            picture(s, FIG / fig, MX, TOP - 0.05, fw, SH - 0.65 - TOP, align="left")
            x0 = MX + fw + 0.3
            box(s, x0, TOP - 0.05, side_w, 2.25, fill=PANEL)
            text(s, x0 + 0.15, TOP + 0.03, side_w - 0.3, 0.35, "핵심 수치", size=15, bold=True, color=GOLD, margin=0)
            text(s, x0 + 0.15, TOP + 0.4, side_w - 0.3, 1.75, nums, size=14, space_after=3, margin=0)
            text(s, x0, TOP + 2.35, side_w, 0.35, "해석", size=15, bold=True, color=GOLD, margin=0)
            text(s, x0, TOP + 2.72, side_w, SH - 0.6 - TOP - 2.72, interp, size=14, space_after=4, margin=0)
        if note:
            notes(s, note)
        return s

    # 15. 학습 곡선
    result("학습 곡선: DQN은 4M 스텝에도 개선 중, PPO는 2M 이후 평탄", "6 · 결과 — 학습 곡선",
           "fig_learning_curves.png",
           [("-", "DQN 4M: **3.46 ± 0.29**등 (3.6M 3.70 → 4.0M 3.46)"),
            ("-", "PPO 4M: 3.90 ± 0.77등"),
            ("-", "체크포인트마다 200판, 시드 5개")],
           [("-", "DQN은 학습 끝까지 개선 중이다. 학습량을 늘리면 더 나아질 여지가 있다(한계)."),
            ("-", "PPO는 2M 이후 3.9–4.3등 사이에서 거의 평탄하다."),
            ("-", "시드별 4M 체크포인트는 3.30–4.89등으로 넓게 퍼진다. PPO 성적은 시드마다 고정된 라인으로 거의 정해진다(슬라이드 24)."),
            ], wide=False, side_w=5.0)

    # 16. 에이전트 vs 봇
    result("DQN은 최강 봇보다 평균 등수가 좋다 — 1등 비율은 그 봇의 절반", "6 · 결과 — 알고리즘·봇 비교",
           "fig_main_bars.png",
           [("-", "DQN **3.551 ± 0.240** · 순방 71.5% · 1등 12.2% · 7·8등 8.9%"),
            ("-", "PPO 3.962 ± 0.631 · 61.1% · 11.0% · 12.6%"),
            ("-", "빠른고밸류봇 4.027 ± 0.155 · 57.2% · **23.5%** · 24.1%")],
           [("-", "DQN vs 최강 봇: CI가 겹치지 않는다(봇 CI는 판 단위라 더 좁다). DQN은 '꾸준한 순방형', 봇은 '고점·저점형'이라 **'봇보다 낫다'는 평균 등수·순방·7·8등 기준으로만** 쓴다."),
            ("-", "DQN vs PPO: 평균 등수·1등 비율 모두 CI가 겹쳐 **뚜렷하지 않다**. 뚜렷한 차이는 시드 분산(DQN 3.29–3.74, PPO 3.28–4.67)이다. PPO는 최강 봇 수준이다.")])

    # 17. 연구 질문 판정 표
    s = d.new("연구 질문 판정: DQN은 부분적으로 적응했고, PPO는 적응하지 않았다", "6 · 결과 — RQ1 판정")
    table(s, MX, TOP - 0.05, CW, [3.1, 4.9, 3.1], [
        ["근거 (결정 시점 분석)", "DQN (시드 5)", "PPO (시드 5)"],
        ["증강 → 라인: 리롤 도우미 획득 전후 이중차분", "**+9.7 ± 6.1%p** (시드 4개 모두 양수). 획득 전 초과분 +3.5 ± 3.8%p ≈ 0 → 역인과 아님", "+4.3 ± 9.7%p, 뚜렷하지 않음"],
        ["증강 → 라인: 리롤 뭉치", "+0.9 ± 4.2%p, 근거 없음", "+1.7 ± 3.6%p, 근거 없음"],
        ["아이템 → 캐리 유형 (첫 회전초밥 전, 무작위 재료)", "AP 재료 우세 시 AP 캐리 **+28.2 ± 8.2%p** (5/5 시드 양수)", "시드마다 AP 또는 AD 고정 (0%p)"],
        ["경합 → 캐리 유형 (5-1, 덜 붐비는 AD/AP)", "AP 붐빌 때 65.2%, AD 붐빌 때 76.3% — **둘 다 50% 초과**", "시드마다 한쪽 고정"],
        ["경합 → 라인 종류 (랜덤 로비 평가, 5-1 기울기)", "−0.3 ± 0.9%p / 경합 1명, 반응 없음 (랜덤 로비 학습 DQN은 슬라이드 20)", "−0.0 ± 0.0%p, 반응 없음"],
        ["위험 관리 (증강 등급 합 ≥3 vs ≤1)", "1등 12.0% vs 13.4%, 뚜렷하지 않음 → 학습 안 됨", "학습 안 됨"],
    ], size=14, row_h=0.62, highlight={1: RGBColor(0xE6, 0xF0, 0xFB), 3: RGBColor(0xE6, 0xF0, 0xFB), 4: RGBColor(0xE6, 0xF0, 0xFB)})
    text(s, MX, 6.0, CW, 0.85, [
        ("-", "증강 효과는 **4/5 시드**다. s1은 리롤 도우미를 600번 제시받고 한 번도 고르지 않아(획득 2판) 시드 CI에서 뺐다. 저장한 '최고 DQN'(s1)이 바로 이 시드다."),
        ("-", "기본 로비는 봇 구성이 고정이라 같은 라인 종류의 경합 수가 거의 같다(5-1, 4,988판 중 4,983판). 그래서 라인 종류 수준은 랜덤 로비에서 따로 평가했다."),
    ], size=13, color=MUTED, margin=0, space_after=3)

    # 18. 결정 시점 조건부
    result("DQN은 리롤 도우미를 얻은 '뒤에' 리롤 라인으로 옮긴다", "6 · 결과 — 증강·아이템 조건부 행동",
           "fig_decision_time_conditioning.png",
           [("-", "DQN 획득 전 71.9% (미획득 68.3%) → 획득 후 **87.2%** (미획득 74.0%)"),
            ("-", "이중차분 **+9.7 ± 6.1%p**, 시드별 +4.7 / +9.1 / +11.2 / +13.7%p"),
            ("-", "리롤 뭉치 +0.9 ± 4.2%p · PPO 리롤 도우미 +4.3 ± 9.7%p")],
           [("-", "획득 전에는 미획득 판과 구별되지 않으므로 '라인을 먼저 정하고 증강을 골랐다'(역인과)로 설명되지 않는다."),
            ("-", "3차 파일럿의 '보유 시 리롤 55% vs 18%'(최종 보유 기준, 시드 1)보다 효과는 작다(+10%p). 리롤 뭉치 효과는 재현되지 않았다."),
            ("-", "관찰 연구라 '그 증강을 고르는 판'의 선택 편향을 완전히 없애지는 못한다.")])

    # 19. 아이템·경합
    result("DQN은 아이템과 경합에 맞춰 AD/AP 캐리를 고른다", "6 · 결과 — 아이템·경합",
           "fig_contention.png",
           [("-", "무작위 재료가 AP 쪽이면 AP 캐리 **+28.2 ± 8.2%p** (2-1 이후 전체 +55.0 ± 12.0%p)"),
            ("-", "5-1 고른 라인의 경합 **0.75 ± 0.11명** vs 다른 5개 라인 1.22 ± 0.03명"),
            ("-", "PPO 0.92 ± 0.24 vs 1.19 ± 0.05명, 뚜렷하지 않음")],
           [("-", "규칙 봇은 '보유 재료가 많은 쪽' 규칙 때문에 AD 쪽에 쏠린다(덜 붐비는 쪽 선택 AP 붐빌 때 66–75%, AD 붐빌 때 30–48%)."),
            ("-", "DQN은 어느 쪽이 붐비든 덜 붐비는 쪽을 50%보다 많이 골랐다 → 'AP를 늘 고르는 고정 선호'로 설명되지 않는다."),
            ("-", "여기서 확인한 경합 반응은 캐리 유형(AD/AP) 수준이다. 라인 종류 수준은 다음 슬라이드.")])

    # 20. 라인 종류 경합 (랜덤 로비, summary §8) — 그림이 촘촘해 크게 싣는다
    s = d.new("라인 종류 경합에는 반응하지 않는다 — 랜덤 로비 학습 DQN만 약한 신호",
              "6 · 결과 — 라인 종류 경합 (랜덤 로비 1000판)")
    fw = 8.25
    _, (px, py, pw_, ph) = picture(s, FIG / "fig_kind_contention.png", MX, TOP - 0.05, fw, 4.2, align="left")
    x0 = MX + fw + 0.25
    box(s, x0, TOP - 0.05, CW - fw - 0.25, ph, fill=PANEL)
    text(s, x0 + 0.15, TOP + 0.03, CW - fw - 0.55, 0.32, "핵심 수치 (5-1 기울기)", size=15, bold=True, color=GOLD, margin=0)
    text(s, x0 + 0.15, TOP + 0.42, CW - fw - 0.55, ph - 0.5, [
        "기울기 = 같은 종류 경쟁자 1명당 그 종류를 고를 확률 변화(%p), 종류 고정효과",
        ("-", "DQN 기본 학습 −0.3 ± 0.9"),
        ("-", "PPO 기본 학습 −0.0 ± 0.0"),
        ("-", "DQN 랜덤 학습 **−1.9 ± 3.0** (3/3 음수; s0 −2.8, s1 −2.5는 판 단위 구간이 0 제외)"),
        ("-", "3-2(외생적): DQN 기본 −0.2 · PPO +0.5 · DQN 랜덤 −0.8"),
    ], size=14, space_after=4, margin=0)
    y = py + ph + 0.12
    text(s, MX, y, CW, SH - 0.45 - y, [
        ("-", "기본 로비 학습 DQN·PPO는 라인 종류 수준의 경합 반응을 **배우지 않았다**. 3차 파일럿(시드 1)의 '리롤 경합 0–1명 51% → 4명+ 38%'는 재현되지 않았다."),
        ("-", "랜덤 로비 학습 DQN은 두 시드에서 리롤 선택이 54% → 27%, 67% → 42%로 줄지만 조건 CI가 0을 포함해 **'뚜렷하다'고 쓰지 않는다**. 5-1 경합 수에는 생존 여부가 섞여 일부는 역인과일 수 있다."),
    ], size=14, space_after=3, margin=0)

    # 20. 증강 선택
    result("증강 선호는 두 알고리즘이 비슷하다 — 리롤 도우미만 시드별로 갈린다", "6 · 결과 — 증강 선택",
           "fig_augment_choice.png",
           [("-", "많이 고름: 패배의 미학 94–96%, 상징 78–80%, 약화 64–66%"),
            ("-", "거의 안 고름: 이자 확장 1%, 큰 그림·전리품 8–12%"),
            ("-", "리롤 도우미 PPO: 리롤 고정 시드 92–99%, 4코 고정 시드 0–4%")],
           [("-", "PPO의 증강 선택은 고정 라인을 따른 결과다(라인 → 증강)."),
            ("-", "DQN에서 '현재 라인이 리롤일 때 vs 아닐 때'의 리롤 도우미 선택률 차이는 +13.5 ± 30.8%p로 뚜렷하지 않다. DQN이 라인을 먼저 정하고 증강을 고른다는 근거는 약하다."),
            ("-", "패배의 미학 선호는 밸런스 검증과 맞는다(강제 시 3.57등으로 가장 강한 증강).")],
           wide=False, side_w=5.2)

    # 21. 보상 비교
    s = result("보상 모양은 결과를 바꾸지 않았다 — 차이는 시드 간 차이 안", "6 · 결과 — 보상 비교 (RQ3)",
               "fig_reward_ablation.png",
               [("-", "랭커식 **3.551 ± 0.240** · 1등 12.2% · 7·8등 8.9% · 연패 73%"),
                ("-", "대칭 LP 3.416 ± 0.192 · 14.5% · 7.3% · 67%"),
                ("-", "ranker_centered 3.516 ± 0.355 · 13.0% · 7.4% · 77%")],
               [("-", "모든 지표에서 차이가 **뚜렷하지 않다**. 예상(비대칭 → 7·8등 감소, 연패 증가)은 지지되지 않았다. 점추정은 오히려 대칭 LP의 7·8등이 가장 낮다."),
                ("-", "연패 운영 사용률은 보상보다 시드에 따라 크게 다르다(랭커식 시드별 40–100%)."),
                ("-", "위험 관리도 학습되지 않았다: 초반 파워 하위·상위 판의 연패 라운드 1.32 vs 1.36으로 같다.")])

    # 22. 하이퍼파라미터
    s = d.new("시험한 하이퍼파라미터는 평균 등수를 뚜렷하게 바꾸지 않았다", "6 · 결과 — 하이퍼파라미터")
    _, (px, py, pw_, ph) = picture(s, FIG / "fig_hparams.png", MX, TOP - 0.05, CW, 2.8)
    y = py + ph + 0.15
    table(s, MX, y, 8.2, [2.55, 0.75, 4.9], [
        ["설정 (굵게 = 기본값)", "시드", "평균 등수"],
        ["DQN ε 감소 **0.3** / 0.1", "5 / 3", "3.551 ± 0.240 / 3.484 ± 0.473"],
        ["DQN lr **1e-4** / 3e-4", "5 / 3", "3.551 ± 0.240 / 4.027 ± 0.301"],
        ["PPO ent **0.01** / 0.03 / 0.05", "5/3/3", "3.962 ± 0.631 / 4.180 ± 1.906 / 3.941 ± 0.545"],
        ["PPO lr 1e-4 / **3e-4** / 1e-3", "3/5/3", "4.561 ± 1.795 / 3.962 ± 0.631 / 3.851 ± 1.085"],
    ], size=14, row_h=0.44, col_align=[None, PP_ALIGN.CENTER, None])
    text(s, MX + 8.45, y, CW - 8.45, SH - 0.45 - y, [
        ("-", "모든 비교에서 CI가 겹친다. DQN lr 3e-4만 **1등 비율이 뚜렷하게 낮다**(5.4 ± 3.1% vs 12.2 ± 2.6%)."),
        ("-", "DQN 기본값(lr 1e-4, ε 감소 0.3)이 무난했다."),
        ("-", "PPO는 시드 3개(t = 4.30)에 시드마다 다른 국소 최적이 겹쳐 CI가 매우 넓다."),
    ], size=14, space_after=5, margin=0)

    # 23. PPO 붕괴
    result("PPO 붕괴: 엔트로피·학습률을 올려도 17개 run 모두 한 라인에 고정", "6 · 결과 — PPO 붕괴",
           "fig_ppo_entropy.png",
           [("-", "PPO 17 run 모두 1000판의 **96.9% 이상**을 한 라인으로 끝냄"),
            ("-", "쓰는 라운드 행동 수 7.2 → 17.0 (ent 0.05) / 22.3 (lr 1e-3)개"),
            ("-", "DQN은 run마다 4–6개 라인, 최다 라인 36–63%")],
           [("-", "늘어난 것은 레벨업·리롤 같은 세부 행동이고 라인은 그대로 하나다. 연패 운영도 17개 중 1개 run만 썼다."),
            ("-", "고정 라인은 시드마다 다르다(리롤-AP 6, 4코-AP 5, 리롤-AD 3, 4코-AD 3). 4코 고정 8개 중 7개는 3.28–3.84등, 리롤 고정 9개는 4.00–4.67등 → **PPO의 시드 분산 = 어느 국소 최적에 빠졌는가**."),
            ("-", "'PPO 일반'이 아니라 '이 구현·설정의 PPO' 결과로 읽어야 한다.")])

    # 24. 로비 일반화
    s = d.new("로비 일반화: 새 로비에서도 좋지만, 랜덤 로비 학습의 이점은 보이지 않았다", "6 · 결과 — 로비 일반화")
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
        ("-", "모든 로비에서 두 학습 조건의 CI가 겹친다 → **뚜렷하지 않다**. 점추정은 다섯 로비 모두 기본 로비 학습이 0.10–0.34등 좋다."),
        ("-", "기본 로비로 학습한 DQN은 처음 보는 로비에서도 로비 평균(4.5)보다 크게 좋다(2.85–3.88) → 기본 로비 성적이 '로비 암기'만은 아니다."),
        ("-", "랜덤 로비 학습의 이점은 4M 스텝·시드 3개로는 보이지 않았다. 분포가 넓어져 같은 스텝에서 덜 수렴했을 수 있다."),
        ("-", "로비마다 봇 구성이 달라 로비끼리의 절대 등수는 비교하지 않는다."),
    ], size=14, space_after=5, margin=0)

    # 25. 리플레이 뷰어
    s = d.new("리플레이 뷰어: 학습된 정책의 한 판을 브라우저에서 재생한다", "7 · 리플레이 뷰어")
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
        ("-", "실행: **viewer/index.html**을 브라우저로 연다 (외부 라이브러리 없음, file://로 동작). 기록: uv run python scripts/record_game.py --policy <model.pt> --seed N --out viewer/replays/<이름>.js"),
        ("-", "기물(역할 = 도형, 코스트 = 색), 골드·체력·보드 파워·승률·피해는 모두 시뮬레이터 기록 값 그대로다. 샘플 리플레이 4개: DQN 1위 판, DQN 연패 운영 후 롤다운, 리롤 도우미 직후 리롤 전환(s3), PPO 비교."),
    ], size=14, space_after=5, margin=0)

    # 26. 결론 (어두운 배경) ------------------------------------------------
    s = d.new("결론: 환경 설계가 RL 결과를 좌우했다", "8 · 토의와 결론", dark=True)
    verdicts = [
        ("RQ1 적응", "DQN 부분적으로 예", "아이템·경합 → 캐리 5/5 시드, 리롤 도우미 → 라인 4/5 시드. PPO는 아니오(모든 run 한 라인)."),
        ("RQ2 봇 대비", "DQN 3.55 < 4.03등", "평균 등수·순방·7·8등 기준. 1등 비율은 최강 봇의 절반. PPO는 최강 봇 수준."),
        ("RQ3 보상", "효과 보이지 않음", "랭커식·대칭·centered 차이가 시드 간 차이 안. 위험 관리도 학습 안 됨."),
    ]
    vw = (CW - 0.6) / 3
    for i, (q, a, dsc) in enumerate(verdicts):
        x0 = MX + i * (vw + 0.3)
        box(s, x0, TOP, vw, 2.25, fill=INK2)
        text(s, x0 + 0.18, TOP + 0.12, vw - 0.36, 0.35, q, size=14, bold=True, color=GOLD, margin=0)
        text(s, x0 + 0.18, TOP + 0.48, vw - 0.36, 0.5, a, size=21, bold=True, color=WHITE, margin=0)
        text(s, x0 + 0.18, TOP + 1.05, vw - 0.36, 1.15, dsc, size=14, color=LINE, margin=0)
    text(s, MX, 4.0, CW, 0.4, "배운 점", size=18, bold=True, color=GOLD, margin=0)
    text(s, MX, 4.45, CW, 2.4, [
        ("-", "**봇끼리 균형 ≠ 학습 정책에게 균형.** 1차 환경은 게이트를 통과했지만 지배 전략이 있었다. 원인(레벨 = 기물 수)을 찾아 공식을 고친 뒤에야 조건부 행동이 나타났다."),
        ("-", "**PPO는 국소 최적에 갇혔다.** 시드마다 다른 한 라인에 고정됐고 엔트로피·학습률로 풀리지 않았다. 같은 환경에서 DQN은 4–6개 라인을 썼다."),
        ("-", "**시드 1개 파일럿의 결론은 다중 시드에서 약해진다.** 리롤 뭉치 효과는 재현되지 않았고, 리롤 도우미 효과는 결정 시점 기준으로 더 작게 재현됐다."),
    ], size=15, color=WHITE, space_after=6, margin=0)

    # 27. 한계와 개선 --------------------------------------------------------
    s = d.new("한계와 개선 방향", "8 · 토의와 결론")
    cw = (CW - 0.3) / 2
    card(s, MX, TOP, cw, 5.25, "한계", [
        ("-", "**시드 수**: hp·lobby-gen은 3개(t = 4.30). PPO는 시드 5개로도 ±0.63등"),
        ("-", "**봇 의존**: 상대는 고정 규칙 봇. 사람·다른 학습 정책 상대 성능은 모름"),
        ("-", "**경합 검증 범위**: 라인 종류 수준은 랜덤 로비 평가로만, 랜덤 로비 학습 시드 3개라 CI가 넓음"),
        ("-", "**관찰 연구**: 증강 선택 편향을 이중차분이 완전히 없애지 못함"),
        ("-", "**추상화**: 기물 6역할, 최대 L9, 합성 없음, BT 전투 — 결론은 이 시뮬레이터 안에 한정"),
        ("-", "**학습량**: DQN은 4M에서도 개선 중, 평가는 greedy만"),
        ("-", "**밸런스**: 고밸류봇 게이트 미달, 이자 확장만 약함"),
    ], size=14)
    card(s, MX + cw + 0.3, TOP, cw, 5.25, "개선 방향", [
        ("-", "**개입 실험**: 같은 판 상태에서 리롤 도우미 유무만 바꿔 인과를 직접 확인"),
        ("-", "랜덤 로비 학습 시드를 5개 이상으로 늘려 **라인 종류 경합** 반응(현재 3개 중 2개 시드)의 재현 확인"),
        ("-", "**PPO 붕괴 대응**: 엔트로피 스케줄, 라인 선택 별도 헤드, 상대 풀(과거 자기 정책), 탐색 보너스"),
        ("-", "DQN 6–8M 스텝 연장과 시드 추가 (보상 비교에는 시드가 더 필요)"),
        ("-", "학습 정책을 상대로 넣는 **자기 대전 평가**"),
        ("-", "환경: 학습된 전투 예측기로 BT 대체, 기물 수에 초선형인 Lanchester형 파워, MetaTFT 통계 기반 보정"),
    ], size=14)

    # 28–29. 참고문헌 ----------------------------------------------------------
    s = d.new("참고문헌 (1/2) — 알고리즘과 선행 사례", "참고문헌")
    text(s, MX, TOP - 0.05, CW, 5.4, [
        "[1] Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529–533.",
        "[2] van Hasselt, Guez & Silver (2016). Deep reinforcement learning with double Q-learning. AAAI-16. arXiv:1509.06461",
        "[3] Schulman et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347",
        "[4] Huang & Ontañón (2020). A closer look at invalid action masking in policy gradient algorithms. arXiv:2006.14171 (FLAIRS-35, 2022)",
        "[5] Schulman et al. (2015). High-dimensional continuous control using generalized advantage estimation. arXiv:1506.02438",
        "[6] Ma & Wang (2026). Build, Don't Play. arXiv:2610.33845 — 미심사 프리프린트, 서지 재확인 안 함",
        "[7] silverlight6. TFTMuZeroAgent (GitHub) — 학습 알고리즘·성능 수치 미기재",
        "[8] Cao (2023). Machine Learning: Simulating Teamfight. GDC 2023 (Riot Games) — 초록만 확인",
        "[9] hubkrieb. tft-round-prediction (GitHub, TFT Set 16 라운드 승패 예측)",
        "[10] Ludus (GitHub, EAAI 2022) — 논문 서지 미확인",
        "[11] Schmidt et al. (2019) arXiv:1912.07557; Zap et al. (2019) arXiv:1905.02005; Fernando et al. (2025) arXiv:2510.24515 — 순위 보상 관련, 초록 수준",
    ], size=14, space_after=5, margin=0)
    text(s, MX, 6.55, CW, 0.35, "전체 서지·URL과 확인 수준: docs/related_work.md §5", size=12, color=MUTED, margin=0)

    s = d.new("참고문헌 (2/2) — 게임 수치 출처", "참고문헌")
    text(s, MX, TOP - 0.05, CW, 5.4, [
        "[13] Riot Games. Teamfight Tactics Patch 19.1 Notes (2026-12-01)",
        "[14] Riot Games. Roles Revamped and Item Changes (Set 15, 2025-07-15)",
        "[15] Riot Games. Patch 17.1 / 17.2 Notes (증강 등급 분포)",
        "[16] Riot Games. Patch 13.12 / 14.5 / 18.1 / 18.6 Notes",
        "[17] Riot Games Support. Teamfight Tactics Ranked FAQ",
        "[18] tftflow — Set 18·19 상점 확률·풀·XP 표, 피해 계산기",
        "[19] TFT Ninja — 스테이지, 경제, 피해 계산, LP, 별 수준, 기물 풀, 전략 가이드",
        "[20] TFTSense — 게임 길이, 경제, 연승·연패, 레벨링, 리롤, 체력 관리",
        "[21] SenseOS — 라운드·스테이지, 레벨별 XP, 증강   ·   [22] TFTComps/Blitz — 레벨링 가이드",
        "[23] tactics.tools — Set 19 아이템·증강   ·   [24] metabot — 아이템 조합표",
        "[25] League of Legends Wiki — TFT 경험치·골드 (일부는 검색 요약으로만 확인)",
        "[26] MetaTFT 앱 안내, Mobalytics 회전초밥 가이드 — 검색 요약만",
    ], size=14, space_after=5, margin=0)
    text(s, MX, 6.55, CW, 0.35, "[12] Stanescu et al. (2015, AIIDE)은 정확한 제목·저자 미확인이라 목록에서 뺐다. 조사 원문: docs/research/r1–r4",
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
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.out)
    if not args.check:
        out.parent.mkdir(parents=True, exist_ok=True)
        d = build()
        d.prs.save(str(out))
        print(f"저장: {out}")
        for i, (_, t) in enumerate(d.slides, 1):
            print(f"  {i:2d}. {t or '표지'}")
    sys.exit(1 if check(out) else 0)


if __name__ == "__main__":
    main()
