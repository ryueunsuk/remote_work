"""AI 낙상 감지 V16 발표자료 생성 (ddd1.jpg 템플릿 스타일, 글꼴 22~38pt)."""

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
ENGINE_DIR = BASE_DIR.parent
EVENT_DIR = ENGINE_DIR / "outputs" / "fall_events"

OUTPUT_PATH = BASE_DIR / "AI_낙상감지_V16_발표.pptx"

# 2. 디자인 설정 (템플릿 색상)
FONT = "맑은 고딕"
MIN_PT, MAX_PT = 22, 38

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK2 = RGBColor(0xB4, 0xBF, 0xCC)
CYAN = RGBColor(0x1E, 0xA7, 0xE8)
CYAN_L = RGBColor(0x6C, 0xC8, 0xF2)
ORANGE = RGBColor(0xE7, 0x66, 0x24)
PANEL = RGBColor(0x0B, 0x14, 0x22)
PANEL2 = RGBColor(0x14, 0x1F, 0x2E)
GRAY = RGBColor(0x33, 0x39, 0x42)
GRAY2 = RGBColor(0x4A, 0x52, 0x5E)
LINE = RGBColor(0x2A, 0x3A, 0x50)
DARK = RGBColor(0x05, 0x09, 0x0F)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

page_no = 1


# ==========================================
# 3. 공통 함수
# ==========================================
def clamp(size):

    # 발표자료 글꼴 크기 제한
    return max(MIN_PT, min(MAX_PT, size))


def set_font(run, size, bold=False, color=WHITE):

    run.font.size = Pt(clamp(size))
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = FONT

    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)


def text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.1, space_after=4):
    """lines: [(문자열, 크기, 굵기, 색상), ...] 또는 문자열"""

    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)

    if isinstance(lines, str):
        lines = [(lines, 24, False, WHITE)]

    for i, line in enumerate(lines):

        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)

        # 한 줄 안에서 여러 서식 지원: [(text, size, bold, color), ...]
        parts = line if isinstance(line, list) else [line]

        for part in parts:
            content, size, bold, color = (list(part) + [24, False, WHITE])[:4]
            run = p.add_run()
            run.text = content
            set_font(run, size, bold, color)

    return box


def rect(slide, x, y, w, h, fill=PANEL, line=None, shape=MSO_SHAPE.RECTANGLE,
         radius=None):

    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))

    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill

    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)

    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius

    s.shadow.inherit = False

    return s


def background(slide, name):

    slide.shapes.add_picture(
        str(ASSET_DIR / name), 0, 0, prs.slide_width, prs.slide_height
    )


def header(slide, section, title):
    """템플릿 상단: ■ 섹션명 ■■■ + 굵은 제목"""

    rect(slide, 0.6, 0.47, 0.2, 0.2, CYAN)
    text(slide, 0.88, 0.3, 6, 0.5, [(section, 22, False, INK2)])

    # 섹션명 뒤 작은 사각형 3개 (한글 폭 기준 위치 추정)
    width = sum(0.31 if ord(c) > 0x1100 else 0.15 for c in section)
    for i in range(3):
        rect(slide, 1.15 + width + i * 0.27, 0.5, 0.15, 0.15,
             CYAN if i == 0 else RGBColor(0x14, 0x6E, 0xA8))

    text(slide, 0.58, 0.8, 12, 0.8, [(title, 36, True, WHITE)])


def footer(slide):

    global page_no
    page_no += 1

    text(slide, 12.0, 6.85, 1.0, 0.5, [(f"{page_no:02d}", 22, False, GRAY2)],
         align=PP_ALIGN.RIGHT)


def content_slide(section, title):

    slide = prs.slides.add_slide(BLANK)
    background(slide, "bg_content.jpg")
    header(slide, section, title)
    footer(slide)

    return slide


def banner(slide, y, sub, main, h=1.15):
    """템플릿의 회색 그라데이션 강조 띠"""

    s = rect(slide, 0, y, 13.333, h, GRAY)
    s.fill.gradient()
    s.fill.gradient_angle = 0
    stops = s.fill.gradient_stops
    stops[0].color.rgb = RGBColor(0x2A, 0x2F, 0x37)
    stops[1].color.rgb = RGBColor(0x45, 0x4B, 0x55)

    lines = []
    if sub:
        lines.append((sub, 22, False, INK2))
    lines.append((main, 28, True, WHITE))

    text(slide, 0.5, y, 12.3, h, lines, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, space_after=0)


def pill(slide, x, y, w, label, fill=CYAN, color=WHITE, h=0.5):

    s = rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    text(slide, x, y, w, h, [(label, 22, True, color)],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

    return s


def arrow_circle(slide, cx, cy, d=0.6):
    """템플릿의 파란 원형 화살표"""

    rect(slide, cx - d / 2, cy - d / 2, d, d, CYAN, shape=MSO_SHAPE.OVAL)
    tri = rect(slide, cx - d * 0.14, cy - d * 0.2, d * 0.36, d * 0.4, WHITE,
               shape=MSO_SHAPE.ISOSCELES_TRIANGLE)
    tri.rotation = 90


def picture(slide, path, x, y, w=None, h=None):

    kwargs = {}
    if w is not None:
        kwargs["width"] = Inches(w)
    if h is not None:
        kwargs["height"] = Inches(h)

    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


def table(slide, x, y, w, rows, col_w, row_h=0.62, highlight=None, size=24):

    shape = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(x), Inches(y),
        Inches(w), Inches(row_h * len(rows))
    )
    tbl = shape.table

    # 기본 표 스타일 제거
    tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
    tbl_pr.set("firstRow", "0")
    tbl_pr.set("bandRow", "0")

    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)

    for i, row in enumerate(rows):

        tbl.rows[i].height = Inches(row_h)

        for j, value in enumerate(row):

            cell = tbl.cell(i, j)
            cell.fill.solid()

            if i == 0:
                cell.fill.fore_color.rgb = RGBColor(0x14, 0x6E, 0xA8)
            elif i == highlight:
                cell.fill.fore_color.rgb = RGBColor(0x1B, 0x3B, 0x5C)
            else:
                cell.fill.fore_color.rgb = PANEL if i % 2 else PANEL2

            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.08)

            tf = cell.text_frame
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER

            run = p.add_run()
            run.text = str(value)
            bold = i == 0 or i == highlight
            color = CYAN_L if (i == highlight and j > 0) else WHITE
            set_font(run, size if i else 22, bold, color)

    return tbl


def problem_solution(slide, y, no, problem, solution, result=None, h=1.45):
    """문제(왼쪽) → 해결(오른쪽) 한 줄"""

    # 문제 카드
    rect(slide, 0.6, y, 5.15, h, PANEL2)
    rect(slide, 0.6, y, 0.09, h, ORANGE)
    text(slide, 0.85, y + 0.05, 4.85, h - 0.1,
         [(f"문제 {no}", 22, True, ORANGE), (problem, 24, True, WHITE)],
         anchor=MSO_ANCHOR.MIDDLE, space_after=2)

    arrow_circle(slide, 6.1, y + h / 2, 0.52)

    # 해결 카드
    rect(slide, 6.45, y, 6.3, h, RGBColor(0x0E, 0x2A, 0x44))
    rect(slide, 6.45, y, 0.09, h, CYAN)

    lines = [[("해결  ", 22, True, CYAN_L), (solution, 22, False, WHITE)]]
    if result:
        lines.append([("→  ", 22, True, CYAN_L), (result, 22, True, CYAN_L)])

    text(slide, 6.7, y + 0.05, 6.0, h - 0.1, lines,
         anchor=MSO_ANCHOR.MIDDLE, space_after=6)


# ==========================================
# 4. 슬라이드 작성
# ==========================================
def slide_cover():

    slide = prs.slides.add_slide(BLANK)
    background(slide, "bg_cover.jpg")

    text(slide, 0.75, 1.55, 7, 0.7, [("AI Vision Semi Project", 30, True, CYAN)])
    text(slide, 0.7, 2.25, 7.5, 2.6, [
        ("실시간", 38, True, WHITE),
        ("낙상 감지 시스템", 38, True, WHITE),
        ("FALL DETECTION V16", 34, False, WHITE),
    ], spacing=1.05, space_after=6)

    rect(slide, 0.78, 4.95, 0.9, 0.06, CYAN)
    text(slide, 0.75, 5.2, 7.5, 1.2, [
        ("YOLO11 · Pose · ByteTrack · Flask", 24, False, INK2),
        ("2026.12.14", 22, False, INK2),
    ])


def slide_toc():

    slide = prs.slides.add_slide(BLANK)
    background(slide, "bg_section.jpg")

    rect(slide, 0.9, 0.95, 0.5, 0.5, CYAN)
    text(slide, 0.9, 0.95, 0.5, 0.5, [("≡", 26, True, WHITE)],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text(slide, 1.6, 0.85, 6, 0.7, [("목차", 36, True, WHITE)])

    items = [
        "개요", "프로젝트 배경 및 필요성", "데이터셋 설명", "개발 환경 및 툴",
        "모델 설명 · 성능 비교", "평가 매트릭스", "문제점 및 해결책", "향후 개선",
    ]

    for i, item in enumerate(items):

        col, row = divmod(i, 4)
        x = 1.0 + col * 6.0
        y = 2.2 + row * 1.12

        rect(slide, x, y + 0.08, 0.6, 0.6, CYAN)
        text(slide, x, y + 0.08, 0.6, 0.6, [(str(i + 1), 26, True, WHITE)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        text(slide, x + 0.8, y + 0.05, 5, 0.7, [(item, 28, False, WHITE)],
             anchor=MSO_ANCHOR.MIDDLE)

    footer(slide)


def slide_overview():

    slide = content_slide("1  개요", "프로젝트 한눈에 보기")

    # 왼쪽 원형 핵심 가치 (템플릿 Key Values 구성)
    cx, cy = 3.0, 4.35
    rect(slide, cx - 2.3, cy - 2.3, 4.6, 4.6, None, line=LINE, shape=MSO_SHAPE.OVAL)
    rect(slide, cx - 1.6, cy - 1.6, 3.2, 3.2, PANEL, line=CYAN, shape=MSO_SHAPE.OVAL)
    text(slide, cx - 1.5, cy - 0.85, 3.0, 1.7, [
        ("AI 낙상 감지", 30, True, WHITE),
        ("영상 → 판단 → 알림", 22, False, CYAN_L),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    values = [
        ("탐지", "사람 · 자세 · 관절 검출", "YOLO11n 2종 · YOLO11n-Pose"),
        ("판단", "사람별 추적 · 2초 지속 판단", "ByteTrack · 상태 머신"),
        ("알림", "사고 장면 저장 · 메시지", "CSV · 카카오톡 API"),
    ]

    for i, (tag, desc, tool) in enumerate(values):

        y = 2.05 + i * 1.6
        dot_x = 5.0 if i != 1 else 5.35
        rect(slide, dot_x, y + 0.25, 0.75, 0.75, GRAY, line=CYAN, shape=MSO_SHAPE.OVAL)
        text(slide, dot_x, y + 0.25, 0.75, 0.75, [(f"0{i + 1}", 22, True, WHITE)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

        pill(slide, 6.35, y + 0.05, 1.3, tag, fill=RGBColor(0xD9, 0xDE, 0xE5),
             color=DARK)
        text(slide, 7.8, y - 0.02, 5.3, 1.4, [
            (desc, 24, True, WHITE),
            (tool, 22, False, INK2),
        ], space_after=2)


def slide_background():

    slide = content_slide("2  프로젝트 배경 및 필요성", "왜 낙상 감지인가")

    # 상단 2분할 패널 (템플릿 Major Incidents 구성)
    rect(slide, 0, 1.85, 6.6, 1.5, GRAY)
    rect(slide, 6.73, 1.85, 6.6, 1.5, RGBColor(0x0E, 0x2A, 0x44))
    text(slide, 0.4, 1.85, 5.9, 1.5, [
        ("현재 문제", 22, False, INK2), ("발견 지연 = 골든타임 상실", 28, True, WHITE)],
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text(slide, 7.0, 1.85, 6.0, 1.5, [
        ("해결 방향", 22, False, INK2), ("영상 기반 자동 감지 · 즉시 알림", 28, True, WHITE)],
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    arrow_circle(slide, 6.665, 2.6, 0.62)

    problems = [
        "혼자 있는 공간, 장시간 방치",
        "24시간 CCTV 수동 감시 한계",
        "단순 검출의 앉기 · 눕기 혼동",
    ]
    needs = [
        "사람별 자세 · 움직임 자동 분석",
        "지속 시간 기반 오경보 감소",
        "사고 장면 저장 + 즉시 알림",
    ]

    for i, (p, n) in enumerate(zip(problems, needs)):

        y = 3.75 + i * 1.0
        rect(slide, 0.6, y + 0.2, 0.14, 0.14, ORANGE)
        text(slide, 0.9, y, 5.6, 0.9, [(p, 24, False, WHITE)])
        rect(slide, 7.2, y + 0.2, 0.14, 0.14, CYAN)
        text(slide, 7.5, y, 5.6, 0.9, [(n, 24, False, WHITE)])


def slide_dataset():

    slide = content_slide("3  데이터셋 설명", "Roboflow 낙상 자세 데이터셋")

    rows = [
        ("출처", "Roboflow yolo_fall_detection v6"),
        ("라이선스", "CC BY 4.0"),
        ("원본 규모", "이미지 4,983장 · 640×640"),
        ("클래스", "Fall · Sit · Walk (3종)"),
        ("분할", "Train 70 · Valid 20 · Test 10"),
    ]

    for i, (k, v) in enumerate(rows):
        y = 1.95 + i * 0.95
        rect(slide, 0.6, y, 5.6, 0.82, PANEL2 if i % 2 else PANEL)
        text(slide, 0.8, y, 1.6, 0.82, [(k, 22, True, CYAN_L)], anchor=MSO_ANCHOR.MIDDLE)
        text(slide, 2.35, y, 3.85, 0.82, [(v, 22, False, WHITE)], anchor=MSO_ANCHOR.MIDDLE)

    rect(slide, 6.5, 1.85, 6.3, 4.85, PANEL)
    text(slide, 6.75, 1.9, 6.0, 0.6, [("클래스별 객체 수", 24, True, WHITE)])
    picture(slide, ASSET_DIR / "chart_class_dist.png", 6.75, 2.5, w=5.85)

    text(slide, 0.6, 6.75, 11, 0.55,
         [("Fall 객체 최소 → Walk 대비 2.3배 적은 불균형 구조", 22, True, ORANGE)])


def slide_cleaning():

    slide = content_slide("3  데이터셋 설명", "데이터 정제: 4,983장 → 4,444장")

    steps = [
        ("라벨 형식 혼재", "Segmentation 혼입",
         "다각형 → BBox 변환", "1,325개 변환"),
        ("중복 · 라벨 충돌", "동일 이미지 257그룹",
         "SHA-256 해시 비교", "640장 제외"),
        ("과도한 제외", "좌표만 미세 차이",
         "IoU 0.9 이상 복구", "101장 복구"),
    ]

    for i, (prob, evidence, solve, result) in enumerate(steps):

        x = 0.6 + i * 4.18
        rect(slide, x, 1.85, 3.9, 3.6, PANEL)
        rect(slide, x, 1.85, 3.9, 0.08, CYAN)

        pill(slide, x + 0.25, 2.1, 1.5, f"STEP {i + 1}", fill=RGBColor(0xD9, 0xDE, 0xE5),
             color=DARK)
        text(slide, x + 0.25, 2.7, 3.5, 1.3, [
            (prob, 26, True, WHITE),
            (evidence, 22, False, INK2),
        ], space_after=2)
        rect(slide, x + 0.25, 3.95, 3.4, 0.03, LINE)
        text(slide, x + 0.25, 4.05, 3.5, 1.4, [
            (solve, 22, False, WHITE),
            (result, 26, True, CYAN_L),
        ], space_after=2)

        if i < 2:
            arrow_circle(slide, x + 4.04, 3.65, 0.42)

    banner(slide, 5.75, "최종 학습 데이터 (dataset_ready)",
           "Train 3,033 · Valid 936 · Test 475  =  4,444장")


def slide_env():

    slide = content_slide("4  개발 환경 및 툴", "개발 환경")

    cards = [
        ("하드웨어", ["NVIDIA RTX 3060", "CUDA 12.6 · AMP 학습"]),
        ("AI 프레임워크", ["Python 3.12 · PyTorch 2.14", "Ultralytics 8.4 (YOLO11)"]),
        ("영상 · 추적", ["OpenCV 4.12", "ByteTrack 다중 객체 추적"]),
        ("서비스", ["Flask 3.1 웹 모니터링", "카카오톡 메시지 API"]),
    ]

    for i, (title, lines) in enumerate(cards):

        col, row = i % 2, i // 2
        x = 0.6 + col * 6.2
        y = 1.95 + row * 2.0

        rect(slide, x, y, 5.95, 1.75, PANEL)
        rect(slide, x + 0.3, y + 0.35, 1.05, 1.05, GRAY, line=CYAN, shape=MSO_SHAPE.OVAL)
        text(slide, x + 0.3, y + 0.35, 1.05, 1.05, [(f"0{i + 1}", 24, True, WHITE)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        text(slide, x + 1.6, y + 0.1, 4.3, 1.6,
             [(title, 26, True, CYAN_L)] + [(l, 22, False, WHITE) for l in lines],
             anchor=MSO_ANCHOR.MIDDLE, space_after=2)

    banner(slide, 6.0, None, "VS Code · Jupyter  →  학습 · 실험  →  Flask 서비스", h=0.85)


def slide_architecture():

    slide = content_slide("5  모델 설명", "시스템 구성: 3개 모델 + 추적 + 상태 판단")

    flow = [
        ("영상 입력", "웹캠 · MP4"),
        ("사람 검출", "YOLO11n"),
        ("자세 분류", "Fall YOLO11n"),
        ("결과 융합", "IoU ≥ 0.15"),
        ("관절 분석", "ROI Pose"),
        ("객체 추적", "ByteTrack"),
        ("상태 판단", "2초 지속"),
        ("저장 · 알림", "CSV · 카카오"),
    ]

    for i, (title, sub) in enumerate(flow):

        row, col = divmod(i, 4)
        x = 0.6 + col * 3.15
        y = 2.0 + row * 2.25
        accent = i in (1, 2, 4)

        rect(slide, x, y, 2.7, 1.65, RGBColor(0x0E, 0x2A, 0x44) if accent else PANEL,
             line=CYAN if accent else LINE)
        text(slide, x, y, 2.7, 1.65, [
            (title, 26, True, WHITE), (sub, 22, False, CYAN_L if accent else INK2)],
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=2)

        if col < 3:
            arrow_circle(slide, x + 2.925, y + 0.825, 0.36)

    text(slide, 0.6, 6.55, 12, 0.6, [
        [("■ ", 22, True, CYAN), ("파란 테두리: 딥러닝 모델 3종 · 나머지: 규칙 기반 처리", 22, False, INK2)]])


def slide_models():

    slide = content_slide("5  모델 설명", "모델별 역할")

    models = [
        ("사람 검출", "yolo11n.pt", ["COCO 사전학습", "person 클래스만", "conf 0.15 · 960px"]),
        ("자세 분류", "fall_yolo11n_v1", ["자체 학습 모델", "Fall · Sit · Walk", "conf 0.2 · 960px"]),
        ("관절 분석", "yolo11n-pose.pt", ["17개 관절 좌표", "상체 · 무릎 각도", "ROI 15% 여백"]),
    ]

    for i, (role, name, lines) in enumerate(models):

        x = 0.6 + i * 4.18
        rect(slide, x, 1.85, 3.9, 3.55, PANEL)
        rect(slide, x, 1.85, 3.9, 1.2, RGBColor(0x0E, 0x2A, 0x44) if i == 1 else GRAY)
        text(slide, x, 1.85, 3.9, 1.2, [(role, 22, False, INK2), (name, 24, True, WHITE)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        text(slide, x + 0.3, 3.25, 3.4, 2.1,
             [[("✓  ", 22, True, CYAN), (l, 22, False, WHITE)] for l in lines],
             space_after=8)

    banner(slide, 5.7, "자세 분류 모델 학습 설정",
           "YOLO11n 전이학습 · 50 Epoch · 640px · Batch 16 · 18분 28초")


def slide_perf_training():

    slide = content_slide("5  모델 성능 비교", "자세 분류 모델 성능: 학습 단계별")

    rows = [
        ("구분", "Precision", "Recall", "mAP50", "mAP50-95"),
        ("Epoch 1 (Valid)", "0.780", "0.687", "0.782", "0.502"),
        ("Epoch 50 (Valid)", "0.930", "0.917", "0.946", "0.704"),
        ("최종 Test", "0.936", "0.919", "0.962", "0.719"),
    ]
    table(slide, 0.6, 1.95, 12.1, rows, [3.7, 2.1, 2.1, 2.1, 2.1], row_h=0.78, highlight=3)

    stats = [
        ("0.962", "Test mAP50"),
        ("+0.217", "mAP50-95 상승폭"),
        ("2.6 ms", "이미지당 추론"),
    ]

    for i, (value, label) in enumerate(stats):
        x = 0.6 + i * 4.1
        rect(slide, x, 5.35, 3.85, 1.35, PANEL2)
        rect(slide, x, 5.35, 0.08, 1.35, CYAN)
        text(slide, x + 0.3, 5.35, 3.5, 1.35, [
            (value, 36, True, CYAN_L), (label, 22, False, INK2)],
            anchor=MSO_ANCHOR.MIDDLE, space_after=0)


def slide_perf_pipeline():

    slide = content_slide("5  모델 성능 비교", "파이프라인 구성별 속도 · 판정 비교")

    rect(slide, 0.6, 1.85, 6.6, 4.9, PANEL)
    text(slide, 0.85, 1.9, 6, 0.6, [("처리 속도 (FPS)", 24, True, WHITE)])
    picture(slide, ASSET_DIR / "chart_pipeline.png", 0.8, 2.5, w=6.25)

    rows = [
        ("구성", "Fall 판정 프레임"),
        ("Fall 단독", "399 / 399"),
        ("이중 모델", "119 / 399"),
        ("+Pose+Track", "220 / 399"),
        ("V16 전체", "DANGER 203"),
    ]
    table(slide, 7.45, 1.85, 5.3, rows, [2.5, 2.8], row_h=0.66, highlight=4, size=22)

    text(slide, 7.45, 5.2, 5.4, 1.6, [
        [("▶ ", 22, True, ORANGE), ("Fall 단독: 사물까지 Fall 판정", 22, False, WHITE)],
        [("▶ ", 22, True, CYAN), ("V16: 31.6 FPS 실시간 유지", 22, False, WHITE)],
    ], space_after=6)

    text(slide, 0.6, 6.82, 11.3, 0.5, [
        ("fall_test.mp4 399프레임 · RTX 3060 · 동일 조건 · 정답 라벨 없음", 22, False, GRAY2)])


def slide_eval_metrics():

    slide = content_slide("6  평가 매트릭스", "Test 클래스별 성능 · 혼동 행렬")

    rect(slide, 0.6, 1.8, 7.0, 4.0, PANEL)
    picture(slide, ASSET_DIR / "chart_class_metrics.png", 1.0, 1.88, h=3.85)

    rect(slide, 7.8, 1.8, 4.95, 4.0, PANEL)
    picture(slide, ASSET_DIR / "chart_confusion.png", 8.4, 1.88, h=3.85)

    banner(slide, 5.95, None, "Fall 재현율 0.91  ·  Fall ↔ Sit 혼동 4~5%", h=0.8)


def slide_eval_curve():

    slide = content_slide("6  평가 매트릭스", "학습 곡선")

    rect(slide, 0.6, 1.8, 12.15, 3.65, PANEL)
    picture(slide, ASSET_DIR / "chart_training.png", 1.15, 1.88, h=3.5)

    notes = [
        ("Epoch 50에서 최고 성능", "조기 종료 미발동 → 추가 학습 여지"),
        ("Epoch 40 이후 Train Loss 급감", "Mosaic 종료 영향 · Val 격차 확대"),
    ]

    for i, (title, sub) in enumerate(notes):
        x = 0.6 + i * 6.15
        rect(slide, x, 5.6, 6.0, 1.15, PANEL2)
        rect(slide, x, 5.6, 0.08, 1.15, CYAN)
        text(slide, x + 0.3, 5.6, 5.6, 1.15, [(title, 24, True, WHITE), (sub, 22, False, INK2)],
             anchor=MSO_ANCHOR.MIDDLE, space_after=0)


def slide_logic():

    slide = content_slide("5  모델 설명", "낙상 상태 판단 로직")

    states = [
        ("NORMAL", RGBColor(0x0A, 0xAC, 0x23), "직립 · 보행", "정상 활동"),
        ("WARNING", RGBColor(0xD2, 0x8E, 0x05), "급격한 하강", "상체 각도 ≥ 55°\n박스 비율 ≥ 1.1"),
        ("DANGER", RGBColor(0xDC, 0x3C, 0x3D), "2초 지속", "사진 · CSV 저장\n카카오 알림"),
        ("RECOVERY", CYAN, "기립 확인", "1.5초 중\n0.8초 이상 기립"),
    ]

    for i, (name, color, cond, detail) in enumerate(states):

        x = 0.6 + i * 3.2
        rect(slide, x, 2.0, 2.8, 0.9, color, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
        text(slide, x, 2.0, 2.8, 0.9, [(name, 24, True, WHITE)],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

        rect(slide, x, 3.05, 2.8, 2.2, PANEL)
        text(slide, x + 0.1, 3.1, 2.6, 2.1,
             [(cond, 24, True, WHITE)] + [(d, 22, False, INK2) for d in detail.split("\n")],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=4)

        if i < 3:
            arrow_circle(slide, x + 3.0, 2.45, 0.36)

    banner(slide, 5.6, "판단 근거",
           "YOLO 자세 + 관절 각도 + 박스 비율 + 시간 변화 결합", h=1.2)


def slide_ps_detect():

    slide = content_slide("7  문제점 및 해결책", "① 검출 단계")

    problem_solution(slide, 1.9, 1, "자동차 등 사물 Fall 오검출",
                     "사람 검출 교차 검증", "관절 4개 이상 확인 · 오검출 1건 → 0건")
    problem_solution(slide, 3.55, 2, "한 사람에 박스 2개 중복",
                     "겹침 박스 중복 제거", "IoU 0.55 · 포함 비율 0.85 기준")
    problem_solution(slide, 5.2, 3, "앉기와 낙상 혼동 (4~5%)",
                     "하강 이력 + Fall 이력 동시 확인", "어깨 20% · 골반 10% 하강 기준")


def slide_ps_track():

    slide = content_slide("7  문제점 및 해결책", "② 추적 · 판단 단계")

    problem_solution(slide, 1.9, 4, "추적 ID 변경 → 위험 상태 소실",
                     "새 ID에 DANGER 상태 1:1 이전", "LOST 박스 2초 유지 표시")
    problem_solution(slide, 3.55, 5, "관절 일시 누락 → 회복 오판",
                     "기립 증거 누적 시에만 해제", "1.5초 중 0.8초 이상 기립 확인")
    problem_solution(slide, 5.2, 6, "같은 낙상 이벤트 반복 저장",
                     "저장 플래그 + 2초 지속 확인", "이벤트당 1회 저장 · 1회 알림")


def slide_ps_system():

    slide = content_slide("7  문제점 및 해결책", "③ 웹캠 · 서비스 단계")

    problem_solution(slide, 1.9, 7, "웹캠 근접 촬영 → 하체 미검출",
                     "어깨 · 골반 중심 웹캠 규칙", "직립 이력 기반 하강 확인")
    problem_solution(slide, 3.55, 8, "프레임 누적 → 화면 지연",
                     "최신 프레임만 유지", "캡처 스레드 분리 · 640×480 축소")
    problem_solution(slide, 5.2, 9, "알림 전송 중 분석 정지",
                     "Queue + Worker 비동기 발송", "분석 루프와 알림 전송 분리")


def slide_remaining():

    slide = content_slide("8  향후 개선", "기존 프로젝트의 남은 문제점")

    issues = [
        ("웹캠 Pose 결측", "상체 각도 결측 67% · UNKNOWN 67%"),
        ("2D 각도 오판", "관절 오매칭 → 누운 자세가 3.8°로 측정"),
        ("평가 · 비교 부재", "영상 정답 라벨 없음 · YOLO11n 단일 모델"),
        ("데이터 · 학습 한계", "Fall 객체 최소 · 50 Epoch 미수렴"),
        ("유지보수 한계", "임계값 하드코딩 · 1,385줄 단일 엔진"),
    ]

    for i, (title, evidence) in enumerate(issues):

        y = 1.85 + i * 1.0
        rect(slide, 0.6, y, 7.6, 0.92, PANEL if i % 2 == 0 else PANEL2)
        rect(slide, 0.6, y, 0.08, 0.92, ORANGE)
        text(slide, 0.85, y, 7.3, 0.92, [(f"{i + 1}. {title}", 22, True, ORANGE), (evidence, 22, False, WHITE)],
             anchor=MSO_ANCHOR.MIDDLE, spacing=0.95, space_after=0)

    # 오른쪽: 실제 오판 사례 이미지
    image = EVENT_DIR / "fall_ID1_20261214_093458_522151.jpg"
    rect(slide, 8.45, 1.85, 4.3, 4.95, PANEL)
    picture(slide, image, 8.6, 2.0, w=4.0)
    text(slide, 8.6, 4.4, 4.0, 2.3, [
        ("실제 저장 이벤트", 22, True, CYAN_L),
        ("하체만 골격 인식", 22, False, WHITE),
        ("→ Body angle 3.8°", 22, False, WHITE),
    ], space_after=2)


def slide_future():

    slide = content_slide("8  향후 개선", "향후 과제")

    tasks = [
        ("데이터 · 모델", ["Fall 데이터 추가 수집 · 증강", "YOLO11s/m · YOLO26n 비교 학습"]),
        ("판단 고도화", ["관절 시계열 모델 (LSTM · ST-GCN)", "규칙 기반 판단 대체"]),
        ("평가 체계", ["영상 이벤트 정답 라벨 구축", "이벤트 정밀도 · 재현율 · 지연 측정"]),
        ("시스템", ["임계값 설정 파일 · 엔진 모듈화", "TensorRT 변환 · 다중 카메라"]),
    ]

    for i, (title, lines) in enumerate(tasks):

        col, row = i % 2, i // 2
        x = 0.6 + col * 6.2
        y = 1.9 + row * 2.45

        rect(slide, x, y, 5.95, 2.2, PANEL)
        rect(slide, x, y, 5.95, 0.08, CYAN)
        pill(slide, x + 0.3, y + 0.3, 0.9, f"0{i + 1}", fill=CYAN)
        text(slide, x + 1.4, y + 0.22, 4.4, 0.7, [(title, 26, True, WHITE)])
        text(slide, x + 0.3, y + 1.0, 5.5, 1.15,
             [[("✓  ", 22, True, CYAN), (l, 22, False, WHITE)] for l in lines], space_after=4)

    text(slide, 0.6, 6.8, 11.3, 0.5, [
        ("남은 문제점 1~5 → 과제 01~04에 대응", 22, False, GRAY2)])


def slide_end():

    slide = prs.slides.add_slide(BLANK)
    background(slide, "bg_cover.jpg")

    text(slide, 0.75, 2.2, 7, 0.7, [("Q & A", 30, True, CYAN)])
    text(slide, 0.7, 2.9, 7.5, 1.2, [("감사합니다", 38, True, WHITE)])
    rect(slide, 0.78, 4.1, 0.9, 0.06, CYAN)
    text(slide, 0.75, 4.35, 7.5, 1.2, [
        ("영상 인식에서 상황 판단으로", 24, False, INK2),
        ("상황 판단에서 자동 알림으로", 24, False, INK2),
    ])

    footer(slide)


def main():

    slide_cover()
    slide_toc()
    slide_overview()
    slide_background()
    slide_dataset()
    slide_cleaning()
    slide_env()
    slide_architecture()
    slide_models()
    slide_logic()
    slide_perf_training()
    slide_perf_pipeline()
    slide_eval_metrics()
    slide_eval_curve()
    slide_ps_detect()
    slide_ps_track()
    slide_ps_system()
    slide_remaining()
    slide_future()
    slide_end()

    prs.save(OUTPUT_PATH)

    print("=" * 50)
    print("발표자료 생성 완료")
    print("슬라이드 수 :", len(prs.slides))
    print("저장 위치 :", OUTPUT_PATH)
    print("=" * 50)


if __name__ == "__main__":
    main()

