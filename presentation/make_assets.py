"""발표자료용 배경 이미지 및 차트 생성 (ddd1.jpg 템플릿 스타일 재현)."""

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

from pathlib import Path

# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent
ENGINE_DIR = BASE_DIR.parent
PROJECT_DIR = ENGINE_DIR.parent

TEMPLATE_PATH = ENGINE_DIR / "templates" / "ddd1.jpg"
RESULTS_CSV = PROJECT_DIR / "models" / "fall_yolo11n_v1" / "results.csv"
ASSET_DIR = BASE_DIR / "assets"

ASSET_DIR.mkdir(parents=True, exist_ok=True)

SIZE = (1920, 1080)

# 2. 차트 공통 스타일 (어두운 배경용)
BG = "#0B1422"
INK = "#EFEFEF"
INK2 = "#9C9C9C"
GRID = "#303846"
BASELINE = "#4A5566"

# 검증된 다크 모드 범주형 색상 (고정 순서)
CAT = ["#338CED", "#E76624", "#00A888", "#D28E05"]

font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgun.ttf")
font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgunbd.ttf")

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "font.size": 20,
})


# ==========================================
# 3. 배경 이미지
# ==========================================
def dark_gradient(img, start, end, strength=1.0):

    h, w = img.shape[:2]

    # 왼쪽은 완전히 어둡게, 오른쪽으로 갈수록 원본 노출
    x = np.linspace(0, 1, w)
    alpha = np.clip((x - start) / (end - start), 0, 1)
    alpha = (1 - alpha) * strength

    base = np.array([13, 9, 3], dtype=np.float32)  # BGR #03090D
    alpha = alpha[None, :, None]

    return (img * (1 - alpha) + base * alpha).astype(np.uint8)


def make_backgrounds():

    template = cv2.imread(str(TEMPLATE_PATH))

    # 3-1. 표지 배경: 상단 표지에서 텍스트 영역 제거
    cover = template[0:450, 0:800]
    cover = cv2.resize(cover, SIZE, interpolation=cv2.INTER_CUBIC)
    cover = cv2.GaussianBlur(cover, (3, 3), 0)
    cover = dark_gradient(cover, 0.42, 0.68)
    cv2.imwrite(str(ASSET_DIR / "bg_cover.jpg"), cover, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # 3-2. 섹션 구분 배경: 중앙 텍스트 지우기
    divider = template[452:675, 0:398].copy()

    mask = np.zeros(divider.shape[:2], np.uint8)
    roi = divider[90:135, 95:300]
    bright = (roi.max(axis=2) > 90).astype(np.uint8) * 255
    mask[90:135, 95:300] = cv2.dilate(bright, np.ones((5, 5), np.uint8))

    divider = cv2.inpaint(divider, mask, 7, cv2.INPAINT_TELEA)
    divider = cv2.resize(divider, SIZE, interpolation=cv2.INTER_CUBIC)
    divider = cv2.GaussianBlur(divider, (9, 9), 0)
    cv2.imwrite(str(ASSET_DIR / "bg_section.jpg"), divider, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # 3-3. 본문 배경: 섹션 배경을 어둡게 처리
    content = (divider.astype(np.float32) * 0.28).astype(np.uint8)
    content = cv2.GaussianBlur(content, (21, 21), 0)
    cv2.imwrite(str(ASSET_DIR / "bg_content.jpg"), content, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print("배경 이미지 생성 완료")


# ==========================================
# 4. 차트
# ==========================================
def style_axis(ax):

    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):

    fig.savefig(ASSET_DIR / name, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def chart_class_distribution():

    classes = ["Fall", "Sit", "Walk"]
    raw = [3306, 3494, 6510]
    ready = [2784, 3477, 6499]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    x = np.arange(3)
    w = 0.36

    b1 = ax.bar(x - w / 2 - 0.01, raw, w, color="#5B6B80", label="원본")
    b2 = ax.bar(x + w / 2 + 0.01, ready, w, color=CAT[0], label="정제 후")

    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 120,
                    f"{int(b.get_height()):,}", ha="center", fontsize=17, color=INK)

    ax.set_xticks(x, classes, fontsize=22, color=INK)
    ax.set_ylim(0, 7600)
    ax.set_yticks([0, 2000, 4000, 6000])
    ax.set_ylabel("객체 수", fontsize=18)
    ax.legend(frameon=False, fontsize=18, loc="upper left", labelcolor=INK)
    style_axis(ax)

    save(fig, "chart_class_dist.png")


def chart_training_curve():

    df = pd.read_csv(RESULTS_CSV)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    # 4-1. 검증 성능 곡선
    ax = axes[0]
    ax.plot(df["epoch"], df["metrics/mAP50(B)"], color=CAT[0], linewidth=2.5)
    ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], color=CAT[1], linewidth=2.5)

    last = df.iloc[-1]
    ax.text(51, last["metrics/mAP50(B)"], f"mAP50  {last['metrics/mAP50(B)']:.3f}",
            va="center", fontsize=17, color=INK)
    ax.text(51, last["metrics/mAP50-95(B)"], f"mAP50-95  {last['metrics/mAP50-95(B)']:.3f}",
            va="center", fontsize=17, color=INK)
    ax.plot([50, 50], [last["metrics/mAP50-95(B)"], last["metrics/mAP50(B)"]],
            linestyle="none", marker="o", markersize=8, color=INK)

    ax.set_xlim(0, 72)
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("Epoch", fontsize=18)
    ax.set_title("검증 성능 (Validation)", fontsize=21, color=INK, loc="left", pad=12)
    style_axis(ax)

    # 4-2. 손실 곡선
    ax = axes[1]
    ax.plot(df["epoch"], df["train/box_loss"], color=CAT[0], linewidth=2.5)
    ax.plot(df["epoch"], df["val/box_loss"], color=CAT[1], linewidth=2.5)

    ax.text(51, last["train/box_loss"] - 0.02, "Train", va="center", fontsize=17, color=INK)
    ax.text(51, last["val/box_loss"] + 0.03, "Val", va="center", fontsize=17, color=INK)

    ax.set_xlim(0, 60)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("Epoch", fontsize=18)
    ax.set_title("Box Loss", fontsize=21, color=INK, loc="left", pad=12)
    style_axis(ax)

    fig.tight_layout(w_pad=4)
    save(fig, "chart_training.png")


def chart_class_metrics():

    classes = ["Fall", "Sit", "Walk"]
    metrics = {
        "Precision": [0.9121, 0.9288, 0.9677],
        "Recall": [0.9069, 0.9079, 0.9411],
        "mAP50": [0.9524, 0.9510, 0.9813],
        "mAP50-95": [0.7050, 0.7410, 0.7108],
    }

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    x = np.arange(3)
    w = 0.19

    for i, (name, values) in enumerate(metrics.items()):

        pos = x + (i - 1.5) * (w + 0.012)
        bars = ax.bar(pos, values, w, color=CAT[i], label=name)

        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height():.2f}", ha="center", fontsize=13, color=INK)

    ax.set_xticks(x, classes, fontsize=22, color=INK)
    ax.set_ylim(0.5, 1.06)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.legend(frameon=False, fontsize=16, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.13), labelcolor=INK)
    style_axis(ax)

    save(fig, "chart_class_metrics.png")


def chart_confusion():

    # Test 정규화 혼동행렬 (열: 실제, 행: 예측)
    labels = ["Fall", "Sit", "Walk"]
    matrix = np.array([
        [0.94, 0.04, 0.01],
        [0.05, 0.92, 0.02],
        [0.01, 0.03, 0.97],
    ]).T  # 행: 실제, 열: 예측

    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#0F1C2E", "#0F4A96", "#2370CD", "#519CED", "#9DC8F7"]
    )

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1)

    for i in range(3):
        for j in range(3):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=24, fontweight="bold" if i == j else "normal",
                    color="#0B0B0B" if v > 0.6 else INK)

    # 셀 간 간격
    for k in np.arange(-0.5, 3, 1):
        ax.axhline(k, color=BG, linewidth=3)
        ax.axvline(k, color=BG, linewidth=3)

    ax.set_xticks(range(3), labels, fontsize=20, color=INK)
    ax.set_yticks(range(3), labels, fontsize=20, color=INK)
    ax.set_xlabel("예측", fontsize=19)
    ax.set_ylabel("실제", fontsize=19)
    ax.tick_params(length=0)

    for s in ax.spines.values():
        s.set_visible(False)

    save(fig, "chart_confusion.png")


def chart_pipeline():

    import json

    results = json.loads(
        (ASSET_DIR / "bench_result.json").read_text(encoding="utf-8")
    )

    names = ["Fall 단독", "이중 모델\n(사람+자세)", "이중+Pose\n+Track", "V16 전체\n(+상태 판단)"]
    fps = [r["fps"] for r in results]
    colors = ["#5B6B80", "#5B6B80", "#5B6B80", CAT[0]]

    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    y = np.arange(len(fps))[::-1]

    bars = ax.barh(y, fps, 0.58, color=colors)

    for b, r in zip(bars, results):
        ax.text(b.get_width() + 2, b.get_y() + b.get_height() / 2,
                f"{r['fps']:.1f} FPS", va="center", fontsize=19, color=INK)

    # 실시간 기준선
    ax.axvline(30, color=CAT[1], linewidth=2, linestyle=(0, (4, 3)))
    ax.text(31, y[0] + 0.48, "실시간 30 FPS", color=INK2, fontsize=15)

    ax.set_yticks(y, names, fontsize=18, color=INK)
    ax.set_xlim(0, 160)
    ax.set_xticks([0, 30, 60, 90, 120])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    save(fig, "chart_pipeline.png")


def main():

    make_backgrounds()
    chart_pipeline()

    chart_class_distribution()
    chart_training_curve()
    chart_class_metrics()
    chart_confusion()

    print("=" * 50)
    print("차트 생성 완료 :", ASSET_DIR)


if __name__ == "__main__":
    main()
