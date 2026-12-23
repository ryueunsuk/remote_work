"""발표자료용 파이프라인 구성별 처리 속도 비교 (기존 엔진 코드는 수정하지 않고 import만 사용)."""

import os
import sys
import time
import json
import cv2
import numpy as np

from pathlib import Path

# 기존 코드 폴더에 __pycache__ 생성 방지
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent
ENGINE_DIR = BASE_DIR.parent
OUTPUT_PATH = BASE_DIR / "assets" / "bench_result.json"

sys.path.insert(0, str(ENGINE_DIR))

import fall_engine_v16 as engine

VIDEO_PATH = ENGINE_DIR / "videos" / "fall_test.mp4"
WARMUP = 10


# 2. 동영상 프레임 불러오기
def load_frames(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError("동영상을 열 수 없습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()

    return frames, fps


# 3. 구성별 추론 함수
def run_fall_only(frame, t):

    result = engine.fall_model.predict(
        frame, conf=0.2, imgsz=960,
        device=engine.DEVICE, verbose=False
    )[0]

    cls = result.boxes.cls.cpu().numpy()

    return {"boxes": len(cls), "fall": int(np.sum(cls == 0))}


def run_dual(frame, t):

    person = engine.person_model.predict(
        frame, classes=[0], conf=0.15, imgsz=960,
        device=engine.DEVICE, verbose=False
    )[0]

    result = engine.fall_model.predict(
        frame, conf=0.2, imgsz=960,
        device=engine.DEVICE, verbose=False
    )[0]

    person_boxes = person.boxes.xyxy.cpu().numpy()
    fall_boxes = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy()

    # 사람 박스와 겹치는 Fall만 인정
    fall = sum(
        1 for box, c in zip(fall_boxes, cls)
        if c == 0 and any(
            engine.calculate_iou(box, p) >= 0.15
            for p in person_boxes
        )
    )

    return {"boxes": len(person_boxes), "fall": int(fall)}


def run_integrated(frame, t):

    detections = engine.integrated_detect(frame)

    fall = sum(
        1 for d in detections
        if d["class_name"].lower() == "fall"
    )

    return {"boxes": len(detections), "fall": int(fall)}


def run_full(frame, t):

    detections = engine.integrated_detect(frame)
    annotated = frame.copy()
    danger = 0

    for det in detections:

        state = engine.update_person_state(det, t)
        annotated = engine.draw_event(annotated, det, state)

        if state["status"] == "DANGER":
            danger += 1

    return {"boxes": len(detections), "fall": danger}


# 4. 구성별 속도 측정
def benchmark(name, func, frames, fps):

    # 상태 초기화 (파일 저장 없이 메모리만 초기화)
    engine.person_states.clear()
    engine.fusion_tracker = engine.BYTETracker(engine.tracker_args)

    times = []
    fall_frames = 0

    for i, frame in enumerate(frames):

        start = time.perf_counter()
        out = func(frame, i / fps)
        elapsed = time.perf_counter() - start

        if i >= WARMUP:
            times.append(elapsed)

        if out["fall"] > 0:
            fall_frames += 1

    avg_ms = 1000 * float(np.mean(times))

    result = {
        "name": name,
        "avg_ms": round(avg_ms, 2),
        "fps": round(1000 / avg_ms, 1),
        "fall_frames": fall_frames,
        "frames": len(frames)
    }

    print(result)

    return result


def main():

    frames, fps = load_frames(VIDEO_PATH)

    print("=" * 50)
    print("[파이프라인 구성별 속도 비교]")
    print("=" * 50)
    print("동영상 :", VIDEO_PATH.name)
    print("프레임 :", len(frames), "| 해상도 :", frames[0].shape[1], "x", frames[0].shape[0])
    print("DEVICE :", engine.DEVICE)

    results = [
        benchmark("Fall 단독", run_fall_only, frames, fps),
        benchmark("이중 모델", run_dual, frames, fps),
        benchmark("이중+Pose+Track", run_integrated, frames, fps),
        benchmark("V16 전체", run_full, frames, fps),
    ]

    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("=" * 50)
    print("저장 위치 :", OUTPUT_PATH)


if __name__ == "__main__":
    main()
