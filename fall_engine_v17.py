"""Fall_04 최종 알고리즘을 재사용하는 AI 엔진. 단일 영상 세션용."""

import cv2
import torch
import time
import csv
import numpy as np

from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
from collections import deque

# 프로젝트 경로
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "outputs"
EVENT_DIR = OUTPUT_DIR / "fall_events"

MODEL_PATH = MODEL_DIR / "fall_yolo11n_v1/weights/best.pt"
POSE_MODEL_PATH = MODEL_DIR / "yolo11n-pose.pt"
VIDEO_PATH = VIDEO_DIR / "fall_test.mp4"

EVENT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CLASS_NAMES = ["Fall", "Sit", "Walk"]

COLORS = {
    0: (0, 0, 255),
    1: (0, 165, 255),
    2: (0, 255, 0)
}

# 기존 Pose 분석 기준
PADDING = 0.15
KEYPOINT_CONF = 0.35

SKELETON = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (3, 5), (4, 6),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]

# 신규 낙상 이벤트 판단 기준
FALL_DURATION = 2.0
BODY_ANGLE_THRESHOLD = 55.0
RECOVERY_DURATION = 1.0
MAX_MISSING_TIME = 0.5

# 기존 모델 로드
fall_model = YOLO(str(MODEL_PATH))
person_model = YOLO(str(MODEL_DIR / "yolo11n.pt"))
pose_model = YOLO(str(POSE_MODEL_PATH))

print("기존 모델 로드 완료")
print("DEVICE :", DEVICE)

# V16: 기존 노트북 함수 직접 포함 (알고리즘 변경 없음)

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

def extract_roi(frame, box):

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    pad_x = int((x2 - x1) * PADDING)
    pad_y = int((y2 - y1) * PADDING)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    roi = frame[y1:y2, x1:x2].copy()

    return roi, (x1, y1, x2, y2)

def draw_skeleton(image, keypoints):

    # 관절 연결선 그리기
    for a, b in SKELETON:

        if (keypoints[a, 2] >= KEYPOINT_CONF and
            keypoints[b, 2] >= KEYPOINT_CONF):

            pt1 = tuple(keypoints[a, :2].astype(int))
            pt2 = tuple(keypoints[b, :2].astype(int))

            cv2.line(image, pt1, pt2, (0, 255, 0), 2)

    # 관절 점 그리기
    for x, y, conf in keypoints:

        if conf >= KEYPOINT_CONF:

            cv2.circle(
                image,
                (int(x), int(y)),
                4,
                (0, 0, 255),
                -1
            )

    return image

def calculate_body_angle(keypoints):

    # 어깨와 엉덩이 관절 번호
    indices = [5, 6, 11, 12]

    # 관절 신뢰도 확인
    if np.any(keypoints[indices, 2] < KEYPOINT_CONF):
        return None

    # 어깨 중심점
    shoulder = (keypoints[5, :2] + keypoints[6, :2]) / 2

    # 엉덩이 중심점
    hip = (keypoints[11, :2] + keypoints[12, :2]) / 2

    # 좌표 차이
    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]

    if np.hypot(dx, dy) < 1e-6:
        return None

    # 수직 기준 기울기
    angle = np.degrees(
        np.arctan2(abs(dx), abs(dy))
    )

    return float(angle)

def calculate_joint_angle(keypoints, a, b, c):

    # 관절 신뢰도 확인
    if np.any(keypoints[[a, b, c], 2] < KEYPOINT_CONF):
        return None

    # 세 관절 좌표
    A = keypoints[a, :2]
    B = keypoints[b, :2]
    C = keypoints[c, :2]

    # 벡터 계산
    BA = A - B
    BC = C - B

    denominator = np.linalg.norm(BA) * np.linalg.norm(BC)

    if denominator < 1e-6:
        return None

    # 코사인 계산
    cosine = np.dot(BA, BC) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    # 각도 변환
    angle = np.degrees(np.arccos(cosine))

    return float(angle)

def extract_pose_features(keypoints):

    # 상체 기울기
    body_angle = calculate_body_angle(keypoints)

    # 무릎 각도
    left_knee = calculate_joint_angle(keypoints, 11, 13, 15)
    right_knee = calculate_joint_angle(keypoints, 12, 14, 16)

    # 신뢰도가 높은 관절
    valid = keypoints[:, 2] >= KEYPOINT_CONF
    valid_points = keypoints[valid]

    # 관절 영역 가로세로 비율
    aspect_ratio = None

    if len(valid_points) >= 4:

        box_w = np.ptp(valid_points[:, 0])
        box_h = np.ptp(valid_points[:, 1])

        if box_h > 0:
            aspect_ratio = float(box_w / box_h)

    return {
        "body_angle": body_angle,
        "left_knee": left_knee,
        "right_knee": right_knee,
        "aspect_ratio": aspect_ratio,
        "valid_keypoints": int(valid.sum())
    }

from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.engine.results import Boxes
from types import SimpleNamespace

# 통합 Tracking 설정
tracker_args = SimpleNamespace(
    track_high_thresh=0.25,
    track_low_thresh=0.1,
    new_track_thresh=0.20,
    track_buffer=60,
    match_thresh=0.8,
    fuse_score=True
)

fusion_tracker = BYTETracker(tracker_args)


# V5: overlapping detections from the same person
DISPLAY_HOLD = 0.5
DANGER_DISPLAY_HOLD = 2.0
unresolved_alerts = set()
last_display = {}

def duplicate_box(a, b):
    a, b = np.asarray(a), np.asarray(b)
    wh = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = float(np.prod(wh))
    aa = float(np.prod(np.maximum(0, a[2:] - a[:2])))
    ab = float(np.prod(np.maximum(0, b[2:] - b[:2])))
    return calculate_iou(a, b) >= 0.55 or inter / max(1, min(aa, ab)) >= 0.85

def suppress_duplicates(detections):
    def priority(d):
        kp = d.get("keypoints")
        valid = int(np.sum(kp[:, 2] >= 0.3)) if kp is not None else 0
        return (valid, d["track_conf"])
    kept = []
    for det in sorted(detections, key=priority, reverse=True):
        if not any(duplicate_box(det["box"], k["box"]) for k in kept):
            kept.append(det)
    return kept


def integrated_detect(frame, webcam=False):

    # ==========================================
    # 1. 일반 사람 검출
    # ==========================================
    person_result = person_model.predict(
        frame,
        classes=[0],
        conf=0.15,
        imgsz=640 if webcam else 960,
        device=DEVICE,
        verbose=False
    )[0]

    # ==========================================
    # 2. 자체 학습 자세 검출
    # ==========================================
    fall_result = fall_model.predict(
        frame,
        conf=0.2,
        imgsz=960,
        device=DEVICE,
        verbose=False
    )[0]

    person_boxes = person_result.boxes.xyxy.cpu().numpy()
    person_confs = person_result.boxes.conf.cpu().numpy()

    fall_boxes = fall_result.boxes.xyxy.cpu().numpy()
    fall_classes = fall_result.boxes.cls.cpu().numpy()
    fall_confs = fall_result.boxes.conf.cpu().numpy()

    candidates = []
    used_fall = set()

    # ==========================================
    # 3. 일반 사람 검출 결과와 자세 결과 통합
    # ==========================================
    for box, person_conf in zip(
        person_boxes, person_confs
    ):

        best_iou = 0.0
        best_idx = -1

        for i, fall_box in enumerate(fall_boxes):

            if i in used_fall:
                continue

            iou = calculate_iou(box, fall_box)

            if iou > best_iou:
                best_iou = iou
                best_idx = i

        cls = -1
        class_name = "Unknown"
        conf = float(person_conf)

        if best_idx >= 0 and best_iou >= 0.15:

            cls = int(fall_classes[best_idx])
            class_name = fall_model.names[cls]
            conf = float(fall_confs[best_idx])

            used_fall.add(best_idx)

        candidates.append({
            "box": box.copy(),
            "cls": cls,
            "class_name": class_name,
            "conf": conf,
            "track_conf": float(person_conf),
            "source": "person"
        })

    # ==========================================
    # 4. 일반 YOLO가 놓친 자세 검출 결과 추가
    # ==========================================
    for i, box in enumerate(fall_boxes):

        if i in used_fall:
            continue

        # 중복 검출 방지
        if any(
            calculate_iou(box, c["box"]) >= 0.15
            for c in candidates
        ):
            continue

        cls = int(fall_classes[i])

        candidates.append({
            "box": box.copy(),
            "cls": cls,
            "class_name": fall_model.names[cls],
            "conf": float(fall_confs[i]),
            "track_conf": float(fall_confs[i]),
            "source": "fall_model"
        })

    # ==========================================
    # 5. 모든 후보에 Pose 적용
    # ==========================================
    verified = []

    for det in candidates:

        box = det["box"]

        roi, roi_box = extract_roi(frame, box)

        keypoints = None
        features = {}

        if roi.size > 0:

            pose_result = pose_model.predict(
                roi,
                imgsz=640,
                conf=0.2,
                device=DEVICE,
                verbose=False
            )[0]

            if (
                pose_result.keypoints is not None
                and len(pose_result.boxes) > 0
            ):

                x1, y1, x2, y2 = roi_box

                pose_boxes = (
                    pose_result.boxes.xyxy
                    .cpu().numpy().copy()
                )

                pose_boxes[:, [0, 2]] += x1
                pose_boxes[:, [1, 3]] += y1

                ious = [
                    calculate_iou(box, p)
                    for p in pose_boxes
                ]

                pose_idx = int(np.argmax(ious))

                if ious[pose_idx] >= 0.15:

                    keypoints = (
                        pose_result.keypoints.data[pose_idx]
                        .cpu().numpy().copy()
                    )

                    keypoints[:, 0] += x1
                    keypoints[:, 1] += y1

                    features = (
                        extract_pose_features(keypoints)
                        or {}
                    )

        # ======================================
        # 6. 자동차 등 오검출 제거
        # ======================================
        # 낙상 모델에서만 검출된 경우
        # 사람 관절이 4개 이상 확인되어야 통과
        if det["source"] == "fall_model":

            if keypoints is None:
                continue

            valid_points = np.sum(
                keypoints[:, 2] >= 0.3
            )

            if valid_points < 4:
                continue

        det["keypoints"] = keypoints
        det["features"] = features

        # Pose 기반 보조 자세 판단
        body_angle = features.get("body_angle")

        if (
            body_angle is not None
            and np.isfinite(body_angle)
        ):

            bw = box[2] - box[0]
            bh = box[3] - box[1]

            ratio = bw / max(bh, 1)

            if body_angle >= 60 and ratio >= 1.0:

                if det["class_name"].lower() == "unknown":
                    det["class_name"] = "Fall"

        verified.append(det)

    # ==========================================
    # 7. 통합된 검출 결과를 ByteTrack에 전달
    # ==========================================
    verified = suppress_duplicates(verified)
    track_data = []

    for det in verified:

        x1, y1, x2, y2 = det["box"]

        track_data.append([
            x1, y1, x2, y2,
            det["track_conf"],
            0
        ])

    track_data = np.asarray(
        track_data,
        dtype=np.float32
    ).reshape(-1, 6)

    tracker_input = Boxes(
        track_data,
        orig_shape=frame.shape[:2]
    )

    tracks = fusion_tracker.update(
        tracker_input,
        frame
    )

    # ==========================================
    # 8. Tracking ID와 자세 정보 연결
    # ==========================================
    detections = []

    for track in tracks:

        track_id = int(track[4])
        det_idx = int(track[-1])

        if not 0 <= det_idx < len(verified):
            continue

        det = verified[det_idx].copy()

        det["track_id"] = track_id
        det["box"] = det["box"].astype(int)

        detections.append(det)

    return detections


print("이중 모델 통합 Tracking 준비 완료")

# 사람별 상태 저장 공간
person_states = {}

# 낙상 이벤트 저장 공간
fall_events = []


def create_person_state(track_id, video_time):

    return {
        "track_id": track_id,

        # 자세 정보
        "previous_class": None,
        "current_class": None,

        # 시간 정보
        "first_seen": video_time,
        "last_seen": video_time,
        "fall_start": None,
        "fall_duration": 0.0,
        "recovery_start": None,

        # 위험 상태
        "status": "NORMAL",
        "alert_saved": False,

        # Pose 정보
        "body_angle": None,

        # 최근 자세 이력
        "history": deque(maxlen=150)
    }


print("사람별 상태 관리 준비 완료")

# ==========================================
# 움직임 기반 낙상 및 회복 판단
# ==========================================

UPRIGHT_ANGLE = 25.0
LYING_RATIO = 1.1
MOTION_INTERVAL = 0.3
RISE_THRESHOLD = 0.08


# V17: normalized translation and angular velocity (experimental thresholds).
DROP_SPEED = 0.40
ANGLE_CHANGE = 10.0
ANGULAR_SPEED = 15.0
STOP_SPEED = 0.03
STOP_DURATION = 2.0


def webcam_motion_v17(state, t, sample):
    """Return status and diagnostics; missing pose is not evidence of stillness."""
    h = state.setdefault("webcam_v17_history", deque(maxlen=120))
    m = state.setdefault("webcam_v17_motion", {})
    d = dict(shoulder_speed=None, hip_speed=None, angular_speed=None,
             angle_change=None, stop_duration=0.0)
    if sample is None:
        h.clear()
        m.pop("still", None)
        if t - m.get("last", -1e9) > 1.0:
            m.clear()
        return "UNKNOWN", None, d
    if h and t-h[-1][0] > 0.75:
        h.clear(); m.clear()
    m["last"] = t
    sx, sy, hx, hy, angle, scale = sample
    old = next((x for x in reversed(h) if 0.18 <= t-x[0] <= 0.65), None)
    h.append((t, *sample))
    if old is None:
        m.pop("still", None)
        return ("WARNING" if "candidate" in m else "NORMAL"), m.get("candidate"), d
    dt = t-old[0]
    norm = max(scale, old[6], 1)
    sv = (sy-old[2])/norm/dt
    hv = (hy-old[4])/norm/dt
    da = abs(angle-old[5])
    av = da/dt
    speed = max(((sx-old[1])**2+(sy-old[2])**2)**0.5,
                ((hx-old[3])**2+(hy-old[4])**2)**0.5)/norm/dt
    d.update(shoulder_speed=100*sv, hip_speed=100*hv, angular_speed=av, angle_change=da)
    if sv >= DROP_SPEED and hv >= DROP_SPEED*0.75:
        m["drop"] = t
        m.setdefault("baseline_angle", old[5])
    if da >= 3.0 and av >= ANGULAR_SPEED:
        m["tilt"] = t
    if "candidate" not in m and t-m.get("drop", -1e9) <= 3.0 and t-m.get("tilt", -1e9) <= 3.0 and abs(angle) >= ANGLE_CHANGE and abs(angle-m.get("baseline_angle", angle)) >= ANGLE_CHANGE:
        m["candidate"] = t
    if "candidate" not in m:
        return "NORMAL", None, d
    # A return to upright posture cancels an unconfirmed candidate.
    if abs(angle) < ANGLE_CHANGE or (sv < -0.15 and hv < -0.10):
        m.clear()
        return "NORMAL", None, d
    if speed <= STOP_SPEED and av <= 12:
        m.setdefault("still", t)
        d["stop_duration"] = t-m["still"]
    else:
        m.pop("still", None)
    if d["stop_duration"] >= STOP_DURATION:
        return "DANGER", m["candidate"], d
    if t-m["candidate"] > 8:
        m.clear()
        return "NORMAL", None, d
    return "WARNING", m["candidate"], d


def update_person_state(det, video_time, webcam=False):

    track_id = det["track_id"]
    class_name = det["class_name"]

    features = det["features"] or {}
    body_angle = features.get("body_angle")

    keypoints = det["keypoints"]

    # 1. 사람별 상태 생성
    if track_id not in person_states:

        person_states[track_id] = create_person_state(
            track_id, video_time
        )

    state = person_states[track_id]

    # 움직임 기록 공간 추가
    if "motion_history" not in state:
        state["motion_history"] = deque(maxlen=60)

    if "had_fall" not in state:
        state["had_fall"] = False

    was_fallen = state["had_fall"]
    saved_start = state["fall_start"]
    saved_alert = state["alert_saved"]
    # 검출이 오래 끊긴 경우
    if video_time - state["last_seen"] > (2.5 if webcam else MAX_MISSING_TIME):

        state["motion_history"].clear()
        state.pop("webcam_vertical", None)
        state.pop("webcam_drop_time", None)
        state.pop("webcam_risk_start", None)
        state.pop("webcam_last_risk", None)
        state.pop("webcam_v17_history", None)
        state.pop("webcam_v17_motion", None)
        state.pop("last_yolo_fall", None)
        state.pop("last_motion_fall", None)
        state.pop("box_history", None)
        state.pop("posture_history", None)
        state.pop("posture_start", None)
        state.pop("v4_recovery_start", None)
        state.pop("strict_recovery_start", None)
        state.pop("recovery_evidence", None)
        state.pop("webcam_drop_time", None)
        state.pop("webcam_vertical", None)
        state.pop("webcam_risk_start", None)
        state.pop("webcam_last_risk", None)
        state["collapse"] = None
        state["fall_start"] = None
        state["fall_duration"] = 0.0
        state["recovery_start"] = None

    state["previous_class"] = state["current_class"]
    state["current_class"] = class_name
    state["last_seen"] = video_time
    state["body_angle"] = body_angle

    # ======================================
    # 2. Bounding Box 비율 계산
    # ======================================

    x1, y1, x2, y2 = det["box"]

    bw = max(x2 - x1, 1)
    bh = max(y2 - y1, 1)

    ratio = bw / bh

    # ======================================
    # 3. Pose 어깨 및 골반 높이 계산
    # ======================================

    shoulder_y = None
    hip_y = None
    rising = False
    dropping = False
    low_pose = False
    collapse = state.setdefault("collapse", None)
    previous = None
    drop_reference = None
    shoulder_rise = hip_rise = None
    scale = None

    if keypoints is not None:

        # 왼쪽·오른쪽 어깨
        shoulders = keypoints[[5, 6]]

        # 왼쪽·오른쪽 골반
        hips = keypoints[[11, 12]]

        valid_shoulders = shoulders[
            shoulders[:, 2] >= KEYPOINT_CONF
        ]

        valid_hips = hips[
            hips[:, 2] >= KEYPOINT_CONF
        ]

        if len(valid_shoulders) > 0:
            shoulder_y = float(
                valid_shoulders[:, 1].mean()
            )

        if len(valid_hips) > 0:
            hip_y = float(
                valid_hips[:, 1].mean()
            )

    # ======================================
    # 4. 이전 프레임과 움직임 비교
    # ======================================

    if shoulder_y is not None and hip_y is not None:

        history = state["motion_history"]

        previous = None

        for old in reversed(history):

            dt = video_time - old["time"]

            if dt >= MOTION_INTERVAL:

                if dt <= 0.6:
                    previous = old

                break

        if previous is not None:

            scale = max(
                bw, bh, previous["scale"], 1
            )

            shoulder_rise = (
                previous["shoulder_y"] - shoulder_y
            ) / scale

            hip_rise = (
                previous["hip_y"] - hip_y
            ) / scale

            # 어깨가 올라가고 골반도 내려가지 않는 경우
            rising = (
                shoulder_rise >= RISE_THRESHOLD
                and hip_rise >= -0.02
                and ratio < previous["ratio"]
            )

        # 최근 1초의 직립 자세와 비교 (회복 비교와 분리)
        for old in reversed(history):
            dt = video_time - old["time"]
            if dt > 1.0:
                break
            if dt < MOTION_INTERVAL:
                continue
            ref_scale = max(bw, bh, old["scale"], 1)
            if ((shoulder_y - old["shoulder_y"]) / ref_scale >= 0.20
                    and (hip_y - old["hip_y"]) / ref_scale >= 0.10):
                dropping = True
                drop_reference = old
                break

        history.append({
            "time": video_time,
            "shoulder_y": shoulder_y,
            "hip_y": hip_y,
            "ratio": ratio,
            "scale": max(bw, bh),
            "upright": (body_angle is not None and np.isfinite(body_angle)
                        and body_angle <= UPRIGHT_ANGLE and ratio < 0.8
                        and class_name.lower() != "sit")
        })

    # ======================================
    # 5. 자세 판단
    # ======================================

    valid_angle = (
        body_angle is not None
        and np.isfinite(body_angle)
    )

    yolo_fall = class_name.lower() == "fall"

    # 누워 있는 자세
    is_lying = (
        valid_angle
        and body_angle >= BODY_ANGLE_THRESHOLD
        and ratio >= LYING_RATIO
    )

    # 직립 자세
    is_upright = (
        valid_angle
        and body_angle <= UPRIGHT_ANGLE
        and ratio < 0.8
    )

    # Bounding Box 보조 움직임: 관절이 가려져도 비교
    box_history = state.setdefault("box_history", deque(maxlen=120))
    if box_history and video_time - box_history[-1]["time"] > MAX_MISSING_TIME:
        box_history.clear()
    box_drop = False
    for old_box in reversed(box_history):
        dt = video_time - old_box["time"]
        if dt > 1.0:
            break
        if dt < MOTION_INTERVAL:
            continue
        ref_h = max(old_box["height"], bh, 1)
        if ((float(y1) - old_box["top"]) / ref_h >= 0.20
                and ratio - old_box["ratio"] >= 0.25):
            box_drop = True
            break
    box_history.append({"time": video_time, "top": float(y1),
                        "height": float(bh), "ratio": float(ratio)})
    horizontal = is_lying or (not valid_angle and ratio >= 1.3)
    if (dropping or box_drop) and horizontal:
        state["last_motion_fall"] = video_time
    motion_recent = video_time - state.get("last_motion_fall", -1e9) <= 1.0
    # ======================================
    # 6. 위험 및 회복 상태 판단
    # ======================================

    # 낙상 후보는 분류가 Sit으로 바뀌어도 유지한다.
    # 정상 착석 오검출을 줄이기 위해 하강 후보에는 YOLO Fall 이력도 요구한다.
    if yolo_fall:
        state["last_yolo_fall"] = video_time
    recent_fall = video_time - state.get("last_yolo_fall", -1e9) <= 1.0
    if collapse is None and dropping and (recent_fall or is_lying):
        ref = drop_reference
        collapse = {"time": video_time, "shoulder": ref["shoulder_y"],
                    "hip": ref["hip_y"], "scale": ref["scale"]}
        state["collapse"] = collapse

    if collapse is not None:
        valid_pose = shoulder_y is not None and hip_y is not None
        low_pose = valid_pose and (
            shoulder_y - collapse["shoulder"] >= 0.10 * collapse["scale"]
            or hip_y - collapse["hip"] >= 0.08 * collapse["scale"])
        recovered = is_upright and not yolo_fall and not was_fallen
        if recovered:
            if state["recovery_start"] is None:
                state["recovery_start"] = video_time
            state["status"] = "RECOVERY"
            if video_time - state["recovery_start"] >= RECOVERY_DURATION:
                state.update(collapse=None, had_fall=False, alert_saved=False,
                             fall_start=None, fall_duration=0.0,
                             recovery_start=None, status="NORMAL")
                collapse = None
        else:
            state["recovery_start"] = None
            state["fall_start"] = collapse["time"]
            state["fall_duration"] = video_time - collapse["time"]
            if state["had_fall"] or (low_pose and state["fall_duration"] >= FALL_DURATION) or (is_lying and yolo_fall):
                state["had_fall"] = True
                state["status"] = "DANGER"
            else:
                state["status"] = "WARNING"
    elif state["had_fall"] and not was_fallen and not is_lying and (rising or (is_upright and class_name.lower() == "walk")):
        state["status"] = "RECOVERY"
        if is_upright and class_name.lower() == "walk":
            if state["recovery_start"] is None:
                state["recovery_start"] = video_time
            if video_time - state["recovery_start"] >= RECOVERY_DURATION:
                state.update(had_fall=False, alert_saved=False, fall_start=None,
                             fall_duration=0.0, recovery_start=None, status="NORMAL")
        else:
            state["recovery_start"] = None
    elif is_lying and (yolo_fall or state["had_fall"]):
        state["had_fall"] = True
        state["recovery_start"] = None
        if state["fall_start"] is None:
            state["fall_start"] = video_time
        state["fall_duration"] = video_time - state["fall_start"]
        state["status"] = "DANGER"
    elif state["had_fall"]:
        state["recovery_start"] = None
        if state["status"] != "RECOVERY" and state["fall_start"] is not None:
            state["fall_duration"] = video_time - state["fall_start"]
    elif (yolo_fall or (horizontal and (motion_recent or state["status"] == "WARNING"))) and not is_upright:
        if state["fall_start"] is None:
            state["fall_start"] = video_time
        state["fall_duration"] = video_time - state["fall_start"]
        state["status"] = "WARNING"
        if state["fall_duration"] >= FALL_DURATION:
            state["status"] = "DANGER"
            state["had_fall"] = True
    else:
        state.update(status="NORMAL", fall_start=None, fall_duration=0.0,
                     recovery_start=None)

    # V4: ID 변경 후에도 지속되는 낮고 넓은 자세를 보조 판단
    # 최근 관절 각도 이력을 사용해 일시적인 Pose 누락을 허용한다.
    posture_history = state.setdefault("posture_history", deque(maxlen=120))
    posture_history.append((video_time, body_angle if valid_angle else None, ratio))
    recent_angles = [a for t, a, r in posture_history
                     if video_time - t <= 0.7 and a is not None]
    sustained_pose = (ratio >= 1.1 and bool(recent_angles)
                      and float(np.median(recent_angles)) >= 35.0
                      and not is_upright and class_name.lower() != "sit")
    if sustained_pose and not state["had_fall"]:
        if state.get("posture_start") is None:
            state["posture_start"] = video_time
        state["fall_start"] = state["posture_start"]
        state["fall_duration"] = video_time - state["posture_start"]
        state["status"] = "WARNING"
        if state["fall_duration"] >= FALL_DURATION:
            state["had_fall"] = True
            state["status"] = "DANGER"
    elif not sustained_pose:
        state["posture_start"] = None
    motion_debug = dict(shoulder_speed=None, hip_speed=None, angular_speed=None,
                        angle_change=None, stop_duration=0.0)
    if webcam and not was_fallen:
        sample = None
        if valid_angle and shoulder_y is not None and hip_y is not None:
            sx = float(valid_shoulders[:, 0].mean())
            hx = float(valid_hips[:, 0].mean())
            # Signed torso angle preserves left/right direction changes.
            angle = float(np.degrees(np.arctan2(sx-hx, hip_y-shoulder_y)))
            sample = (sx, shoulder_y, hx, hip_y, angle, max(bw, bh))
        status, start, motion_debug = webcam_motion_v17(state, video_time, sample)
    # V13: webcam-only gate; shoulders and hips suffice, ankles optional.
    if webcam and not was_fallen:
        pose_ok = valid_angle and shoulder_y is not None and hip_y is not None
        # A prior upright torso is required for a motion-based collapse.
        refs = [old for old in state["motion_history"]
                if 0.25 <= video_time - old["time"] <= 2.5 and old["upright"]]
        if pose_ok:
            for old in refs:
                ref_scale = max(old["scale"], bh, bw, 1)
                if (shoulder_y - old["shoulder_y"] >= 0.16 * ref_scale
                        and hip_y - old["hip_y"] >= 0.10 * ref_scale):
                    state["webcam_drop_time"] = video_time
                    break
        # V14: strong vertical descent from a previously upright torso.
        vertical = state.get("webcam_vertical")
        if pose_ok and vertical is None:
            for old in refs:
                ref_scale = max(old["scale"], bh, bw, 1)
                if (shoulder_y - old["shoulder_y"] >= 0.25 * ref_scale
                        and hip_y - old["hip_y"] >= 0.20 * ref_scale):
                    vertical = {"time": video_time, "shoulder": old["shoulder_y"],
                                "hip": old["hip_y"], "scale": ref_scale,
                                "last_low": video_time}
                    state["webcam_vertical"] = vertical
                    break
        vertical_low = False
        if vertical is not None:
            if shoulder_y is not None and hip_y is not None:
                vertical_low = (shoulder_y - vertical["shoulder"] >= 0.15 * vertical["scale"]
                                and hip_y - vertical["hip"] >= 0.12 * vertical["scale"])
                if vertical_low:
                    vertical["last_low"] = video_time
                else:
                    state.pop("webcam_vertical", None)
                    vertical = None
            elif video_time - vertical["last_low"] > 1.5:
                state.pop("webcam_vertical", None)
                vertical = None
        recent_drop = video_time - state.get("webcam_drop_time", -1e9) <= 5.0
        horizontal_pose = pose_ok and body_angle >= 55 and ratio >= 1.05
        model_risk = pose_ok and yolo_fall and det["conf"] >= 0.40 and body_angle >= 35
        risk_pose = horizontal_pose or model_risk or (pose_ok and recent_drop and body_angle >= 40)
        if vertical is not None:
            start = vertical["time"]
            duration = video_time - start
            # Vertical descent alone cannot distinguish a chair from the floor.
            confirmed = (vertical_low and duration >= FALL_DURATION
                         and (horizontal_pose or (yolo_fall and det["conf"] >= 0.55)))
            state.update(status="DANGER" if confirmed else "WARNING",
                         had_fall=confirmed, fall_start=start, fall_duration=duration)
        elif risk_pose and (recent_drop or (horizontal_pose and yolo_fall and det["conf"] >= 0.55)):
            start = state.setdefault("webcam_risk_start", video_time)
            duration = video_time - start
            state["webcam_last_risk"] = video_time
            state.update(status="DANGER" if duration >= FALL_DURATION else "WARNING",
                         had_fall=duration >= FALL_DURATION, fall_start=start,
                         fall_duration=duration)
        elif (not pose_ok and "webcam_risk_start" in state
              and video_time - state.get("webcam_last_risk", -1e9) <= 1.5):
            state.update(status="WARNING", had_fall=False,
                         fall_start=state["webcam_risk_start"],
                         fall_duration=video_time-state["webcam_risk_start"])
        else:
            state.pop("webcam_risk_start", None)
            state.update(status="NORMAL" if pose_ok else "UNKNOWN", had_fall=False,
                         fall_start=None, fall_duration=0.0, collapse=None,
                         posture_start=None, recovery_start=None)

        # V17 revised: retain V16 danger path; motion evidence supplements it.
        if status == "DANGER" and not state["had_fall"]:
            state.update(status="DANGER", had_fall=True, fall_start=start, fall_duration=video_time-start)
        elif status == "WARNING" and state["status"] in ("NORMAL", "UNKNOWN"):
            state.update(status="WARNING", fall_start=start, fall_duration=video_time-start)
        elif state["status"] == "WARNING" and status == "NORMAL" and pose_ok and body_angle <= 15:
            state.update(status="NORMAL", fall_start=None, fall_duration=0.0)

    # V6: 확정된 낙상은 명확한 기립 증거가 지속될 때만 해제한다.
    if was_fallen or state["had_fall"]:
        if not was_fallen:
            state["confirmed_start"] = state["fall_start"]
        start = state.get("confirmed_start")
        if start is None:
            start = saved_start if saved_start is not None else video_time
        state["confirmed_start"] = start
        state["had_fall"] = True
        state["alert_saved"] = saved_alert or state["alert_saved"]
        state["fall_start"] = start
        state["fall_duration"] = max(0.0, video_time - start)
        # V9: 보행 중 무릎 굽힘 및 일시적인 관절 누락 허용
        standing = False
        if keypoints is not None and is_upright:
            for si, hi, ki, ai in [(5,11,13,15),(6,12,14,16)]:
                pts = keypoints[[si,hi,ki,ai]]
                if np.all(pts[:,2] >= KEYPOINT_CONF):
                    u = pts[1,:2] - pts[2,:2]
                    v = pts[3,:2] - pts[2,:2]
                    norm = float(np.linalg.norm(u)*np.linalg.norm(v))
                    if (norm > 0 and float(np.dot(u,v))/norm <= -0.5
                            and np.all(np.diff(pts[:,1]) > 0)
                            and pts[3,1]-pts[1,1] >= 0.35*bh):
                        standing = True
                        break
        evidence = state.setdefault("recovery_evidence", deque())
        if evidence and video_time - evidence[-1][0] > (1.5 if webcam else 0.5):
            evidence.clear()
        evidence.append((video_time, standing))
        while len(evidence) > 1 and video_time - evidence[1][0] >= 1.5:
            evidence.popleft()
        span = video_time - evidence[0][0]
        supported = sum(min(0.5 if webcam else 0.2, t2-t1) for (t1, ok), (t2, _) in zip(evidence, list(evidence)[1:]) if ok)
        if is_lying or not is_upright:
            evidence.clear()
        # V15: webcam recovery can also be observed as a rise followed by
        # a stable upright seated torso. Face-only views cannot confirm recovery.
        seated_recovery = False
        if webcam and was_fallen:
            upright_torso = (valid_angle and body_angle <= 25
                             and shoulder_y is not None and hip_y is not None)
            if rising and upright_torso:
                state["webcam_recovery_rise"] = video_time
            recent_rise = video_time - state.get("webcam_recovery_rise", -1e9) <= 5.0
            seated = upright_torso and recent_rise and not yolo_fall
            if seated:
                last = state.get("webcam_recovery_last", -1e9)
                if video_time - last > 1.5:
                    state["webcam_recovery_since"] = video_time
                state["webcam_recovery_last"] = video_time
                seated_recovery = video_time - state["webcam_recovery_since"] >= 1.5
            else:
                state.pop("webcam_recovery_since", None)
                state.pop("webcam_recovery_last", None)
        if (standing and span >= 1.5 and supported >= 0.8) or seated_recovery:
            state.update(had_fall=False, alert_saved=False, collapse=None,
                         fall_start=None, fall_duration=0.0, recovery_start=None,
                         posture_start=None, strict_recovery_start=None,
                         confirmed_start=None, status="NORMAL")
            evidence.clear()
            state.pop("last_yolo_fall", None)
            state.pop("last_motion_fall", None)
            if webcam:
                for name in list(state):
                    if name.startswith("webcam_"):
                        state.pop(name, None)
                state["motion_history"].clear()
                state.pop("box_history", None)
                state.pop("posture_history", None)
        else:
            state["status"] = "DANGER"



    # ======================================

    state["debug"] = {
        **motion_debug,
        "video_time": round(video_time, 4), "track_id": track_id,
        "class_name": class_name, "confidence": float(det["conf"]),
        "body_angle": body_angle, "box_ratio": ratio,
        "shoulder_y": shoulder_y, "hip_y": hip_y,
        "shoulder_conf": None if keypoints is None else float(max(keypoints[5,2], keypoints[6,2])),
        "hip_conf": None if keypoints is None else float(max(keypoints[11,2], keypoints[12,2])),
        "previous_upright": None if previous is None else previous.get("upright"),
        "comparison_sec": None if previous is None else video_time - previous["time"],
        "scale": scale,
        "shoulder_drop_pct": None if shoulder_rise is None else -100 * shoulder_rise,
        "hip_drop_pct": None if hip_rise is None else -100 * hip_rise,
        "dropping": dropping, "rising": rising, "is_upright": is_upright,
        "is_lying": is_lying, "low_pose": low_pose,
        "collapse_active": collapse is not None, "had_fall": state["had_fall"],
        "fall_duration": state["fall_duration"], "status": state["status"]
    }
    state["box_ratio"] = ratio
    state["rising"] = rising
    state["dropping"] = dropping
    state["is_lying"] = is_lying

    state["history"].append({
        "time": round(video_time, 2),
        "class": class_name,
        "body_angle": body_angle,
        "box_ratio": round(ratio, 2),
        "rising": rising,
        "is_lying": is_lying,
        "status": state["status"]
    })

    return state


print("움직임 기반 낙상 및 회복 판단 준비 완료")

def save_fall_event(frame, det, state, video_time):

    # 위험 상태에서만 저장
    if state["status"] != "DANGER":
        return

    # 동일한 낙상 이벤트 중복 저장 방지
    if state["alert_saved"]:
        return
     # 낙상 시작 시간 확인 (추가)
    if state["fall_start"] is None:
        return

    # 2초 이상 낙상 지속 확인 (추가)
    if state["fall_duration"] < FALL_DURATION:
        return    

    track_id = state["track_id"]

    now = datetime.now()

    timestamp = now.strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # 이미지 파일명
    image_name = (
        f"fall_ID{track_id}_{timestamp}.jpg"
    )

    image_path = EVENT_DIR / image_name

    # 사고 이미지 저장
    saved = cv2.imwrite(str(image_path), frame)

    if not saved:
        print("이미지 저장 실패")
        return

    # 이벤트 정보
    event = {
        "event_id": len(fall_events) + 1,
        "track_id": track_id,
        "recorded_at": now.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "fall_start": round(
            state["fall_start"], 2
        ),
        "video_time": round(video_time, 2),
        "fall_duration": round(
            state["fall_duration"], 2
        ),
        "confidence": round(
            float(det["conf"]), 3
        ),
        "body_angle": state["body_angle"],
        "status": state["status"],
        "image": image_name
    }

    fall_events.append(event)

    # CSV 파일 저장
    csv_path = EVENT_DIR / "fall_events.csv"

    write_header = (
        not csv_path.exists()
        or csv_path.stat().st_size == 0
    )

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(event.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(event)

    # 중복 저장 방지
    state["alert_saved"] = True

    print("=" * 50)
    print("[낙상 위험 이벤트 발생]")
    print("사람 ID :", track_id)
    print("영상 시간 :", round(video_time, 2))
    print("낙상 지속 :", state["fall_duration"])
    print("저장 이미지 :", image_name)
    print("=" * 50)


print("낙상 이벤트 저장 함수 준비 완료")

# 위험 상태별 색상 (BGR)
STATUS_COLORS = {
    "NORMAL": (0, 255, 0),
    "WARNING": (0, 255, 255),
    "DANGER": (0, 0, 255),
    "UNKNOWN": (160, 160, 160),
    "RECOVERY": (255, 150, 0)
}


def draw_event(frame, det, state):

    x1, y1, x2, y2 = map(int, det["box"])

    track_id = det["track_id"]
    class_name = det["class_name"]
    conf = det["conf"]

    status = state["status"]
    duration = state["fall_duration"]
    body_angle = state["body_angle"]

    color = STATUS_COLORS[status]

    # 1. 기존 Pose Skeleton 함수 재사용
    if det["keypoints"] is not None:

        frame = draw_skeleton(
            frame,
            det["keypoints"]
        )

    # 2. Bounding Box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        3
    )

    # 3. 사람 ID 및 자세 표시
    label = (
        f"ID:{track_id} "
        f"{class_name} {conf:.2f}"
    )

    cv2.putText(
        frame,
        label,
        (x1, max(30, y1 - 45)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    # 4. 위험 상태 및 지속 시간
    status_text = (
        f"{status} | {duration:.2f} sec"
    )

    cv2.putText(
        frame,
        status_text,
        (x1, max(55, y1 - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    # 5. 상체 기울기 표시
    if body_angle is not None:

        cv2.putText(
            frame,
            f"Body angle: {body_angle:.1f} deg",
            (x1, y2 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    return frame


print("위험 상태 시각화 함수 준비 완료")


DEBUG_PATH = OUTPUT_DIR / "fall_debug_v17.csv"

def write_debug(rows):
    if not rows:
        return
    with DEBUG_PATH.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)

def draw_debug(frame, rows, video_time):
    h, w = frame.shape[:2]
    font = max(0.45, min(1.0, w / 1500))
    step = max(20, int(32 * font))
    def fmt(v):
        return "NA" if v is None else f"{v:.1f}"
    lines = [f"DEBUG t={video_time:.2f}s | tracks={len(rows)}"]
    for r in rows[:4]:
        lines.extend([
            f"ID {r['track_id']} {r['class_name']} {r['status']} | angle {fmt(r['body_angle'])} ratio {r['box_ratio']:.2f}",
            f"Drop S:{fmt(r['shoulder_drop_pct'])}% H:{fmt(r['hip_drop_pct'])}% | prev upright:{r['previous_upright']}",
            f"V17 S:{fmt(r['shoulder_speed'])} H:{fmt(r['hip_speed'])} %/s | angular:{fmt(r['angular_speed'])} deg/s | stop:{r['stop_duration']:.1f}s",
            f"Drop:{int(r['dropping'])} Rise:{int(r['rising'])} Candidate:{int(r['collapse_active'])} Low:{int(r['low_pose'])}"
        ])
    y = min(120, max(25, h // 8))
    for line in lines:
        if y >= h - 5:
            break
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, font, (0,0,0), 4)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, font, (255,255,255), 1)
        y += step
    return frame


def reset_engine():
    """새 영상 분석 시작 시 상태 초기화."""
    global fusion_tracker
    DEBUG_PATH.unlink(missing_ok=True)
    print("[DEBUG CSV]", DEBUG_PATH)
    person_states.clear()
    last_display.clear()
    unresolved_alerts.clear()
    fall_events.clear()
    fusion_tracker = BYTETracker(tracker_args)


def process_frame(frame, video_time, webcam=False):
    """한 프레임 분석 및 표시, 사고 저장, 통계 반환."""
    annotated = frame.copy()
    detections = integrated_detect(frame, webcam=webcam)
    counts = {"NORMAL": 0, "WARNING": 0, "DANGER": 0, "RECOVERY": 0}
    if webcam:
        counts["UNKNOWN"] = 0
    pending = []
    debug_rows = []
    # V8: transfer a recent lost danger state only for an unambiguous overlap.
    active = {d["track_id"] for d in detections}
    candidates = {}
    for det in detections:
        tid = det["track_id"]
        if webcam or tid in last_display or tid in person_states:
            continue
        matches = [old for old, (seen, box, status) in last_display.items()
                   if old not in active and status == "DANGER"
                   and old in person_states and 0 <= video_time-seen <= DANGER_DISPLAY_HOLD
                   and duplicate_box(box, det["box"])
                   and not any(duplicate_box(box, other["box"]) for other in detections
                               if other["track_id"] != tid)]
        if len(matches) == 1:
            candidates[tid] = matches[0]
    for tid, old in candidates.items():
        if list(candidates.values()).count(old) != 1:
            continue
        state = person_states.pop(old)
        state["track_id"] = tid
        state["strict_recovery_start"] = None
        person_states[tid] = state
        last_display.pop(old, None)
        unresolved_alerts.discard(old)
        unresolved_alerts.add(tid)
    for det in detections:
        state = update_person_state(det, video_time, webcam=webcam)
        debug_rows.append(state["debug"])
        counts[state["status"]] += 1
        annotated = draw_event(annotated, det, state)
        last_display[det["track_id"]] = (video_time, det["box"].copy(), state["status"])
        if state["status"] == "DANGER":
            unresolved_alerts.add(det["track_id"])
        elif state["status"] == "NORMAL":
            unresolved_alerts.discard(det["track_id"])
        if state["status"] == "DANGER":
            pending.append((det, state))
    # Display-only hold: never feed stale boxes to the fall state or counts.
    active = {d["track_id"] for d in detections}
    # Draw recent danger boxes first; suppress overlapping stale boxes only.
    displayed_lost = []
    ordered = sorted(last_display.items(), key=lambda item: (item[1][2] == "DANGER", item[1][0]), reverse=True)
    for tid, (seen, box, status) in ordered:
        hold = DANGER_DISPLAY_HOLD if status == "DANGER" else DISPLAY_HOLD
        if video_time - seen > hold or video_time < seen:
            last_display.pop(tid, None)
            continue
        if tid in active or any(duplicate_box(box, d["box"]) for d in detections):
            continue
        if any(duplicate_box(box, previous) for previous in displayed_lost):
            continue
        displayed_lost.append(box)
        x1, y1, x2, y2 = map(int, box)
        color = STATUS_COLORS["DANGER"] if status == "DANGER" else (160, 160, 160)
        label = f"ID:{tid} DANGER / LOST" if status == "DANGER" else f"ID:{tid} LOST"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(25, y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    for det, state in pending:
        save_fall_event(annotated, det, state, video_time)
    write_debug(debug_rows)
    annotated = draw_debug(annotated, debug_rows, video_time)
    missing_alerts = unresolved_alerts - active
    if missing_alerts:
        h, w = annotated.shape[:2]
        cv2.putText(annotated, "UNRESOLVED FALL ALERT - TRACK LOST", (12, max(25, h-25)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, min(1.0, w/1500)), STATUS_COLORS["DANGER"], 2)
    return annotated, {"unresolved_lost_alerts": len(missing_alerts), "persons": len(detections), **counts, "events": len(fall_events), "video_time": video_time}
