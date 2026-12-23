from flask import Flask, render_template, Response, jsonify,request
from pathlib import Path
from threading import Lock, Thread, Event
import cv2
import time

# 기존 AI 엔진 연결
import fall_engine_v17 as engine

# ==========================================
# 1. Flask 서버 설정
# ==========================================
app = Flask(__name__)
from fall_kakao import install
install(app, engine)

BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "videos"

# 분석 전 원본 영상
VIDEO_PATH = VIDEO_DIR / "fall_test.mp4"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

stream_lock = Lock()

# ==========================================
# 2. 실시간 모니터링 정보
# ==========================================
monitor_data = {
    "persons": 0,
    "NORMAL": 0,
    "WARNING": 0,
    "DANGER": 0,
    "RECOVERY": 0,
    "UNKNOWN": 0,
    "events": 0,
    "video_time": 0,
    "fps": 0,
    "running": False
}


# ==========================================
# 3. 실시간 AI 영상 분석
# ==========================================
class LatestCamera:
    """Capture continuously; retain only the latest frame."""
    def __init__(self, cap):
        self.cap = cap
        self.stop = Event()
        self.lock = Lock()
        self.frame = None
        self.seq = 0
        self.last = 0
        self.thread = Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self.stop.set()
                break
            with self.lock:
                self.frame = frame
                self.seq += 1

    def read(self):
        deadline = time.monotonic() + 3
        while not self.stop.is_set() and time.monotonic() < deadline:
            with self.lock:
                if self.seq != self.last:
                    self.last = self.seq
                    return True, self.frame.copy()
            time.sleep(0.005)
        return False, None

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        self.cap.release()


def generate_frames(source):

    with stream_lock:

        engine.reset_engine()

        # 웹캠 또는 동영상 연결
        webcam = isinstance(source, int)
        camera = None
        if webcam:
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(str(source))

        if not cap.isOpened():
            print("영상 연결 실패 :", source)
            cap.release()
            return

        source_fps = cap.get(cv2.CAP_PROP_FPS)

        if source_fps <= 0:
            source_fps = 30

        frame_count = 0
        if webcam:
            camera = LatestCamera(cap)
        session_start = time.monotonic()

        monitor_data.update({
            "persons": 0,
            "NORMAL": 0,
            "WARNING": 0,
            "DANGER": 0,
            "RECOVERY": 0,
    "UNKNOWN": 0,
            "events": 0,
            "video_time": 0,
            "fps": 0,
            "running": True
        })

        print("[AI 영상 분석 시작]")

        try:
            while cap.isOpened():

                start_time = time.perf_counter()

                success, frame = camera.read() if webcam else cap.read()

                if not success:
                    break

                # 원본 영상 기준 시간
                video_time = time.monotonic() - session_start if webcam else frame_count / source_fps
                if webcam:
                    h, w = frame.shape[:2]
                    scale = min(1.0, 640 / w, 480 / h)
                    if scale < 1:
                        frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
                frame_count += 1

                # 기존 AI 엔진 실행
                frame, stats = engine.process_frame(frame, video_time, webcam=webcam)

                # 모니터링 정보 갱신
                monitor_data.update(stats)

                elapsed = time.perf_counter() - start_time

                monitor_data["fps"] = round(
                    1 / max(elapsed, 0.001), 1
                )

                # 화면 상단 정보 표시
                cv2.putText(
                    frame,
                    f"Persons: {stats['persons']} "
                    f"Danger: {stats['DANGER']}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"FPS: {monitor_data['fps']}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2
                )

                # 웹 전송용 크기 조절
                h, w = frame.shape[:2]

                if not webcam:
                    frame = cv2.resize(frame, (int(w * 720 / h), 720))

                success, buffer = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75 if webcam else 95]
                )

                if not success:
                    continue

                # 원본 영상 재생 속도 유지
                delay = (
                    1 / source_fps
                    - (time.perf_counter() - start_time)
                )

                if delay > 0 and not webcam:
                    time.sleep(delay)

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )

        finally:

            if camera is not None:
                camera.close()
            else:
                cap.release()
            monitor_data["running"] = False

            print("[AI 영상 분석 종료]")
            print("분석 프레임 :", frame_count)
            print("낙상 이벤트 :", monitor_data["events"])


# ==========================================
# 4. 메인 화면
# ==========================================
@app.route("/")
def index():

    return render_template("index_kakao.html")


# ==========================================
# 5. 실시간 AI 영상 전송
# ==========================================
@app.route("/video_feed")
def video_feed():

    mode = request.args.get("mode", "default")

    if mode == "webcam":

        source = 0

    elif mode == "file":

        filename = request.args.get("filename", "")

        source = (VIDEO_DIR / filename).resolve()

        if (
            source.parent != VIDEO_DIR.resolve()
            or source.suffix.lower() not in ALLOWED_EXTENSIONS
            or not source.is_file()
        ):
            return "영상 파일이 없습니다.", 404

    else:

        source = VIDEO_PATH

        if not source.exists():
            return "기본 영상이 없습니다.", 404

    return Response(
        generate_frames(source),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# ==========================================
# 6. 실시간 모니터링 API
# ==========================================
@app.route("/api/status")
def get_status():

    return jsonify(monitor_data.copy())

# ==========================================
# 동영상 목록 조회
# ==========================================
@app.route("/api/videos")
def get_videos():

    files = sorted([
        file.name
        for file in VIDEO_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in ALLOWED_EXTENSIONS
    ])

    return jsonify(files)
# ==========================================
# 7. Flask 서버 실행
# ==========================================
if __name__ == "__main__":

    print("=" * 50)
    print("AI 실시간 낙상 모니터링 시스템")
    print("=" * 50)

    print("원본 영상 :", VIDEO_PATH)
    print("영상 존재 :", VIDEO_PATH.exists())
    print("AI 사용 장치 :", engine.DEVICE)
    print("접속 주소 : http://127.0.0.1:7799")

    app.run(
        host="localhost",
        port=7799,
        debug=False,
        threaded=True #수정이야~~~~~~
    )