import os, json, secrets, time
from queue import Queue, Full
from datetime import datetime
from threading import Thread, Lock
from urllib.parse import urlencode
import requests
from flask import session, request, redirect, jsonify

REDIRECT_URI = 'http://localhost:7799/test_kakao_callback'
TOKEN_URL = 'https://kauth.kakao.com/oauth/token'
SEND_URL = 'https://kapi.kakao.com/v2/api/talk/memo/default/send'

def install(app, engine):
    app.secret_key = os.environ.get('FLASK_SECRET_KEY') or secrets.token_hex(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax')
    key = os.environ.get('KAKAO_REST_API_KEY', '')
    secret = os.environ.get('KAKAO_CLIENT_SECRET', '')
    lock = Lock()
    token = {}
    status = {'message': '카카오톡 미연결'}
    jobs = Queue(maxsize=32)

    def token_request(data):
        if secret:
            data['client_secret'] = secret
        r = requests.post(TOKEN_URL, data=data, timeout=10)
        r.raise_for_status()
        return r.json()

    def access():
        with lock:
            if not token.get('access_token'):
                raise RuntimeError('카카오 로그인 필요')
            if time.time() >= token['expires'] - 60:
                result = token_request({'grant_type':'refresh_token','client_id':key,'refresh_token':token.get('refresh_token','')})
                token.update(result)
                token['expires'] = time.time() + result['expires_in']
            return token['access_token']

    def worker():
        while True:
            msg = jobs.get()
            try:
                template = {'object_type':'text','text':msg,'link':{'web_url':'https://kakao.com','mobile_web_url':'https://kakao.com'},'button_title':'확인하기'}
                r = requests.post(SEND_URL, headers={'Authorization':'Bearer '+access()}, data={'template_object':json.dumps(template,ensure_ascii=False)}, timeout=10)
                r.raise_for_status()
                if r.json().get('result_code') != 0:
                    raise RuntimeError('카카오 API 발송 실패')
                status['message'] = '카카오톡 API 전송 성공'
            except Exception as e:
                status['message'] = '발송 실패: '+type(e).__name__+' (인증 및 네트워크 확인)'
            finally:
                jobs.task_done()
    Thread(target=worker, daemon=True).start()

    def enqueue(msg):
        if not token.get('access_token'):
            status['message'] = '미발송: 카카오 로그인 필요'
            return False
        try:
            jobs.put_nowait(msg)
            status['message'] = '발송 대기'
            return True
        except Full:
            status['message'] = '미발송: 대기열 가득 참'
            return False

    @app.get('/kakao/login')
    def kakao_login():
        if not key:
            return 'KAKAO_REST_API_KEY 환경변수를 설정하세요.', 400
        state = secrets.token_urlsafe(32)
        session['kakao_state'] = state
        return redirect('https://kauth.kakao.com/oauth/authorize?'+urlencode({'client_id':key,'redirect_uri':REDIRECT_URI,'response_type':'code','scope':'talk_message','state':state}))

    @app.get('/test_kakao_callback')
    def kakao_callback():
        state = session.pop('kakao_state', None)
        if not state or state != request.args.get('state') or not request.args.get('code'):
            return '카카오 인증 실패. 다시 연결하세요.', 400
        try:
            result = token_request({'grant_type':'authorization_code','client_id':key,'redirect_uri':REDIRECT_URI,'code':request.args['code']})
            with lock:
                token.clear(); token.update(result); token['expires'] = time.time()+result['expires_in']
            status['message'] = '카카오톡 인증 완료'
            return redirect('/')
        except Exception:
            return '토큰 발급 실패: 앱 설정과 Client Secret을 확인하세요.', 400

    @app.post('/kakao/test')
    def kakao_test():
        ok = enqueue('[테스트] AI 낙상 감지 시스템 연결 확인')
        return jsonify(ok=ok, message=status['message'])

    @app.get('/kakao/status')
    def kakao_status():
        return jsonify(connected=bool(token.get('access_token')), message=status['message'])

    original = engine.save_fall_event
    def save_and_notify(frame, det, state, video_time):
        before = len(engine.fall_events)
        result = original(frame, det, state, video_time)
        if len(engine.fall_events) > before:
            event = engine.fall_events[-1]
            queued = enqueue(f"[낙상 위험 감지] ID: {event['track_id']}\n기록 시간: {event['recorded_at']}\n위험 지속: {event['fall_duration']}초\n실시간 또는 테스트 영상의 감지 결과입니다. 실제 안전 상태를 확인하세요.")
            if queued:
                state["kakao_pending_recovery"] = event["track_id"]
        return result
    engine.save_fall_event = save_and_notify

    original_update = engine.update_person_state
    def update_and_notify(det, video_time, webcam=False):
        state = original_update(det, video_time, webcam=webcam)
        if ("kakao_pending_recovery" in state
                and state["status"] == "NORMAL"
                and not state.get("had_fall", False)):
            original_id = state["kakao_pending_recovery"]
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if enqueue(f"[정상 자세 복귀 감지] ID: {original_id}\n"
                       f"기록 시간: {now}\n현재 상태: NORMAL\n"
                       "실시간 또는 테스트 영상의 판단 결과입니다. 부상 여부와 실제 안전 상태를 확인하세요."):
                state.pop("kakao_pending_recovery", None)
        return state
    engine.update_person_state = update_and_notify
