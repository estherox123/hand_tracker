import cv2
import pandas as pd
import time
import sys
import os

# ------------------------------------------------------------
# [중요] 여기에 동영상 파일 경로를 넣으세요!
# ------------------------------------------------------------
# 팁: 파인더(Finder)에 있는 동영상 파일을 끌어다가
# 따옴표 안에 넣으면 경로가 자동으로 입력됩니다.
VIDEO_PATH = "/Users/apple/Desktop/packing.mp4" 
# ------------------------------------------------------------

# MediaPipe 모듈 불러오기 (에러 방지용 직접 호출)
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_drawing

# 1. 모델 초기화
print("⏳ 모델을 불러오는 중...")
try:
    hands = mp_hands.Hands(
        static_image_mode=False,     # 동영상 모드
        max_num_hands=2,             # 최대 손 개수
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
except Exception as e:
    print(f"🚨 모델 초기화 실패: {e}")
    sys.exit()

# 2. 동영상 파일 열기
print(f"📂 파일 여는 중: {VIDEO_PATH}")

if not os.path.exists(VIDEO_PATH):
    print("🚨 [에러] 파일을 찾을 수 없습니다! 경로를 확인해주세요.")
    print("팁: 파인더에서 파일을 VS Code로 드래그하면 전체 경로가 입력됩니다.")
    sys.exit()

# ★★★ 여기가 핵심입니다: 숫자 0 대신 파일 경로를 넣습니다 ★★★
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("🚨 [에러] 동영상을 열 수 없습니다. (파일 손상 또는 코덱 문제)")
    sys.exit()

# 3. 데이터 분석 시작
data_log = []
frame_count = 0
start_time = time.time()

print("✅ 분석 시작! (화면을 끄려면 'q'를 누르세요)")

while cap.isOpened():
    ret, frame = cap.read()
    
    # 영상이 끝나면 루프 종료
    if not ret:
        print("🎬 동영상 재생이 끝났습니다.")
        break
    
    frame_count += 1
    
    # (선택) 처리 속도가 너무 느리면 아래 주석을 풀어서 해상도를 줄이세요
    # frame = cv2.resize(frame, (960, 540))

    # BGR -> RGB 변환
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    
    # AI 추론 (손 찾기)
    results = hands.process(image)
    
    # 그리기 모드 전환
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # 현재 재생 시간 계산 (초 단위)
    current_time_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    # 손이 감지되면 데이터 저장 및 그리기
    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            
            # 뼈대 그리기
            mp_drawing.draw_landmarks(
                image, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )
            
            # 21개 관절 좌표 저장
            for i, lm in enumerate(hand_landmarks.landmark):
                data_log.append({
                    'timestamp': round(current_time_sec, 3),
                    'frame': frame_count,
                    'hand_index': hand_idx,       # 0: 첫번째 손, 1: 두번째 손
                    'landmark_id': i,             # 0~20번 관절
                    'x': lm.x,                    # 0.0 ~ 1.0 (가로 위치)
                    'y': lm.y,                    # 0.0 ~ 1.0 (세로 위치)
                    'z': lm.z                     # 상대적 깊이
                })
    
    # 화면 보여주기
    cv2.imshow('Video Analysis Result', image)
    
    # 'q' 키를 누르면 중간에 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# 4. CSV 파일로 저장
if data_log:
    # 파일명 뒤에 _result.csv를 붙여서 저장
    output_filename = f"{os.path.splitext(os.path.basename(VIDEO_PATH))[0]}_result.csv"
    df = pd.DataFrame(data_log)
    df.to_csv(output_filename, index=False)
    print(f"🎉 저장 완료! 파일명: {output_filename} (총 {len(df)}개 데이터)")
else:
    print("⚠️ 손이 감지되지 않았습니다.")