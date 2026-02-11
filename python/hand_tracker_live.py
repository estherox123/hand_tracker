import cv2
import pandas as pd
import time
import sys
import os

# 1. [수정] MediaPipe 직접 호출 (에러 방지)
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_drawing

# 2. 동영상 파일 경로 확인
# (터미널에서 파일을 끌어다 놓으셔도 됩니다)
VIDEO_PATH = "typing.mp4" 

# 3. 모델 초기화
try:
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
except Exception as e:
    print(f"🚨 모델 초기화 중 에러 발생: {e}")
    sys.exit()

print(f"📂 동영상 로드 중: {VIDEO_PATH}")

if not os.path.exists(VIDEO_PATH):
    print("🚨 [에러] 파일이 존재하지 않습니다. 경로를 확인해주세요.")
    sys.exit()

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("🚨 [에러] 영상을 열 수 없습니다.")
    sys.exit()

# 4. 데이터 수집 루프
data_log = []
start_time = time.time()
frame_count = 0

print("✅ 분석 시작! (중단하려면 'q' 키)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("🎬 영상 종료")
        break
    
    frame_count += 1
    
    # BGR -> RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    
    # 추론
    results = hands.process(image)
    
    # 그리기 위해 다시 BGR
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 # 초 단위

    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            
            # 그리기
            mp_drawing.draw_landmarks(
                image, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )
            
            # 데이터 저장
            for i, lm in enumerate(hand_landmarks.landmark):
                data_log.append({
                    'timestamp': round(current_time, 3),
                    'frame': frame_count,
                    'hand_index': hand_idx,
                    'landmark_id': i,
                    'x': lm.x,
                    'y': lm.y,
                    'z': lm.z
                })
    
    cv2.imshow('PoC Hand Tracking', image)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# CSV 저장
if data_log:
    df = pd.DataFrame(data_log)
    output_name = f"result_{int(time.time())}.csv"
    csv_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csv")
    os.makedirs(csv_dir, exist_ok=True)
    output_path = os.path.join(csv_dir, output_name)
    df.to_csv(output_path, index=False)
    print(f"🎉 성공! 데이터 저장됨: {output_path}")
else:
    print("⚠️ 손이 감지되지 않았거나 데이터가 없습니다.")