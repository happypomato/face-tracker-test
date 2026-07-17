"""双目摄像头人脸识别测试 — 输出到日志文件"""
import cv2
import mediapipe as mp
import time
import sys
import os

LOG_PATH = os.path.join(os.path.dirname(__file__), "test_log.txt")
log = open(LOG_PATH, "w", encoding="utf-8")

def out(msg):
    log.write(msg + "\n")
    log.flush()
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()

out("=" * 50)
out("  双目摄像头人脸识别测试")
out("  日志写入: " + LOG_PATH)
out("=" * 50)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

cap0 = cv2.VideoCapture(0)
cap1 = cv2.VideoCapture(1)

if not cap0.isOpened():
    out("❌ 摄像头0打开失败")
    sys.exit(1)
if not cap1.isOpened():
    out("❌ 摄像头1打开失败")
    sys.exit(1)

for cap in [cap0, cap1]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

out("✅ 双目摄像头已打开，请站到摄像头前面")
out("")

tick = 0
try:
    while True:
        ret0, f0 = cap0.read()
        ret1, f1 = cap1.read()
        if not ret0 or not ret1:
            time.sleep(0.05)
            continue

        f0 = cv2.flip(f0, 1)
        f1 = cv2.flip(f1, 1)
        r0 = face_mesh.process(cv2.cvtColor(f0, cv2.COLOR_BGR2RGB))
        r1 = face_mesh.process(cv2.cvtColor(f1, cv2.COLOR_BGR2RGB))

        c0 = "✅" if r0.multi_face_landmarks else "❌"
        c1 = "✅" if r1.multi_face_landmarks else "❌"

        extra = ""
        if r0.multi_face_landmarks:
            lm = r0.multi_face_landmarks[0].landmark
            ed = abs(lm[263].x - lm[33].x)
            nose = lm[1]
            extra += f"  cam0: 眼距={ed:.3f} 鼻子({nose.x:.2f},{nose.y:.2f})"
        if r1.multi_face_landmarks:
            lm = r1.multi_face_landmarks[0].landmark
            ed = abs(lm[263].x - lm[33].x)
            nose = lm[1]
            extra += f"  cam1: 眼距={ed:.3f} 鼻子({nose.x:.2f},{nose.y:.2f})"

        # 每10帧(~0.5秒)输出一次
        if tick % 10 == 0:
            out(f"[{tick:>4d}] cam0={c0}  cam1={c1}{extra}")

        # 每次检测到人脸时抓一帧保存（仅第一次）
        if tick == 0 or (tick < 5 and (r0.multi_face_landmarks or r1.multi_face_landmarks)):
            if r0.multi_face_landmarks:
                cv2.imwrite("detected_cam0.png", f0)
            if r1.multi_face_landmarks:
                cv2.imwrite("detected_cam1.png", f1)

        tick += 1
        time.sleep(0.05)

except KeyboardInterrupt:
    out("\n用户中断")

out(f"\n共处理 {tick} 帧")
cap0.release()
cap1.release()
face_mesh.close()
log.close()
out("完成")
