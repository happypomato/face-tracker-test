"""
人脸追踪 WebSocket 服务
- 摄像头捕获 → MediaPipe Face Mesh → 计算 face position / head pose
- 通过 WebSocket (port 12400) 广播 JSON 数据给前端
- 前端 JS 连接后可用坐标驱动 Live2D 模型
"""
import asyncio
import threading
import cv2
import numpy as np
import mediapipe as mp
import json
import time
import sys
from websockets.asyncio.server import serve

# ============================================================
# 配置
# ============================================================
WS_HOST = "localhost"
WS_PORT = 12400
CAMERA_INDEX = 0

# MediaPipe Face Mesh 关键点索引
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_LEFT_CORNER = 33
RIGHT_EYE_RIGHT_CORNER = 263
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)


def get_head_pose(landmarks, frame_w, frame_h):
    image_points = np.array([
        (landmarks[NOSE_TIP].x * frame_w, landmarks[NOSE_TIP].y * frame_h),
        (landmarks[CHIN].x * frame_w, landmarks[CHIN].y * frame_h),
        (landmarks[LEFT_EYE_LEFT_CORNER].x * frame_w, landmarks[LEFT_EYE_LEFT_CORNER].y * frame_h),
        (landmarks[RIGHT_EYE_RIGHT_CORNER].x * frame_w, landmarks[RIGHT_EYE_RIGHT_CORNER].y * frame_h),
        (landmarks[LEFT_MOUTH_CORNER].x * frame_w, landmarks[LEFT_MOUTH_CORNER].y * frame_h),
        (landmarks[RIGHT_MOUTH_CORNER].x * frame_w, landmarks[RIGHT_MOUTH_CORNER].y * frame_h),
    ], dtype=np.float64)

    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None, None, None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = cv2.hconcat((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

    return float(euler_angles[0, 0]), float(euler_angles[1, 0]), float(euler_angles[2, 0])


def get_face_position(landmarks):
    nose = landmarks[NOSE_TIP]
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    center_x = (nose.x + left_eye.x + right_eye.x) / 3
    center_y = (nose.y + left_eye.y + right_eye.y) / 3
    return (center_x - 0.5) * 2, (center_y - 0.5) * 2


def get_eye_data(landmarks):
    left_h = abs(landmarks[159].y - landmarks[145].y)
    left_w = abs(landmarks[33].x - landmarks[133].x)
    left_ratio = left_h / left_w if left_w > 0 else 0

    right_h = abs(landmarks[386].y - landmarks[374].y)
    right_w = abs(landmarks[362].x - landmarks[263].x)
    right_ratio = right_h / right_w if right_w > 0 else 0

    return left_ratio, right_ratio


# ============================================================
# 共享状态：摄像头线程写，WebSocket 广播读
# ============================================================
latest_data = {"face_detected": False}
data_lock = threading.Lock()


# ============================================================
# WebSocket 广播
# ============================================================
connected_clients = set()
loop_ref = None  # 事件循环引用


async def ws_handler(websocket):
    connected_clients.add(websocket)
    print(f"[WS] 客户端已连接 (总数: {len(connected_clients)})")
    try:
        async for _ in websocket:
            pass
    finally:
        connected_clients.discard(websocket)
        print(f"[WS] 客户端已断开 (总数: {len(connected_clients)})")


async def broadcast_loop():
    """定期向所有客户端广播最新数据"""
    while True:
        if connected_clients:
            with data_lock:
                msg = json.dumps(latest_data, ensure_ascii=False)
            stale = set()
            for ws in list(connected_clients):
                try:
                    await ws.send(msg)
                except Exception:
                    stale.add(ws)
            connected_clients.difference_update(stale)
        await asyncio.sleep(0.033)  # ~30fps


# ============================================================
# 摄像头线程（阻塞操作，独立线程）
# ============================================================
def camera_thread():
    global latest_data

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 (index={CAMERA_INDEX})", flush=True)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"✅ 摄像头已打开: {actual_w}x{actual_h}", flush=True)

    fps_counter = 0
    fps_time = time.time()
    fps_display = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                fps_display = fps_counter
                fps_counter = 0
                fps_time = time.time()

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                pitch, yaw, roll = get_head_pose(landmarks, w, h)
                face_x, face_y = get_face_position(landmarks)
                left_ratio, right_ratio = get_eye_data(landmarks)

                data = {
                    "face_detected": True,
                    "face_x": round(face_x, 3),
                    "face_y": round(face_y, 3),
                    "head_pitch": round(pitch, 1),
                    "head_yaw": round(yaw, 1),
                    "head_roll": round(roll, 1),
                    "left_eye_open": round(left_ratio, 3),
                    "right_eye_open": round(right_ratio, 3),
                    "left_blink": left_ratio < 0.15,
                    "right_blink": right_ratio < 0.15,
                    "fps": fps_display,
                }
            else:
                data = {"face_detected": False, "fps": fps_display}

            with data_lock:
                latest_data = data

            time.sleep(0.033)  # ~30fps

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        face_mesh.close()
        print("摄像头已关闭", flush=True)


# ============================================================
# 启动
# ============================================================
async def main():
    print("=" * 50, flush=True)
    print("  人脸追踪 WebSocket 服务", flush=True)
    print(f"  WebSocket: ws://{WS_HOST}:{WS_PORT}", flush=True)
    print("  Ctrl+C 退出", flush=True)
    print("=" * 50, flush=True)

    # 启动摄像头线程
    cam = threading.Thread(target=camera_thread, daemon=True)
    cam.start()

    # 启动 WebSocket 服务 + 广播循环
    async with serve(ws_handler, WS_HOST, WS_PORT):
        print(f"✅ WebSocket 服务已启动: ws://{WS_HOST}:{WS_PORT}", flush=True)
        await broadcast_loop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n已退出", flush=True)
