"""
人脸追踪独立测试项目
基于 MediaPipe Face Mesh，纯 CPU 运行
功能：摄像头捕获 → 面部关键点检测 → 头部姿态估计 → 可视化
输出：pitch/yaw/roll 角度 + 面部位置，可用于后续驱动 Live2D
"""
import cv2
import numpy as np
import mediapipe as mp
import json
import time
import sys

# ============================================================
# 配置
# ============================================================
CAMERA_INDEX = 0          # 摄像头索引（0 = 默认摄像头）
WINDOW_NAME = "Face Tracker Test"
SHOW_LANDMARKS = True     # 显示面部关键点
SHOW_MESH = True          # 显示面部网格
SHOW_POSE_INFO = True     # 显示姿态信息
OUTPUT_JSON = False       # 是否输出 JSON 到 stdout（供外部程序读取）

# MediaPipe Face Mesh 关键点索引
# 用于姿态估计的关键面部特征点
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_LEFT_CORNER = 33
RIGHT_EYE_RIGHT_CORNER = 263
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291

# 3D 模型点（标准人脸模型）
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (0.0, -330.0, -65.0),        # Chin
    (-225.0, 170.0, -135.0),     # Left eye left corner
    (225.0, 170.0, -135.0),      # Right eye right corner
    (-150.0, -150.0, -125.0),    # Left Mouth corner
    (150.0, -150.0, -125.0)      # Right mouth corner
], dtype=np.float64)


def get_head_pose(landmarks, frame_w, frame_h):
    """从面部关键点计算头部姿态（pitch, yaw, roll）"""
    # 提取 2D 图像点
    image_points = np.array([
        (landmarks[NOSE_TIP].x * frame_w, landmarks[NOSE_TIP].y * frame_h),
        (landmarks[CHIN].x * frame_w, landmarks[CHIN].y * frame_h),
        (landmarks[LEFT_EYE_LEFT_CORNER].x * frame_w, landmarks[LEFT_EYE_LEFT_CORNER].y * frame_h),
        (landmarks[RIGHT_EYE_RIGHT_CORNER].x * frame_w, landmarks[RIGHT_EYE_RIGHT_CORNER].y * frame_h),
        (landmarks[LEFT_MOUTH_CORNER].x * frame_w, landmarks[LEFT_MOUTH_CORNER].y * frame_h),
        (landmarks[RIGHT_MOUTH_CORNER].x * frame_w, landmarks[RIGHT_MOUTH_CORNER].y * frame_h),
    ], dtype=np.float64)

    # 相机内参（近似值）
    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    # PnP 求解
    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None, None

    # 旋转向量 → 旋转矩阵 → 欧拉角
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = cv2.hconcat((rotation_matrix, translation_vector))  # 3x4
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

    pitch = float(euler_angles[0, 0])  # 上下点头
    yaw = float(euler_angles[1, 0])    # 左右摇头
    roll = float(euler_angles[2, 0])   # 左右歪头

    return pitch, yaw, roll


def get_face_position(landmarks, frame_w, frame_h):
    """获取面部中心位置（归一化坐标 -1~1）"""
    # 用鼻子和两眼中心作为面部位置
    nose = landmarks[NOSE_TIP]
    left_eye = landmarks[33]
    right_eye = landmarks[263]

    center_x = (nose.x + left_eye.x + right_eye.x) / 3
    center_y = (nose.y + left_eye.y + right_eye.y) / 3

    # 转换到 -1 ~ 1 范围（0,0 = 屏幕中心）
    x = (center_x - 0.5) * 2
    y = (center_y - 0.5) * 2

    return x, y


def get_eye_data(landmarks):
    """获取眼睛数据（眨眼检测用的纵横比）"""
    # 左眼关键点
    left_eye_top = landmarks[159]
    left_eye_bottom = landmarks[145]
    left_eye_left = landmarks[33]
    left_eye_right = landmarks[133]

    left_height = abs(left_eye_top.y - left_eye_bottom.y)
    left_width = abs(left_eye_left.x - left_eye_right.x)
    left_ratio = left_height / left_width if left_width > 0 else 0

    # 右眼关键点
    right_eye_top = landmarks[386]
    right_eye_bottom = landmarks[374]
    right_eye_left = landmarks[362]
    right_eye_right = landmarks[263]

    right_height = abs(right_eye_top.y - right_eye_bottom.y)
    right_width = abs(right_eye_left.x - right_eye_right.x)
    right_ratio = right_height / right_width if right_width > 0 else 0

    return left_ratio, right_ratio


def get_mouth_data(landmarks):
    """获取嘴巴数据"""
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_corner = landmarks[61]
    right_corner = landmarks[291]

    height = abs(upper_lip.y - lower_lip.y)
    width = abs(left_corner.x - right_corner.x)
    openness = height / width if width > 0 else 0

    return openness


def main():
    print("=" * 50)
    print("  人脸追踪独立测试")
    print("  基于 MediaPipe Face Mesh")
    print("  按 'q' 退出 | 'l' 切换关键点 | 'm' 切换网格 | 'j' JSON输出")
    print("=" * 50)

    # 初始化 MediaPipe
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,               # 检测1张脸（你一个人用）
        refine_landmarks=True,         # 包含虹膜关键点
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))

    # 打开摄像头
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 (index={CAMERA_INDEX})")
        sys.exit(1)

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"✅ 摄像头已打开: {actual_w}x{actual_h}")

    global SHOW_LANDMARKS, SHOW_MESH, OUTPUT_JSON
    fps_counter = 0
    fps_time = time.time()
    fps_display = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头画面")
                break

            # 水平翻转（镜像效果）
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # MediaPipe 需要 RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            # FPS 计算
            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                fps_display = fps_counter
                fps_counter = 0
                fps_time = time.time()

            face_detected = False
            tracking_data = {}

            if results.multi_face_landmarks:
                face_detected = True
                face_landmarks = results.multi_face_landmarks[0]
                landmarks = face_landmarks.landmark

                # 绘制面部网格
                if SHOW_MESH and SHOW_LANDMARKS:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                elif SHOW_LANDMARKS:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=drawing_spec,
                        connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_contours_style()
                    )

                # 计算头部姿态
                pitch, yaw, roll = get_head_pose(landmarks, w, h)
                face_x, face_y = get_face_position(landmarks, w, h)
                left_eye_ratio, right_eye_ratio = get_eye_data(landmarks)
                mouth_openness = get_mouth_data(landmarks)

                # 眨眼检测
                EYE_THRESH = 0.15
                left_blink = left_eye_ratio < EYE_THRESH
                right_blink = right_eye_ratio < EYE_THRESH

                tracking_data = {
                    "face_detected": True,
                    "head_pose": {
                        "pitch": round(pitch, 2),   # 上下
                        "yaw": round(yaw, 2),       # 左右
                        "roll": round(roll, 2),      # 歪头
                    },
                    "face_position": {
                        "x": round(face_x, 3),      # -1~1
                        "y": round(face_y, 3),       # -1~1
                    },
                    "eyes": {
                        "left_ratio": round(left_eye_ratio, 3),
                        "right_ratio": round(right_eye_ratio, 3),
                        "left_blink": left_blink,
                        "right_blink": right_blink,
                    },
                    "mouth": {
                        "openness": round(mouth_openness, 3),
                    }
                }

                # 绘制姿态信息
                if SHOW_POSE_INFO:
                    y_offset = 30
                    info_lines = [
                        f"FPS: {fps_display}",
                        f"Pitch(上下): {pitch:+.1f} deg",
                        f"Yaw(左右):   {yaw:+.1f} deg",
                        f"Roll(歪头):  {roll:+.1f} deg",
                        f"Face X: {face_x:+.3f}",
                        f"Face Y: {face_y:+.3f}",
                        f"Left Eye:  {'CLOSED' if left_blink else 'OPEN'} ({left_eye_ratio:.3f})",
                        f"Right Eye: {'CLOSED' if right_blink else 'OPEN'} ({right_eye_ratio:.3f})",
                        f"Mouth:     {mouth_openness:.3f}",
                    ]
                    for line in info_lines:
                        cv2.putText(frame, line, (10, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        y_offset += 20

                    # 绘制头部方向指示器
                    center_x, center_y = w - 80, 80
                    cv2.circle(frame, (center_x, center_y), 40, (100, 100, 100), 1)
                    # 用 yaw/pitch 控制点的位置
                    indicator_x = int(center_x + yaw * 0.3)
                    indicator_y = int(center_y + pitch * 0.3)
                    cv2.circle(frame, (indicator_x, indicator_y), 8, (0, 255, 255), -1)
                    cv2.putText(frame, "HEAD", (center_x - 20, center_y + 55),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

            else:
                cv2.putText(frame, "NO FACE DETECTED", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                tracking_data = {"face_detected": False}

            # 状态栏
            status = f"FPS:{fps_display} | L:landmarks{'ON' if SHOW_LANDMARKS else 'OFF'} | M:mesh{'ON' if SHOW_MESH else 'OFF'} | J:JSON{'ON' if OUTPUT_JSON else 'OFF'}"
            cv2.putText(frame, status, (10, h - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

            # JSON 输出
            if OUTPUT_JSON:
                print(json.dumps(tracking_data, ensure_ascii=False), flush=True)

            cv2.imshow(WINDOW_NAME, frame)

            # 按键处理
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                SHOW_LANDMARKS = not SHOW_LANDMARKS
                print(f"关键点显示: {'ON' if SHOW_LANDMARKS else 'OFF'}")
            elif key == ord('m'):
                SHOW_MESH = not SHOW_MESH
                print(f"网格显示: {'ON' if SHOW_MESH else 'OFF'}")
            elif key == ord('j'):
                OUTPUT_JSON = not OUTPUT_JSON
                print(f"JSON输出: {'ON' if OUTPUT_JSON else 'OFF'}")

    except KeyboardInterrupt:
        print("\n中断")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()
        print("已退出")


if __name__ == "__main__":
    main()
