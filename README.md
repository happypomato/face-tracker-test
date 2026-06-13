# 人脸追踪独立测试项目

## 简介
基于 MediaPipe Face Mesh 的实时人脸追踪测试工具。纯 CPU 运行，不依赖 GPU。

## 功能
- 实时面部关键点检测（468个点）
- 头部姿态估计（pitch/yaw/roll）
- 面部位置追踪（归一化坐标）
- 眨眼检测
- 嘴巴张合检测
- 可视化叠加显示
- JSON 数据输出（供外部程序读取）

## 启动方式
```
cd ~/face-tracker-test
.venv/Scripts/python face_tracker.py
```

或者直接双击 `start.bat`

## 按键操作
| 按键 | 功能 |
|------|------|
| q | 退出 |
| l | 切换关键点显示 |
| m | 切换网格显示 |
| j | 切换 JSON 输出到控制台 |

## 输出数据格式（JSON）
```json
{
  "face_detected": true,
  "head_pose": {"pitch": 5.2, "yaw": -3.1, "roll": 1.0},
  "face_position": {"x": 0.15, "y": -0.08},
  "eyes": {"left_ratio": 0.25, "right_ratio": 0.23, "left_blink": false, "right_blink": false},
  "mouth": {"openness": 0.05}
}
```

## 与 Open-LLM-VTuber 的关系
本项目是**独立测试**环境，用于验证人脸追踪效果。
测试通过后，再将追踪能力集成到 Open-LLM-VTuber 中。
