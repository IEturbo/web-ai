# Requirements Document

## Introduction

为现有的视频识别应用添加 YOLOv8 和 YOLO11n 人体检测算法支持。系统将使用 ONNX Runtime Web 在浏览器中运行这些模型，实现实时人体检测功能，与现有的 MoveNet、BlazeFace、COCO-SSD 检测器并列作为可选检测模型。

## Glossary

- **YOLO_Detector**: 基于 ONNX Runtime 的 YOLO 模型检测器模块
- **Detection_Result**: 包含边界框坐标、类别、置信度的检测结果对象
- **ONNX_Session**: ONNX Runtime 推理会话实例
- **NMS**: 非极大值抑制算法，用于过滤重叠检测框
- **Video_Frame**: 从视频源获取的单帧图像数据

## Requirements

### Requirement 1: YOLO 检测器模块

**User Story:** As a developer, I want a reusable YOLO detector module, so that I can easily integrate YOLO models into the application.

#### Acceptance Criteria

1. THE YOLO_Detector SHALL load ONNX model files from the specified path
2. WHEN the YOLO_Detector receives a video frame, THE YOLO_Detector SHALL preprocess it to the model's expected input format (640x640, normalized)
3. WHEN inference completes, THE YOLO_Detector SHALL apply NMS to filter overlapping detections
4. THE YOLO_Detector SHALL return Detection_Result objects containing bounding box coordinates (x, y, width, height), class ID, class name, and confidence score
5. WHEN filtering for person detection, THE YOLO_Detector SHALL only return detections with class ID 0 (person class in COCO)
6. THE YOLO_Detector SHALL support configurable confidence threshold (default 0.5) and IoU threshold (default 0.45)

### Requirement 2: YOLOv8n 模型集成

**User Story:** As a user, I want to select YOLOv8n as a detection model, so that I can use this efficient model for person detection.

#### Acceptance Criteria

1. WHEN the user selects "YOLOv8n" from the model dropdown, THE System SHALL load the yolov8n.onnx model
2. WHEN YOLOv8n model is loaded, THE System SHALL display "YOLOv8n (人体检测)" in the analysis text
3. WHEN detection runs with YOLOv8n, THE System SHALL draw bounding boxes around detected persons on the canvas
4. WHEN detection runs with YOLOv8n, THE System SHALL display person count and average confidence in the analysis section

### Requirement 3: YOLO11n 模型集成

**User Story:** As a user, I want to select YOLO11n as a detection model, so that I can use the latest YOLO model for person detection.

#### Acceptance Criteria

1. WHEN the user selects "YOLO11n" from the model dropdown, THE System SHALL load the yolo11n.onnx model
2. WHEN YOLO11n model is loaded, THE System SHALL display "YOLO11n (人体检测)" in the analysis text
3. WHEN detection runs with YOLO11n, THE System SHALL draw bounding boxes around detected persons on the canvas
4. WHEN detection runs with YOLO11n, THE System SHALL display person count and average confidence in the analysis section

### Requirement 4: 检测结果可视化

**User Story:** As a user, I want to see detection results visually on the video, so that I can understand what the model detected.

#### Acceptance Criteria

1. WHEN a person is detected, THE System SHALL draw a colored bounding box around the person
2. WHEN multiple persons are detected, THE System SHALL use different colors for each person's bounding box
3. THE System SHALL display a label above each bounding box showing "人物 N (XX%)" where N is the person number and XX is the confidence percentage
4. THE System SHALL scale bounding boxes correctly to match the canvas size regardless of video resolution

### Requirement 5: 性能优化

**User Story:** As a user, I want smooth real-time detection, so that I can use the application without lag.

#### Acceptance Criteria

1. THE System SHALL use WebGPU backend for ONNX Runtime when available, falling back to WebGL or WASM
2. THE System SHALL limit inference frequency to maintain smooth video playback (minimum 50ms between inferences)
3. WHEN the detection is stopped, THE System SHALL properly dispose of the ONNX session to free memory
4. THE System SHALL reuse loaded models when switching between camera and file sources

### Requirement 6: 错误处理

**User Story:** As a user, I want clear feedback when something goes wrong, so that I can understand and resolve issues.

#### Acceptance Criteria

1. IF the ONNX model file fails to load, THEN THE System SHALL display an error message to the user
2. IF inference fails, THEN THE System SHALL log the error and continue attempting detection on subsequent frames
3. IF WebGPU is not available, THEN THE System SHALL fall back to WebGL or WASM backend and log the fallback
