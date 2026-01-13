# Implementation Plan: YOLO Person Detection

## Overview

实现 YOLOv8n 和 YOLO11n 人体检测功能，包括创建独立的 YOLO 检测器模块和集成到现有 Vue 组件。

## Tasks

- [x] 1. 实现 YoloDetector 核心模块
  - [x] 1.1 创建 YoloDetector 类基础结构
    - 在 `src/yoloDetector.ts` 中定义 Detection 和 YoloConfig 接口
    - 实现 YoloDetector 类构造函数和配置处理
    - 实现 load() 方法加载 ONNX 模型
    - 实现 dispose() 方法释放资源
    - _Requirements: 1.1, 1.6, 5.3_

  - [x] 1.2 实现图像预处理
    - 实现 preprocess() 方法将输入调整为 640x640
    - 实现像素值归一化到 [0, 1]
    - 实现 NCHW 格式转换
    - _Requirements: 1.2_

  - [x] 1.3 实现后处理和 NMS
    - 实现 postprocess() 方法解析 YOLO 输出
    - 实现 NMS 算法过滤重叠框
    - 实现置信度过滤和人体类别过滤
    - _Requirements: 1.3, 1.4, 1.5, 1.6_

  - [x] 1.4 实现 detect() 方法
    - 组合预处理、推理、后处理流程
    - 实现错误处理和日志
    - _Requirements: 1.2, 1.3, 1.4, 6.2_

- [x] 2. 集成到 home.vue 组件
  - [x] 2.1 添加 YOLO 模型选项
    - 在 DetectorType 中添加 "yolov8" 和 "yolo11"
    - 在模型选择下拉框中添加对应选项
    - _Requirements: 2.1, 3.1_

  - [x] 2.2 实现 YOLO 模型加载逻辑
    - 在 loadModels() 中添加 YOLO 模型加载分支
    - 实现模型复用逻辑
    - _Requirements: 2.1, 3.1, 5.4_

  - [x] 2.3 实现 YOLO 检测结果绘制
    - 创建 drawYoloDetections() 函数
    - 实现边界框绘制和颜色分配
    - 实现标签绘制
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [x] 2.4 实现 YOLO 分析文本更新
    - 在 summarize() 中添加 YOLO 检测结果汇总
    - 显示人数和平均置信度
    - _Requirements: 2.2, 2.4, 3.2, 3.4_

  - [x] 2.5 集成到推理循环
    - 在 stepInference() 中添加 YOLO 检测分支
    - 确保正确调用绘制和汇总函数
    - _Requirements: 2.3, 3.3, 5.2_

  - [x] 2.6 实现资源清理
    - 在 stop() 和 onBeforeUnmount() 中添加 YOLO 检测器清理
    - _Requirements: 5.3_

- [ ] 3. Checkpoint - 功能验证
  - 确保所有代码编译通过
  - 手动测试 YOLOv8n 和 YOLO11n 检测功能
  - 验证检测结果可视化正确
  - 如有问题请询问用户

- [ ]* 4. 属性测试（可选）
  - [ ]* 4.1 编写预处理属性测试
    - **Property 1: Preprocessing Output Dimensions**
    - **Validates: Requirements 1.2**

  - [ ]* 4.2 编写检测结果结构属性测试
    - **Property 2: Detection Result Structure Invariant**
    - **Validates: Requirements 1.4**

  - [ ]* 4.3 编写后处理过滤属性测试
    - **Property 3: Post-processing Filters**
    - **Validates: Requirements 1.3, 1.5, 1.6**

  - [ ]* 4.4 编写坐标缩放属性测试
    - **Property 4: Coordinate Scaling Consistency**
    - **Validates: Requirements 4.4**

## Notes

- 任务标记 `*` 的为可选任务，可跳过以加快 MVP 开发
- 每个任务都引用了具体的需求以便追溯
- 检查点用于增量验证
- 属性测试验证通用正确性属性
