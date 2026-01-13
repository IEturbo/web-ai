# Design Document: YOLO Person Detection

## Overview

本设计为视频识别应用添加 YOLOv8n 和 YOLO11n 人体检测功能。核心是创建一个独立的 YOLO 检测器模块 (`yoloDetector.ts`)，使用 ONNX Runtime Web 进行模型推理，并集成到现有的 Vue 组件中。

## Architecture

```mermaid
graph TB
    subgraph UI Layer
        Home[home.vue]
        Select[Model Selector]
        Canvas[Detection Canvas]
    end
    
    subgraph Detection Layer
        YD[YoloDetector]
        ORT[ONNX Runtime Web]
    end
    
    subgraph Models
        V8[yolov8n.onnx]
        V11[yolo11n.onnx]
    end
    
    Home --> Select
    Home --> Canvas
    Select --> YD
    YD --> ORT
    ORT --> V8
    ORT --> V11
    YD --> Canvas
```

## Components and Interfaces

### YoloDetector Class

```typescript
// src/yoloDetector.ts

import * as ort from 'onnxruntime-web';

export interface Detection {
  x: number;      // 边界框左上角 x
  y: number;      // 边界框左上角 y
  width: number;  // 边界框宽度
  height: number; // 边界框高度
  confidence: number;  // 置信度 0-1
  classId: number;     // 类别 ID
  className: string;   // 类别名称
}

export interface YoloConfig {
  modelPath: string;
  confidenceThreshold?: number;  // 默认 0.5
  iouThreshold?: number;         // 默认 0.45
  inputSize?: number;            // 默认 640
  personOnly?: boolean;          // 默认 true，只检测人
}

export class YoloDetector {
  private session: ort.InferenceSession | null = null;
  private config: Required<YoloConfig>;
  
  constructor(config: YoloConfig);
  
  // 加载模型
  async load(): Promise<void>;
  
  // 检测
  async detect(
    input: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement
  ): Promise<Detection[]>;
  
  // 释放资源
  dispose(): void;
  
  // 私有方法
  private preprocess(input: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement): Float32Array;
  private postprocess(output: ort.Tensor, originalWidth: number, originalHeight: number): Detection[];
  private nms(detections: Detection[]): Detection[];
}
```

### Integration with home.vue

```typescript
// 新增类型
type DetectorType = "movenet" | "blazeface" | "coco" | "yolov8" | "yolo11";

// 新增状态
let yoloDetector: YoloDetector | null = null;
let yoloDetections: Detection[] = [];

// 模型选择器新增选项
// <option value="yolov8">YOLOv8n (人体检测)</option>
// <option value="yolo11">YOLO11n (人体检测)</option>
```

## Data Models

### Detection Result

```typescript
interface Detection {
  x: number;           // 边界框 x 坐标 (相对于原始图像)
  y: number;           // 边界框 y 坐标
  width: number;       // 边界框宽度
  height: number;      // 边界框高度
  confidence: number;  // 置信度 [0, 1]
  classId: number;     // COCO 类别 ID (0 = person)
  className: string;   // 类别名称
}
```

### YOLO Output Format

YOLOv8/YOLO11 输出格式为 `[1, 84, 8400]`:
- 1: batch size
- 84: 4 (bbox) + 80 (class scores)
- 8400: 检测框数量

需要转置为 `[8400, 84]` 后处理。

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Preprocessing Output Dimensions

*For any* input image of any dimensions (width, height), the preprocessed output SHALL always be a Float32Array of size 1 × 3 × 640 × 640 with all values normalized to [0, 1].

**Validates: Requirements 1.2**

### Property 2: Detection Result Structure Invariant

*For any* detection returned by the detector, it SHALL contain all required fields: x (number), y (number), width (number), height (number), confidence (number in [0,1]), classId (number), and className (string).

**Validates: Requirements 1.4**

### Property 3: Post-processing Filters

*For any* set of raw detections, when personOnly is true and confidence threshold is T:
- All returned detections SHALL have classId === 0
- All returned detections SHALL have confidence >= T
- No two returned detections SHALL have IoU > iouThreshold

**Validates: Requirements 1.3, 1.5, 1.6**

### Property 4: Coordinate Scaling Consistency

*For any* detection with coordinates (x, y, w, h) relative to original video dimensions (vw, vh), when scaled to canvas dimensions (cw, ch), the relative position SHALL be preserved: scaledX/cw === x/vw and scaledY/ch === y/vh.

**Validates: Requirements 4.4**

## Error Handling

### Model Loading Errors

```typescript
async load(): Promise<void> {
  try {
    this.session = await ort.InferenceSession.create(this.config.modelPath, {
      executionProviders: ['webgpu', 'webgl', 'wasm']
    });
  } catch (error) {
    console.error('Failed to load YOLO model:', error);
    throw new Error(`模型加载失败: ${this.config.modelPath}`);
  }
}
```

### Inference Errors

```typescript
async detect(input: HTMLVideoElement): Promise<Detection[]> {
  if (!this.session) {
    console.warn('Model not loaded, returning empty detections');
    return [];
  }
  try {
    // ... inference logic
  } catch (error) {
    console.error('Inference failed:', error);
    return []; // 返回空结果，允许继续下一帧
  }
}
```

### Resource Cleanup

```typescript
dispose(): void {
  if (this.session) {
    this.session.release();
    this.session = null;
  }
}
```

## Testing Strategy

### Unit Tests

- 测试 YoloDetector 构造函数的默认配置
- 测试 preprocess 函数的输出维度
- 测试 NMS 算法的正确性
- 测试 Detection 对象的结构完整性

### Property-Based Tests

使用 fast-check 库进行属性测试：

1. **Preprocessing Property Test**: 生成随机尺寸的图像，验证输出始终为 640×640 且值在 [0,1] 范围内
2. **Detection Structure Property Test**: 生成随机检测结果，验证所有必需字段存在且类型正确
3. **Post-processing Property Test**: 生成随机检测框集合，验证过滤后的结果满足所有约束
4. **Coordinate Scaling Property Test**: 生成随机坐标和尺寸，验证缩放后相对位置不变

### Integration Tests

- 测试模型加载和释放的完整生命周期
- 测试从视频帧到检测结果的端到端流程

