import * as ort from 'onnxruntime-web';

/**
 * Detection result interface
 */
export interface Detection {
  x: number;           // 边界框左上角 x
  y: number;           // 边界框左上角 y
  width: number;       // 边界框宽度
  height: number;      // 边界框高度
  confidence: number;  // 置信度 0-1
  classId: number;     // 类别 ID
  className: string;   // 类别名称
}

/**
 * YOLO detector configuration
 */
export interface YoloConfig {
  modelPath: string;
  confidenceThreshold?: number;  // 默认 0.5
  iouThreshold?: number;         // 默认 0.45
  inputSize?: number;            // 默认 640
  personOnly?: boolean;          // 默认 true，只检测人
}

// COCO class names (80 classes)
const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
  'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
  'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
  'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
  'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
  'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
  'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
  'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
];

/**
 * YOLO detector using ONNX Runtime Web
 */
export class YoloDetector {
  private session: ort.InferenceSession | null = null;
  private config: Required<YoloConfig>;

  constructor(config: YoloConfig) {
    this.config = {
      modelPath: config.modelPath,
      confidenceThreshold: config.confidenceThreshold ?? 0.5,
      iouThreshold: config.iouThreshold ?? 0.45,
      inputSize: config.inputSize ?? 640,
      personOnly: config.personOnly ?? true
    };
  }

  /**
   * Load the ONNX model
   */
  async load (): Promise<void> {
    try {
      this.session = await ort.InferenceSession.create(this.config.modelPath, {
        executionProviders: ['webgpu', 'webgl', 'wasm']
      });
      console.log('YOLO model loaded successfully:', this.config.modelPath);
    } catch (error) {
      console.error('Failed to load YOLO model:', error);
      throw new Error(`模型加载失败: ${this.config.modelPath}`);
    }
  }

  /**
   * Dispose of the ONNX session to free memory
   */
  dispose (): void {
    if (this.session) {
      this.session.release();
      this.session = null;
      console.log('YOLO model disposed');
    }
  }

  /**
   * Preprocess input to 640x640 normalized NCHW format
   */
  private preprocess (input: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement): {
    data: Float32Array;
    originalWidth: number;
    originalHeight: number;
  } {
    const inputSize = this.config.inputSize;

    // Get original dimensions
    let originalWidth: number;
    let originalHeight: number;

    if (input instanceof HTMLVideoElement) {
      originalWidth = input.videoWidth;
      originalHeight = input.videoHeight;
    } else if (input instanceof HTMLImageElement) {
      originalWidth = input.naturalWidth;
      originalHeight = input.naturalHeight;
    } else {
      originalWidth = input.width;
      originalHeight = input.height;
    }

    // Create canvas for resizing
    const canvas = document.createElement('canvas');
    canvas.width = inputSize;
    canvas.height = inputSize;
    const ctx = canvas.getContext('2d')!;

    // Draw input scaled to inputSize x inputSize
    ctx.drawImage(input, 0, 0, inputSize, inputSize);

    // Get image data
    const imageData = ctx.getImageData(0, 0, inputSize, inputSize);
    const pixels = imageData.data;

    // Convert to NCHW format with normalization to [0, 1]
    const data = new Float32Array(1 * 3 * inputSize * inputSize);
    const channelSize = inputSize * inputSize;

    for (let i = 0; i < channelSize; i++) {
      const pixelIndex = i * 4;
      // Normalize to [0, 1] and arrange in NCHW format
      data[i] = pixels[pixelIndex] / 255.0;                    // R channel
      data[channelSize + i] = pixels[pixelIndex + 1] / 255.0;  // G channel
      data[2 * channelSize + i] = pixels[pixelIndex + 2] / 255.0; // B channel
    }

    return { data, originalWidth, originalHeight };
  }

  /**
   * Calculate IoU (Intersection over Union) between two boxes
   */
  private calculateIoU (box1: Detection, box2: Detection): number {
    const x1 = Math.max(box1.x, box2.x);
    const y1 = Math.max(box1.y, box2.y);
    const x2 = Math.min(box1.x + box1.width, box2.x + box2.width);
    const y2 = Math.min(box1.y + box1.height, box2.y + box2.height);

    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const area1 = box1.width * box1.height;
    const area2 = box2.width * box2.height;
    const union = area1 + area2 - intersection;

    return union > 0 ? intersection / union : 0;
  }

  /**
   * Non-Maximum Suppression to filter overlapping detections
   */
  private nms (detections: Detection[]): Detection[] {
    if (detections.length === 0) return [];

    // Sort by confidence (descending)
    const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
    const result: Detection[] = [];

    while (sorted.length > 0) {
      const best = sorted.shift()!;
      result.push(best);

      // Remove boxes with high IoU overlap
      for (let i = sorted.length - 1; i >= 0; i--) {
        if (this.calculateIoU(best, sorted[i]) > this.config.iouThreshold) {
          sorted.splice(i, 1);
        }
      }
    }

    return result;
  }

  /**
   * Post-process YOLO output to extract detections
   * YOLOv8/YOLO11 output format: [1, 84, 8400]
   * - 84 = 4 (bbox: cx, cy, w, h) + 80 (class scores)
   * - 8400 = number of detection boxes
   */
  private postprocess (
    output: ort.Tensor,
    originalWidth: number,
    originalHeight: number
  ): Detection[] {
    const data = output.data as Float32Array;
    const [, , numBoxes] = output.dims;
    const inputSize = this.config.inputSize;

    const detections: Detection[] = [];

    // Process each detection box
    for (let i = 0; i < numBoxes; i++) {
      // Extract bbox (cx, cy, w, h) - first 4 values for each box
      const cx = data[0 * numBoxes + i];
      const cy = data[1 * numBoxes + i];
      const w = data[2 * numBoxes + i];
      const h = data[3 * numBoxes + i];

      // Find best class score (classes start at index 4)
      let maxScore = 0;
      let maxClassId = 0;
      for (let c = 0; c < 80; c++) {
        const score = data[(4 + c) * numBoxes + i];
        if (score > maxScore) {
          maxScore = score;
          maxClassId = c;
        }
      }

      // Filter by confidence threshold
      if (maxScore < this.config.confidenceThreshold) continue;

      // Filter by person class if personOnly is enabled
      if (this.config.personOnly && maxClassId !== 0) continue;

      // Convert from center format to corner format and scale to original dimensions
      const scaleX = originalWidth / inputSize;
      const scaleY = originalHeight / inputSize;

      const x = (cx - w / 2) * scaleX;
      const y = (cy - h / 2) * scaleY;
      const width = w * scaleX;
      const height = h * scaleY;

      detections.push({
        x: Math.max(0, x),
        y: Math.max(0, y),
        width: Math.min(width, originalWidth - x),
        height: Math.min(height, originalHeight - y),
        confidence: maxScore,
        classId: maxClassId,
        className: COCO_CLASSES[maxClassId] || 'unknown'
      });
    }

    // Apply NMS
    return this.nms(detections);
  }

  /**
   * Run detection on input
   */
  async detect (
    input: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement
  ): Promise<Detection[]> {
    if (!this.session) {
      console.warn('Model not loaded, returning empty detections');
      return [];
    }

    try {
      // Preprocess input
      const { data, originalWidth, originalHeight } = this.preprocess(input);

      // Create input tensor
      const inputTensor = new ort.Tensor('float32', data, [1, 3, this.config.inputSize, this.config.inputSize]);

      // Run inference
      const feeds: Record<string, ort.Tensor> = {};
      const inputName = this.session.inputNames[0];
      feeds[inputName] = inputTensor;

      const results = await this.session.run(feeds);

      // Get output tensor
      const outputName = this.session.outputNames[0];
      const output = results[outputName];

      // Post-process results
      const detections = this.postprocess(output, originalWidth, originalHeight);

      return detections;
    } catch (error) {
      console.error('Inference failed:', error);
      return []; // Return empty results, allow next frame to continue
    }
  }

  /**
   * Check if model is loaded
   */
  isLoaded (): boolean {
    return this.session !== null;
  }

  /**
   * Get current configuration
   */
  getConfig (): Required<YoloConfig> {
    return { ...this.config };
  }
}
