<template>
  <div class="main">
    <div class="video-wrap">
      <video ref="videoEl" autoplay playsinline muted />
      <canvas ref="canvasEl" />
    </div>
    <div class="controls">
      <!-- 视频源选择 -->
      <div class="source-select">
        <label>视频源</label>
        <div class="source-buttons">
          <button 
            :class="{ active: sourceType === 'camera' }" 
            @click="switchSource('camera')"
            :disabled="running"
          >
            📷 摄像头
          </button>
          <button 
            :class="{ active: sourceType === 'file' }" 
            @click="triggerFileInput"
            :disabled="running"
          >
            📁 上传视频
          </button>
        </div>
        <input 
          ref="fileInputEl"
          type="file" 
          accept="video/*" 
          @change="handleFileSelect"
          hidden
        />
        <div v-if="fileName" class="file-name">{{ fileName }}</div>
      </div>

      <!-- 检测模型选择 -->
      <div class="mode">
        <label>检测模型</label>
        <select v-model="detectorType" :disabled="running">
          <option value="movenet">MoveNet (人体姿态，快速)</option>
          <option value="blazeface">BlazeFace (人脸检测，极快)</option>
          <option value="coco">COCO-SSD (通用目标)</option>
          <option value="yolov8">YOLOv8n (人体检测)</option>
          <option value="yolo11">YOLO11n (人体检测)</option>
        </select>
      </div>

      <div class="buttons">
        <button :disabled="running || (sourceType === 'file' && !videoFile)" @click="handleStart">
          {{ loading ? '加载中...' : '开始' }}
        </button>
        <button :disabled="!running" @click="handleStop">停止</button>
      </div>
    </div>
    <section class="analysis">
      <h2>智能分析</h2>
      <div id="analysisText">{{ analysisText }}</div>
    </section>
  </div>
</template>

<script setup lang="ts">
import * as blazeface from "@tensorflow-models/blazeface";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import * as poseDetection from "@tensorflow-models/pose-detection";
import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgpu";
import { onBeforeUnmount, onMounted, ref } from "vue";
import { Detection, YoloDetector } from "./yolo";

type SourceType = "camera" | "file";
type DetectorType = "movenet" | "blazeface" | "coco" | "yolov8" | "yolo11";

const videoEl = ref<HTMLVideoElement | null>(null);
const canvasEl = ref<HTMLCanvasElement | null>(null);
const fileInputEl = ref<HTMLInputElement | null>(null);
const analysisText = ref("");
const running = ref(false);
const loading = ref(false);
const detectorType = ref<DetectorType>("movenet");
const sourceType = ref<SourceType>("camera");
const videoFile = ref<File | null>(null);
const fileName = ref("");

let stream: MediaStream | null = null;
let cocoModel: cocoSsd.ObjectDetection | null = null;
let poseDetector: poseDetection.PoseDetector | null = null;
let faceModel: blazeface.BlazeFaceModel | null = null;
let yoloDetector: YoloDetector | null = null;
let rafId: number | null = null;
let lastInfer = 0;
const inferInterval = 50; // MoveNet 很快，可以更频繁
let videoUrl: string | null = null;

// 检测结果
let poses: poseDetection.Pose[] = [];
let faces: blazeface.NormalizedFace[] = [];
let cocoDetections: cocoSsd.DetectedObject[] = [];
let yoloDetections: Detection[] = [];

// 骨骼连接定义
const SKELETON_CONNECTIONS: [string, string][] = [
  ['nose', 'left_eye'], ['nose', 'right_eye'],
  ['left_eye', 'left_ear'], ['right_eye', 'right_ear'],
  ['left_shoulder', 'right_shoulder'],
  ['left_shoulder', 'left_elbow'], ['right_shoulder', 'right_elbow'],
  ['left_elbow', 'left_wrist'], ['right_elbow', 'right_wrist'],
  ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
  ['left_hip', 'right_hip'],
  ['left_hip', 'left_knee'], ['right_hip', 'right_knee'],
  ['left_knee', 'left_ankle'], ['right_knee', 'right_ankle']
];

function fitCanvas() {
  const video = videoEl.value;
  const canvas = canvasEl.value;
  if (!video || !canvas) return;
  const rect = video.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;
}

async function setupBackend() {
  try {
    await tf.setBackend("webgpu");
    await tf.ready();
    console.log("Using WebGPU backend");
  } catch {
    await tf.setBackend("webgl");
    await tf.ready();
    console.log("Using WebGL backend");
  }
}

async function loadModels() {
  loading.value = true;
  try {
    if (detectorType.value === "movenet") {
      if (!poseDetector) {
        // MoveNet MultiPose Lightning - 支持多人检测，速度快
        poseDetector = await poseDetection.createDetector(
          poseDetection.SupportedModels.MoveNet,
          {
            modelType: "MultiPose.Lightning",
            enableSmoothing: true,
            minPoseScore: 0.25, // 降低阈值检测更多人
            multiPoseMaxDimension: 512
          }
        );
      }
    } else if (detectorType.value === "blazeface") {
      if (!faceModel) {
        // BlazeFace - 极快的人脸检测
        faceModel = await blazeface.load({ maxFaces: 100 });
      }
    } else if (detectorType.value === "yolov8") {
      // YOLOv8n - 复用已加载的模型
      if (!yoloDetector || yoloDetector.getConfig().modelPath !== "/yolov8n.onnx") {
        if (yoloDetector) {
          yoloDetector.dispose();
        }
        yoloDetector = new YoloDetector({
          modelPath: "/yolov8n.onnx",
          confidenceThreshold: 0.5,
          iouThreshold: 0.45,
          personOnly: true
        });
        await yoloDetector.load();
      }
    } else if (detectorType.value === "yolo11") {
      // YOLO11n - 复用已加载的模型
      if (!yoloDetector || yoloDetector.getConfig().modelPath !== "/yolo11n.onnx") {
        if (yoloDetector) {
          yoloDetector.dispose();
        }
        yoloDetector = new YoloDetector({
          modelPath: "http://localhost:5173/yolo11n.onnx",
          confidenceThreshold: 0.5,
          iouThreshold: 0.45,
          personOnly: true
        });
        await yoloDetector.load();
      }
    } else {
      if (!cocoModel) {
        cocoModel = await cocoSsd.load({ base: "mobilenet_v2" });
      }
    }
  } finally {
    loading.value = false;
  }
}

async function startCamera() {
  const video = videoEl.value;
  if (!video) return;
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 1280, height: 720, facingMode: "user" },
    audio: false
  });
  video.srcObject = stream;
  await video.play();
  fitCanvas();
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  const video = videoEl.value;
  if (video) {
    video.srcObject = null;
  }
}

function stopVideoFile() {
  const video = videoEl.value;
  if (video) {
    video.pause();
    video.src = "";
  }
  if (videoUrl) {
    URL.revokeObjectURL(videoUrl);
    videoUrl = null;
  }
}

function switchSource(type: SourceType) {
  if (running.value) return;
  sourceType.value = type;
  if (type === "camera") {
    videoFile.value = null;
    fileName.value = "";
  }
}

function triggerFileInput() {
  if (running.value) return;
  fileInputEl.value?.click();
}

function handleFileSelect(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (file) {
    videoFile.value = file;
    fileName.value = file.name;
    sourceType.value = "file";
  }
  input.value = "";
}

async function startVideoFile() {
  const video = videoEl.value;
  if (!video || !videoFile.value) return;
  
  stopCamera();
  
  videoUrl = URL.createObjectURL(videoFile.value);
  video.src = videoUrl;
  video.loop = true;
  
  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () => reject(new Error("视频加载失败"));
  });
  
  await video.play();
  fitCanvas();
}

function drawPoses() {
  const video = videoEl.value;
  const canvas = canvasEl.value;
  if (!video || !canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const scaleX = canvas.width / video.videoWidth;
  const scaleY = canvas.height / video.videoHeight;
  const dpr = window.devicePixelRatio || 1;

  const colors = [
    '#FF6B6B', '#4ECDC4', '#FFE66D', '#95E1D3', '#DDA0DD',
    '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B500'
  ];

  poses.forEach((pose, poseIndex) => {
    const color = colors[poseIndex % colors.length];
    const keypoints = pose.keypoints;
    const keypointMap: Record<string, poseDetection.Keypoint> = {};
    
    keypoints.forEach(kp => {
      if (kp.name) keypointMap[kp.name] = kp;
    });

    // 绘制骨骼连接
    ctx.strokeStyle = color;
    ctx.lineWidth = 3 * dpr;
    ctx.lineCap = 'round';
    
    SKELETON_CONNECTIONS.forEach(([start, end]) => {
      const startKp = keypointMap[start];
      const endKp = keypointMap[end];
      if (startKp && endKp && (startKp.score || 0) > 0.3 && (endKp.score || 0) > 0.3) {
        ctx.beginPath();
        ctx.moveTo(startKp.x * scaleX, startKp.y * scaleY);
        ctx.lineTo(endKp.x * scaleX, endKp.y * scaleY);
        ctx.stroke();
      }
    });

    // 绘制关键点
    keypoints.forEach(kp => {
      if ((kp.score || 0) > 0.3) {
        ctx.beginPath();
        ctx.arc(kp.x * scaleX, kp.y * scaleY, 5 * dpr, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2 * dpr;
        ctx.stroke();
      }
    });

    // 绘制人物边界框和编号
    if (pose.box) {
      const { xMin, yMin, width, height } = pose.box;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * dpr;
      ctx.strokeRect(xMin * scaleX, yMin * scaleY, width * scaleX, height * scaleY);
      
      // 标签
      const label = `人物 ${poseIndex + 1} (${Math.round((pose.score || 0) * 100)}%)`;
      ctx.font = `bold ${14 * dpr}px ui-sans-serif,system-ui`;
      const tw = ctx.measureText(label).width + 12;
      const th = 22 * dpr;
      ctx.fillStyle = color;
      ctx.fillRect(xMin * scaleX, yMin * scaleY - th, tw, th);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, xMin * scaleX + 6, yMin * scaleY - 6 * dpr);
    }
  });
}

function drawCocoDetections() {
  const video = videoEl.value;
  const canvas = canvasEl.value;
  if (!video || !canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const scaleX = canvas.width / video.videoWidth;
  const scaleY = canvas.height / video.videoHeight;
  const dpr = window.devicePixelRatio || 1;
  
  for (const d of cocoDetections) {
    const [bx, by, bw, bh] = d.bbox;
    const x = bx * scaleX;
    const y = by * scaleY;
    const w = bw * scaleX;
    const h = bh * scaleY;
    
    const color = d.class === 'person' ? '#FF6B6B' : 'rgba(34,197,94,0.9)';
    ctx.strokeStyle = color;
    ctx.lineWidth = 2 * dpr;
    ctx.strokeRect(x, y, w, h);
    
    const label = `${d.class} ${Math.round(d.score * 100)}%`;
    ctx.font = `bold ${12 * dpr}px ui-sans-serif,system-ui`;
    const tw = ctx.measureText(label).width + 8;
    const th = 18 * dpr;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - th, tw, th);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 4, y - 6 * dpr);
  }
}

function drawYoloDetections() {
  const video = videoEl.value;
  const canvas = canvasEl.value;
  if (!video || !canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const scaleX = canvas.width / video.videoWidth;
  const scaleY = canvas.height / video.videoHeight;
  const dpr = window.devicePixelRatio || 1;

  // 不同人物使用不同颜色
  const colors = [
    '#FF6B6B', '#4ECDC4', '#FFE66D', '#95E1D3', '#DDA0DD',
    '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B500'
  ];

  yoloDetections.forEach((detection, index) => {
    const color = colors[index % colors.length];
    
    // 缩放坐标到 canvas 尺寸
    const x = detection.x * scaleX;
    const y = detection.y * scaleY;
    const w = detection.width * scaleX;
    const h = detection.height * scaleY;
    
    // 绘制边界框
    ctx.strokeStyle = color;
    ctx.lineWidth = 3 * dpr;
    ctx.strokeRect(x, y, w, h);
    
    // 绘制标签
    const label = `人物 ${index + 1} (${Math.round(detection.confidence * 100)}%)`;
    ctx.font = `bold ${14 * dpr}px ui-sans-serif,system-ui`;
    const tw = ctx.measureText(label).width + 12;
    const th = 22 * dpr;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - th, tw, th);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 6, y - 6 * dpr);
  });
}

function drawFaces() {
  const video = videoEl.value;
  const canvas = canvasEl.value;
  if (!video || !canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const scaleX = canvas.width / video.videoWidth;
  const scaleY = canvas.height / video.videoHeight;
  const dpr = window.devicePixelRatio || 1;

  const colors = [
    '#FF6B6B', '#4ECDC4', '#FFE66D', '#95E1D3', '#DDA0DD',
    '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B500'
  ];

  faces.forEach((face, index) => {
    const color = colors[index % colors.length];
    
    // 获取边界框坐标
    const topLeft = Array.isArray(face.topLeft) ? face.topLeft : Array.from(face.topLeft);
    const bottomRight = Array.isArray(face.bottomRight) ? face.bottomRight : Array.from(face.bottomRight);
    const probability = typeof face.probability === 'number' ? face.probability : face.probability[0];
    
    const x = topLeft[0] * scaleX;
    const y = topLeft[1] * scaleY;
    const w = (bottomRight[0] - topLeft[0]) * scaleX;
    const h = (bottomRight[1] - topLeft[1]) * scaleY;
    
    // 绘制边界框
    ctx.strokeStyle = color;
    ctx.lineWidth = 3 * dpr;
    ctx.strokeRect(x, y, w, h);
    
    // 绘制面部关键点（眼睛、鼻子、嘴巴、耳朵）
    if (face.landmarks) {
      face.landmarks.forEach((landmark, i) => {
        const lm = Array.isArray(landmark) ? landmark : Array.from(landmark);
        const lx = lm[0] * scaleX;
        const ly = lm[1] * scaleY;
        
        // 不同关键点用不同大小
        const radius = i < 2 ? 4 * dpr : 3 * dpr; // 眼睛大一点
        
        ctx.beginPath();
        ctx.arc(lx, ly, radius, 0, 2 * Math.PI);
        ctx.fillStyle = i < 2 ? '#00ff00' : (i === 2 ? '#ffff00' : '#ff00ff');
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1 * dpr;
        ctx.stroke();
      });
    }
    
    // 标签
    const label = `人脸 ${index + 1} (${Math.round(probability * 100)}%)`;
    ctx.font = `bold ${14 * dpr}px ui-sans-serif,system-ui`;
    const tw = ctx.measureText(label).width + 12;
    const th = 22 * dpr;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - th, tw, th);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 6, y - 6 * dpr);
  });
}

function summarize() {
  if (detectorType.value === "movenet") {
    const personCount = poses.length;
    const avgScore = poses.length > 0 
      ? Math.round(poses.reduce((sum, p) => sum + (p.score || 0), 0) / poses.length * 100)
      : 0;
    
    analysisText.value = [
      `检测到 ${personCount} 个人`,
      `平均置信度: ${avgScore}%`,
      `模型: MoveNet MultiPose Lightning`
    ].join('\n');
  } else if (detectorType.value === "blazeface") {
    const faceCount = faces.length;
    const avgScore = faces.length > 0 
      ? Math.round(faces.reduce((sum, f) => {
          const prob = typeof f.probability === 'number' ? f.probability : f.probability[0];
          return sum + prob;
        }, 0) / faces.length * 100)
      : 0;
    
    analysisText.value = [
      `检测到 ${faceCount} 张人脸`,
      `平均置信度: ${avgScore}%`,
      `模型: BlazeFace (极速)`
    ].join('\n');
  } else if (detectorType.value === "yolov8") {
    const personCount = yoloDetections.length;
    const avgScore = yoloDetections.length > 0 
      ? Math.round(yoloDetections.reduce((sum, d) => sum + d.confidence, 0) / yoloDetections.length * 100)
      : 0;
    
    analysisText.value = [
      `检测到 ${personCount} 个人`,
      `平均置信度: ${avgScore}%`,
      `模型: YOLOv8n (人体检测)`
    ].join('\n');
  } else if (detectorType.value === "yolo11") {
    const personCount = yoloDetections.length;
    const avgScore = yoloDetections.length > 0 
      ? Math.round(yoloDetections.reduce((sum, d) => sum + d.confidence, 0) / yoloDetections.length * 100)
      : 0;
    
    analysisText.value = [
      `检测到 ${personCount} 个人`,
      `平均置信度: ${avgScore}%`,
      `模型: YOLO11n (人体检测)`
    ].join('\n');
  } else {
    const all = cocoDetections.map((d) => d.class.toLowerCase());
    const counts: Record<string, number> = {};
    for (const c of all) {
      counts[c] = (counts[c] || 0) + 1;
    }
    const total = all.length;
    const personCount = counts['person'] || 0;
    const top = Object.keys(counts)
      .sort((a, b) => counts[b] - counts[a])
      .slice(0, 5)
      .map((k) => `${k}:${counts[k]}`)
      .join('，');
    
    analysisText.value = [
      `总计 ${total} 个目标`,
      `人数: ${personCount}`,
      `分布: ${top || '无'}`
    ].join('\n');
  }
}

async function stepInference(ts: number) {
  if (!running.value) return;
  const video = videoEl.value;
  if (!video || video.readyState < 2) {
    rafId = requestAnimationFrame(stepInference);
    return;
  }
  
  if (ts - lastInfer > inferInterval) {
    lastInfer = ts;
    
    if (detectorType.value === "movenet" && poseDetector) {
      poses = await poseDetector.estimatePoses(video, {
        maxPoses: 20, // 最多检测20人
        flipHorizontal: false
      });
      drawPoses();
    } else if (detectorType.value === "blazeface" && faceModel) {
      faces = await faceModel.estimateFaces(video, false, false, true);
      drawFaces();
    } else if ((detectorType.value === "yolov8" || detectorType.value === "yolo11") && yoloDetector) {
      yoloDetections = await yoloDetector.detect(video);
      drawYoloDetections();
    } else if (cocoModel) {
      cocoDetections = await cocoModel.detect(video, 100, 0.3);
      drawCocoDetections();
    }
    
    summarize();
  } else {
    // 不推理时也要绘制
    if (detectorType.value === "movenet") {
      drawPoses();
    } else if (detectorType.value === "blazeface") {
      drawFaces();
    } else if (detectorType.value === "yolov8" || detectorType.value === "yolo11") {
      drawYoloDetections();
    } else {
      drawCocoDetections();
    }
  }
  
  rafId = requestAnimationFrame(stepInference);
}

async function start() {
  if (running.value) return;
  
  await setupBackend();
  await loadModels();
  
  if (sourceType.value === "camera") {
    await startCamera();
  } else {
    await startVideoFile();
  }
  
  running.value = true;
  lastInfer = 0;
  rafId = requestAnimationFrame(stepInference);
}

function stop() {
  if (!running.value) return;
  running.value = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  poses = [];
  faces = [];
  cocoDetections = [];
  yoloDetections = [];
  
  const canvas = canvasEl.value;
  if (canvas) {
    const ctx = canvas.getContext("2d");
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
  }
  
  if (sourceType.value === "camera") {
    stopCamera();
  } else {
    stopVideoFile();
  }
}

function handleStart() {
  start();
}

function handleStop() {
  stop();
}

function handleResize() {
  fitCanvas();
}

onMounted(() => {
  window.addEventListener("resize", handleResize);
  fitCanvas();
});

onBeforeUnmount(() => {
  window.removeEventListener("resize", handleResize);
  stop();
  if (poseDetector) {
    poseDetector.dispose();
  }
  if (yoloDetector) {
    yoloDetector.dispose();
  }
  if (videoUrl) {
    URL.revokeObjectURL(videoUrl);
  }
});
</script>

<style scoped>
.source-select {
  margin: 12px 0;
}

.source-select label,
.mode label {
  display: block;
  margin-bottom: 8px;
  font-size: 14px;
  color: rgba(255, 255, 255, 0.7);
}

.source-buttons {
  display: flex;
  gap: 8px;
}

.source-buttons button {
  flex: 1;
  padding: 8px 12px;
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.05);
  color: rgba(255, 255, 255, 0.8);
  cursor: pointer;
  transition: all 0.2s;
  font-size: 13px;
}

.source-buttons button:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.1);
  border-color: rgba(255, 255, 255, 0.3);
}

.source-buttons button.active {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-color: transparent;
  color: #fff;
}

.source-buttons button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.file-name {
  margin-top: 8px;
  padding: 6px 10px;
  background: rgba(102, 126, 234, 0.2);
  border-radius: 6px;
  font-size: 12px;
  color: #667eea;
  word-break: break-all;
}

.mode {
  margin: 12px 0;
}

.mode select {
  width: 100%;
  padding: 8px 12px;
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.05);
  color: rgba(255, 255, 255, 0.9);
  font-size: 13px;
  cursor: pointer;
}

.mode select:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.buttons button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
</style>
