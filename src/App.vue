<script setup lang="ts">
import { ref, onMounted, onUnmounted, computed } from 'vue'
import * as tf from '@tensorflow/tfjs'
import '@tensorflow/tfjs-backend-webgpu'
import * as cocoSsd from '@tensorflow-models/coco-ssd'

interface Detection {
  bbox: [number, number, number, number]
  class: string
  score: number
}

interface DetectionHistory {
  id: number
  class: string
  score: number
  time: string
}

const videoRef = ref<HTMLVideoElement | null>(null)
const canvasRef = ref<HTMLCanvasElement | null>(null)
const fileInputRef = ref<HTMLInputElement | null>(null)

const model = ref<cocoSsd.ObjectDetection | null>(null)
const isModelLoading = ref(true)
const loadingProgress = ref(0)
const loadingStatus = ref('初始化中...')
const isDetecting = ref(false)
const isCameraMode = ref(true)
const detections = ref<Detection[]>([])
const detectionHistory = ref<DetectionHistory[]>([])
const fps = ref(0)
const errorMessage = ref('')
const currentBackend = ref('')

let animationId: number | null = null
let lastTime = performance.now()
let frameCount = 0
let historyId = 0

const classColors: Record<string, string> = {
  person: '#FF6B6B',
  car: '#4ECDC4',
  dog: '#FFE66D',
  cat: '#95E1D3',
  bird: '#DDA0DD',
  bicycle: '#98D8C8',
  motorcycle: '#F7DC6F',
  bus: '#BB8FCE',
  truck: '#85C1E9',
  default: '#667eea'
}

const getColor = (className: string): string => {
  return classColors[className] || classColors.default
}

const uniqueDetections = computed(() => {
  const seen = new Set<string>()
  return detections.value.filter(d => {
    if (seen.has(d.class)) return false
    seen.add(d.class)
    return true
  })
})

const initBackend = async () => {
  // 尝试使用 WebGPU，如果不支持则回退到 WebGL
  loadingStatus.value = '检测 WebGPU 支持...'
  loadingProgress.value = 10
  
  try {
    // 检查浏览器是否支持 WebGPU
    if ('gpu' in navigator) {
      loadingStatus.value = '初始化 WebGPU...'
      await tf.setBackend('webgpu')
      await tf.ready()
      currentBackend.value = 'WebGPU'
      console.log('Using WebGPU backend')
    } else {
      throw new Error('WebGPU not supported')
    }
  } catch (e) {
    console.log('WebGPU not available, falling back to WebGL')
    loadingStatus.value = '回退到 WebGL...'
    await tf.setBackend('webgl')
    await tf.ready()
    currentBackend.value = 'WebGL'
  }
  
  loadingProgress.value = 30
}

onMounted(async () => {
  try {
    await initBackend()
    
    loadingStatus.value = '加载 AI 模型...'
    loadingProgress.value = 50
    
    model.value = await cocoSsd.load({ base: 'lite_mobilenet_v2' })
    loadingProgress.value = 100
    loadingStatus.value = '完成!'
    isModelLoading.value = false
    
    await startCamera()
  } catch (error) {
    errorMessage.value = '模型加载失败，请刷新页面重试'
    console.error('Model loading error:', error)
  }
})

onUnmounted(() => {
  stopDetection()
  stopCamera()
})

const startCamera = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: 640, height: 480 }
    })
    if (videoRef.value) {
      videoRef.value.srcObject = stream
      await videoRef.value.play()
      startDetection()
    }
  } catch (error) {
    errorMessage.value = '无法访问摄像头，请检查权限设置'
    console.error('Camera error:', error)
  }
}

const stopCamera = () => {
  if (videoRef.value?.srcObject) {
    const tracks = (videoRef.value.srcObject as MediaStream).getTracks()
    tracks.forEach(track => track.stop())
    videoRef.value.srcObject = null
  }
}

const handleFileUpload = (event: Event) => {
  const file = (event.target as HTMLInputElement).files?.[0]
  if (!file) return
  
  stopDetection()
  stopCamera()
  isCameraMode.value = false
  
  const url = URL.createObjectURL(file)
  if (videoRef.value) {
    videoRef.value.src = url
    videoRef.value.play()
    startDetection()
  }
}

const switchToCamera = async () => {
  stopDetection()
  if (videoRef.value) {
    videoRef.value.src = ''
  }
  isCameraMode.value = true
  await startCamera()
}

const startDetection = () => {
  if (isDetecting.value) return
  isDetecting.value = true
  detectFrame()
}

const stopDetection = () => {
  isDetecting.value = false
  if (animationId) {
    cancelAnimationFrame(animationId)
    animationId = null
  }
}

const detectFrame = async () => {
  if (!isDetecting.value || !model.value || !videoRef.value || !canvasRef.value) return
  
  const video = videoRef.value
  const canvas = canvasRef.value
  const ctx = canvas.getContext('2d')
  
  if (!ctx || video.readyState !== 4) {
    animationId = requestAnimationFrame(detectFrame)
    return
  }
  
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  
  ctx.drawImage(video, 0, 0)
  
  try {
    const predictions = await model.value.detect(video, 20, 0.5)
    detections.value = predictions
    
    // Draw detections
    predictions.forEach(prediction => {
      const [x, y, width, height] = prediction.bbox
      const color = getColor(prediction.class)
      
      // Draw box
      ctx.strokeStyle = color
      ctx.lineWidth = 3
      ctx.strokeRect(x, y, width, height)
      
      // Draw label background
      const label = `${prediction.class} ${Math.round(prediction.score * 100)}%`
      ctx.font = 'bold 14px Inter'
      const textWidth = ctx.measureText(label).width
      
      ctx.fillStyle = color
      ctx.fillRect(x, y - 24, textWidth + 12, 24)
      
      // Draw label text
      ctx.fillStyle = '#fff'
      ctx.fillText(label, x + 6, y - 7)
      
      // Add to history
      if (prediction.score > 0.7) {
        addToHistory(prediction)
      }
    })
    
    // Calculate FPS
    frameCount++
    const now = performance.now()
    if (now - lastTime >= 1000) {
      fps.value = frameCount
      frameCount = 0
      lastTime = now
    }
  } catch (error) {
    console.error('Detection error:', error)
  }
  
  animationId = requestAnimationFrame(detectFrame)
}

const addToHistory = (detection: Detection) => {
  const exists = detectionHistory.value.find(
    h => h.class === detection.class && Date.now() - new Date(h.time).getTime() < 2000
  )
  if (exists) return
  
  detectionHistory.value.unshift({
    id: historyId++,
    class: detection.class,
    score: detection.score,
    time: new Date().toLocaleTimeString()
  })
  
  if (detectionHistory.value.length > 20) {
    detectionHistory.value.pop()
  }
}

const clearHistory = () => {
  detectionHistory.value = []
}

const triggerFileInput = () => {
  fileInputRef.value?.click()
}
</script>

<template>
  <div class="app-container">
    <!-- Header -->
    <header class="header">
      <div class="logo">
        <div class="logo-icon">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
            <circle cx="12" cy="13" r="4"/>
          </svg>
        </div>
        <h1>AI 视频识别</h1>
      </div>
      <div class="status-bar">
        <div class="status-item backend" :class="{ webgpu: currentBackend === 'WebGPU' }">
          <span class="backend-icon">⚡</span>
          <span>{{ currentBackend || '...' }}</span>
        </div>
        <div class="status-item" :class="{ active: !isModelLoading }">
          <span class="status-dot"></span>
          <span>{{ isModelLoading ? '模型加载中...' : '模型就绪' }}</span>
        </div>
        <div class="status-item fps">
          <span>{{ fps }} FPS</span>
        </div>
      </div>
    </header>

    <!-- Loading Overlay -->
    <div v-if="isModelLoading" class="loading-overlay">
      <div class="loading-content">
        <div class="loading-spinner"></div>
        <h2>正在加载 AI 模型</h2>
        <p class="loading-status">{{ loadingStatus }}</p>
        <div class="progress-bar">
          <div class="progress-fill" :style="{ width: loadingProgress + '%' }"></div>
        </div>
        <p class="loading-hint">首次加载可能需要几秒钟...</p>
      </div>
    </div>

    <!-- Error Message -->
    <div v-if="errorMessage" class="error-banner">
      <span>⚠️ {{ errorMessage }}</span>
      <button @click="errorMessage = ''">×</button>
    </div>

    <!-- Main Content -->
    <main class="main-content">
      <!-- Video Section -->
      <div class="video-section">
        <div class="video-container">
          <video ref="videoRef" playsinline muted></video>
          <canvas ref="canvasRef"></canvas>
          
          <!-- Controls Overlay -->
          <div class="video-controls">
            <button 
              class="control-btn" 
              :class="{ active: isCameraMode }"
              @click="switchToCamera"
              :disabled="isModelLoading"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                <circle cx="12" cy="13" r="4"/>
              </svg>
              摄像头
            </button>
            <button 
              class="control-btn"
              :class="{ active: !isCameraMode }"
              @click="triggerFileInput"
              :disabled="isModelLoading"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polygon points="23 7 16 12 23 17 23 7"/>
                <rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
              </svg>
              上传视频
            </button>
            <input 
              ref="fileInputRef"
              type="file" 
              accept="video/*" 
              @change="handleFileUpload"
              hidden
            />
          </div>
        </div>

        <!-- Detection Stats -->
        <div class="detection-stats">
          <div class="stat-card">
            <div class="stat-value">{{ detections.length }}</div>
            <div class="stat-label">检测到的物体</div>
          </div>
          <div class="stat-card">
            <div class="stat-value">{{ uniqueDetections.length }}</div>
            <div class="stat-label">物体类别</div>
          </div>
        </div>
      </div>

      <!-- Sidebar -->
      <aside class="sidebar">
        <!-- Current Detections -->
        <div class="panel">
          <h3 class="panel-title">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M12 16v-4M12 8h.01"/>
            </svg>
            实时检测
          </h3>
          <div class="detection-list">
            <div 
              v-for="detection in uniqueDetections" 
              :key="detection.class"
              class="detection-item"
            >
              <div 
                class="detection-color" 
                :style="{ backgroundColor: getColor(detection.class) }"
              ></div>
              <span class="detection-name">{{ detection.class }}</span>
              <span class="detection-score">
                {{ Math.round(detection.score * 100) }}%
              </span>
            </div>
            <div v-if="uniqueDetections.length === 0" class="empty-state">
              暂无检测结果
            </div>
          </div>
        </div>

        <!-- Detection History -->
        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="12" cy="12" r="10"/>
                <polyline points="12 6 12 12 16 14"/>
              </svg>
              检测历史
            </h3>
            <button 
              v-if="detectionHistory.length > 0"
              class="clear-btn"
              @click="clearHistory"
            >
              清空
            </button>
          </div>
          <div class="history-list">
            <TransitionGroup name="history">
              <div 
                v-for="item in detectionHistory" 
                :key="item.id"
                class="history-item"
              >
                <div 
                  class="detection-color" 
                  :style="{ backgroundColor: getColor(item.class) }"
                ></div>
                <div class="history-info">
                  <span class="history-name">{{ item.class }}</span>
                  <span class="history-time">{{ item.time }}</span>
                </div>
                <span class="detection-score">
                  {{ Math.round(item.score * 100) }}%
                </span>
              </div>
            </TransitionGroup>
            <div v-if="detectionHistory.length === 0" class="empty-state">
              高置信度检测将显示在这里
            </div>
          </div>
        </div>
      </aside>
    </main>

    <!-- Footer -->
    <footer class="footer">
      <p>基于 TensorFlow.js ({{ currentBackend }}) + COCO-SSD 模型 | 支持 80+ 物体类别识别</p>
    </footer>
  </div>
</template>

<style scoped>
.app-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

/* Header */
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 1rem 2rem;
  background: rgba(255, 255, 255, 0.05);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}

.logo {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}

.logo-icon {
  width: 40px;
  height: 40px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 8px;
}

.logo-icon svg {
  width: 100%;
  height: 100%;
}

.logo h1 {
  font-size: 1.5rem;
  font-weight: 700;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.status-bar {
  display: flex;
  gap: 1.5rem;
}

.status-item {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.875rem;
  color: rgba(255, 255, 255, 0.6);
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #f59e0b;
  animation: pulse 2s infinite;
}

.status-item.active .status-dot {
  background: #10b981;
}

.backend {
  background: rgba(255, 255, 255, 0.1);
  padding: 0.25rem 0.75rem;
  border-radius: 20px;
  font-weight: 600;
}

.backend.webgpu {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: #fff;
}

.backend-icon {
  margin-right: 0.25rem;
}

.fps {
  background: rgba(255, 255, 255, 0.1);
  padding: 0.25rem 0.75rem;
  border-radius: 20px;
  font-weight: 600;
  color: #10b981;
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.5; }
}

/* Loading Overlay */
.loading-overlay {
  position: fixed;
  inset: 0;
  background: rgba(15, 12, 41, 0.95);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 100;
}

.loading-content {
  text-align: center;
}

.loading-spinner {
  width: 60px;
  height: 60px;
  border: 4px solid rgba(255, 255, 255, 0.1);
  border-top-color: #667eea;
  border-radius: 50%;
  animation: spin 1s linear infinite;
  margin: 0 auto 1.5rem;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

.loading-content h2 {
  font-size: 1.5rem;
  margin-bottom: 1rem;
}

.progress-bar {
  width: 300px;
  height: 6px;
  background: rgba(255, 255, 255, 0.1);
  border-radius: 3px;
  overflow: hidden;
  margin: 0 auto 1rem;
}

.progress-fill {
  height: 100%;
  background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
  transition: width 0.3s ease;
}

.loading-status {
  color: #667eea;
  font-weight: 500;
  margin-bottom: 1rem;
}

.loading-hint {
  color: rgba(255, 255, 255, 0.5);
  font-size: 0.875rem;
}

/* Error Banner */
.error-banner {
  background: rgba(239, 68, 68, 0.2);
  border: 1px solid rgba(239, 68, 68, 0.3);
  padding: 0.75rem 1.5rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  color: #fca5a5;
}

.error-banner button {
  background: none;
  border: none;
  color: inherit;
  font-size: 1.25rem;
  cursor: pointer;
  opacity: 0.7;
}

.error-banner button:hover {
  opacity: 1;
}

/* Main Content */
.main-content {
  flex: 1;
  display: grid;
  grid-template-columns: 1fr 320px;
  gap: 1.5rem;
  padding: 1.5rem 2rem;
}

/* Video Section */
.video-section {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.video-container {
  position: relative;
  background: rgba(0, 0, 0, 0.3);
  border-radius: 16px;
  overflow: hidden;
  aspect-ratio: 4/3;
  box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
}

.video-container video {
  position: absolute;
  width: 100%;
  height: 100%;
  object-fit: cover;
  opacity: 0;
}

.video-container canvas {
  width: 100%;
  height: 100%;
  object-fit: contain;
}

.video-controls {
  position: absolute;
  bottom: 1rem;
  left: 50%;
  transform: translateX(-50%);
  display: flex;
  gap: 0.75rem;
  background: rgba(0, 0, 0, 0.6);
  backdrop-filter: blur(10px);
  padding: 0.5rem;
  border-radius: 12px;
}

.control-btn {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.625rem 1rem;
  background: rgba(255, 255, 255, 0.1);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 8px;
  color: #fff;
  font-size: 0.875rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s ease;
}

.control-btn svg {
  width: 18px;
  height: 18px;
}

.control-btn:hover:not(:disabled) {
  background: rgba(255, 255, 255, 0.2);
}

.control-btn.active {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-color: transparent;
}

.control-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

/* Detection Stats */
.detection-stats {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 1rem;
}

.stat-card {
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 12px;
  padding: 1.25rem;
  text-align: center;
}

.stat-value {
  font-size: 2.5rem;
  font-weight: 700;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.stat-label {
  color: rgba(255, 255, 255, 0.6);
  font-size: 0.875rem;
  margin-top: 0.25rem;
}

/* Sidebar */
.sidebar {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.panel {
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 16px;
  padding: 1.25rem;
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.panel-title {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 1rem;
  font-weight: 600;
  margin-bottom: 1rem;
}

.panel-title svg {
  width: 20px;
  height: 20px;
  opacity: 0.7;
}

.clear-btn {
  background: rgba(239, 68, 68, 0.2);
  border: none;
  color: #fca5a5;
  padding: 0.25rem 0.75rem;
  border-radius: 6px;
  font-size: 0.75rem;
  cursor: pointer;
  transition: background 0.2s;
}

.clear-btn:hover {
  background: rgba(239, 68, 68, 0.3);
}

.detection-list,
.history-list {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  max-height: 250px;
  overflow-y: auto;
}

.detection-item,
.history-item {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.75rem;
  background: rgba(255, 255, 255, 0.05);
  border-radius: 8px;
}

.detection-color {
  width: 12px;
  height: 12px;
  border-radius: 4px;
  flex-shrink: 0;
}

.detection-name,
.history-name {
  flex: 1;
  font-weight: 500;
  text-transform: capitalize;
}

.detection-score {
  font-size: 0.875rem;
  color: #10b981;
  font-weight: 600;
}

.history-info {
  flex: 1;
  display: flex;
  flex-direction: column;
}

.history-time {
  font-size: 0.75rem;
  color: rgba(255, 255, 255, 0.4);
}

.empty-state {
  text-align: center;
  padding: 2rem 1rem;
  color: rgba(255, 255, 255, 0.4);
  font-size: 0.875rem;
}

/* History Animation */
.history-enter-active {
  transition: all 0.3s ease;
}

.history-leave-active {
  transition: all 0.3s ease;
  position: absolute;
}

.history-enter-from {
  opacity: 0;
  transform: translateX(-20px);
}

.history-leave-to {
  opacity: 0;
  transform: translateX(20px);
}

/* Footer */
.footer {
  text-align: center;
  padding: 1rem;
  color: rgba(255, 255, 255, 0.4);
  font-size: 0.875rem;
  border-top: 1px solid rgba(255, 255, 255, 0.05);
}

/* Responsive */
@media (max-width: 900px) {
  .main-content {
    grid-template-columns: 1fr;
  }
  
  .header {
    flex-direction: column;
    gap: 1rem;
  }
  
  .sidebar {
    flex-direction: row;
    flex-wrap: wrap;
  }
  
  .panel {
    flex: 1;
    min-width: 280px;
  }
}
</style>
