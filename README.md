# Web AI 视频识别演示

基于 Vue 3 + TypeScript 的浏览器端实时视频人体/人脸检测应用。

## 功能特性

- 支持摄像头实时检测和本地视频文件上传
- 多种检测模型可选：
  - MoveNet - 人体姿态检测（多人骨骼追踪）
  - BlazeFace - 人脸检测（极速）
  - COCO-SSD - 通用目标检测
  - YOLOv8n / YOLO11n - 人体检测（ONNX Runtime）

## 技术栈

- Vue 3 + TypeScript
- Vite
- TensorFlow.js (WebGPU/WebGL)
- ONNX Runtime Web

## 安装

```bash
pnpm install
```

## 开发

```bash
pnpm dev
```

## 构建

```bash
pnpm build
```

## YOLO 模型配置

如需使用 YOLO 模型，需要：

1. 安装 vite-plugin-static-copy 插件：
   ```bash
   pnpm add -D vite-plugin-static-copy
   ```

2. 将 ONNX 模型文件放入 `public/` 目录

3. 更新 `vite.config.ts` 配置 WASM 文件复制
