<template>
  <div class="app">
    <header class="header">
      <h1>SmolVLM2 WebGPU 摄像头演示</h1>
      <div class="status">
        <span>{{ backendText }}</span>
        <span>{{ modelStatusText }}</span>
      </div>
    </header>
    <WebcamDemo />
  </div>
</template>

<script setup lang="ts">
import { ref } from "vue";
import WebcamDemo from "./home.vue";
const backendText = ref("后端: WebGPU 或 WebGL");
const modelStatusText = ref("模型: Coco-SSD 已集成");
</script>
