/// <reference types="vite/client" />

declare module '*.vue' {
  import type { DefineComponent } from 'vue'
  const component: DefineComponent<{}, {}, any>
  export default component
}

declare module '@tensorflow-models/coco-ssd' {
  export interface DetectedObject {
    bbox: [number, number, number, number]
    class: string
    score: number
  }

  export interface ObjectDetection {
    detect (
      img: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
      maxNumBoxes?: number,
      minScore?: number
    ): Promise<DetectedObject[]>
  }

  export function load (config?: { base?: string }): Promise<ObjectDetection>
}

declare module '@tensorflow-models/blazeface' {
  export interface NormalizedFace {
    topLeft: [number, number] | Float32Array
    bottomRight: [number, number] | Float32Array
    landmarks?: Array<[number, number]> | Float32Array[]
    probability: number | Float32Array
  }

  export interface BlazeFaceModel {
    estimateFaces (
      input: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
      returnTensors?: boolean,
      flipHorizontal?: boolean,
      annotateBoxes?: boolean
    ): Promise<NormalizedFace[]>
  }

  export function load (config?: { maxFaces?: number }): Promise<BlazeFaceModel>
}

declare module '@tensorflow-models/pose-detection' {
  export enum SupportedModels {
    MoveNet = 'MoveNet',
    BlazePose = 'BlazePose',
    PoseNet = 'PoseNet'
  }

  export interface Keypoint {
    x: number
    y: number
    score?: number
    name?: string
  }

  export interface Pose {
    keypoints: Keypoint[]
    score?: number
    box?: { xMin: number; yMin: number; xMax: number; yMax: number; width: number; height: number }
  }

  export interface PoseDetector {
    estimatePoses (
      image: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
      config?: { maxPoses?: number; flipHorizontal?: boolean }
    ): Promise<Pose[]>
    dispose (): void
  }

  export interface MoveNetModelConfig {
    modelType?: 'SinglePose.Lightning' | 'SinglePose.Thunder' | 'MultiPose.Lightning'
    enableSmoothing?: boolean
    minPoseScore?: number
    multiPoseMaxDimension?: number
  }

  export function createDetector (
    model: SupportedModels,
    config?: MoveNetModelConfig
  ): Promise<PoseDetector>
}

declare module '@tensorflow/tfjs-backend-webgpu'
