export interface ApiValidationError {
  field: string;
  reason: string;
}

export interface ApiResponse<T> {
  status: "success" | "error";
  message: string;
  data: T | null;
  errors?: ApiValidationError[];
}

export interface HealthData {
  model_name: string;
  backbone: string;
  classes: string[];
  runtime: string;
  bundle_loaded: boolean;
}

export interface ClassProbs {
  Normal: number;
  Talking: number;
  Yawning: number;
}

export interface GeomFeatures {
  mar_inner: number;
  mar_outer: number;
  mouth_box_ratio: number;
}

export interface FacePrediction {
  face_index: number;
  predicted_class: string;
  probs: ClassProbs;
  is_alert_active: boolean;
  geom: GeomFeatures;
  mouth_bbox?: number[];
  mouth_landmarks?: [number, number][];
}

export interface FramePredictionData {
  timestamp_s: number;
  face_detected: boolean;
  raw_probs?: ClassProbs;
  smoothed_probs?: ClassProbs;
  predicted_class: string;
  is_alert_active: boolean;
  geom?: GeomFeatures;
  mouth_bbox?: number[];
  mouth_landmarks?: [number, number][];
  faces?: FacePrediction[];
}

export interface YawnEvent {
  start_s: number;
  end_s: number;
  duration_s: number;
  peak_prob: number;
}

export interface VideoSummary {
  duration_s: number;
  fps: number;
  total_frames_analyzed: int_or_number;
  yawn_count: number;
  total_yawn_duration_s: number;
  yawn_events: YawnEvent[];
}

type int_or_number = number;

export interface VideoJobData {
  job_id: string;
  state: "queued" | "processing" | "completed" | "failed";
  progress: number;
  error?: string;
  summary?: VideoSummary;
  annotated_video_url?: string;
}
