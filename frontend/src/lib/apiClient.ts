import type { ApiResponse, BenchmarkData, HealthData, VideoJobData } from "@/types/api";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export function getWsStreamUrl(): string {
  const wsBase = API_BASE_URL.replace(/^http/, "ws");
  return `${wsBase}/api/v1/ws/stream`;
}

export async function fetchHealth(): Promise<ApiResponse<HealthData>> {
  const res = await fetch(`${API_BASE_URL}/api/v1/health`, { cache: "no-store" });
  return res.json();
}

export async function submitVideoAnalysis(
  file: File,
  threshold: number,
  emaAlpha: number
): Promise<ApiResponse<{ job_id: string }>> {
  const form = new FormData();
  form.append("file", file);
  form.append("threshold", String(threshold));
  form.append("ema_alpha", String(emaAlpha));

  const res = await fetch(`${API_BASE_URL}/api/v1/videos/analyze`, {
    method: "POST",
    body: form,
  });
  return res.json();
}

export async function fetchVideoJob(jobId: string): Promise<ApiResponse<VideoJobData>> {
  const res = await fetch(`${API_BASE_URL}/api/v1/videos/jobs/${jobId}`, {
    cache: "no-store",
  });
  return res.json();
}

export async function fetchBenchmarks(): Promise<ApiResponse<BenchmarkData>> {
  const res = await fetch(`${API_BASE_URL}/api/v1/benchmarks`, { cache: "no-store" });
  return res.json();
}
