"use client";

import React, { useEffect, useState } from "react";
import { API_BASE_URL, fetchVideoJob, submitVideoAnalysis } from "@/lib/apiClient";
import type { VideoJobData } from "@/types/api";
import { EventTimeline } from "@/components/EventTimeline";

export function VideoAnalysisContainer() {
  const [file, setFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState(0.7);
  const [emaAlpha, setEmaAlpha] = useState(0.25);
  const [job, setJob] = useState<VideoJobData | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!job || job.state === "completed" || job.state === "failed") return;
    const id = window.setInterval(async () => {
      try {
        const res = await fetchVideoJob(job.job_id);
        if (res.status === "success" && res.data) {
          setJob(res.data);
        }
      } catch {
        // Keep polling on transient error
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [job]);

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setError(null);
    setSubmitting(true);
    try {
      const res = await submitVideoAnalysis(file, threshold, emaAlpha);
      if (res.status === "error" || !res.data) {
        setError(res.message || "Gagal mengirim video.");
        return;
      }
      setJob({ job_id: res.data.job_id, state: "queued", progress: 0 });
    } catch {
      setError("Gagal menghubungi server backend.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleExportCsv = () => {
    if (!job?.summary) return;
    const rows = [
      "start_s,end_s,duration_s,peak_prob",
      ...job.summary.yawn_events.map(
        (ev) => `${ev.start_s},${ev.end_s},${ev.duration_s},${ev.peak_prob}`
      ),
    ];
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `yawn_events_${job.job_id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleAnalyze}
        className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <input
            type="file"
            accept=".mp4,.avi,.mov,.mkv"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="text-xs text-slate-300 file:mr-4 file:rounded-lg file:border-0 file:bg-slate-800 file:px-4 file:py-2 file:text-xs file:font-semibold file:text-slate-200 hover:file:bg-slate-700"
          />
          <button
            type="submit"
            disabled={!file || submitting}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
          >
            {submitting ? "Mengunggah..." : "Analisis Video"}
          </button>
        </div>

        <div className="flex flex-wrap gap-6 text-xs text-slate-300">
          <label className="flex items-center gap-2">
            Threshold: {threshold.toFixed(2)}
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
          </label>
          <label className="flex items-center gap-2">
            EMA Alpha: {emaAlpha.toFixed(2)}
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              value={emaAlpha}
              onChange={(e) => setEmaAlpha(Number(e.target.value))}
            />
          </label>
        </div>
        {error && <p className="text-xs text-rose-400">{error}</p>}
      </form>

      {job && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 flex items-center justify-between text-xs">
            <span>
              Job <code className="text-slate-300">{job.job_id}</code> —{" "}
              <strong className="uppercase">{job.state}</strong>
            </span>
            <span className="font-mono">{job.progress}%</span>
          </div>

          {job.state === "failed" && (
            <p className="text-sm text-rose-400">Error: {job.error}</p>
          )}

          {job.state === "completed" && job.summary && (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <p className="text-xs text-slate-400">Durasi Video</p>
                  <p className="text-xl font-bold">{job.summary.duration_s} s</p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <p className="text-xs text-slate-400">Jumlah Menguap</p>
                  <p className="text-xl font-bold text-rose-400">{job.summary.yawn_count}</p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <p className="text-xs text-slate-400">Total Durasi Menguap</p>
                  <p className="text-xl font-bold">{job.summary.total_yawn_duration_s} s</p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <p className="text-xs text-slate-400">Frame Dianalisis</p>
                  <p className="text-xl font-bold">{job.summary.total_frames_analyzed}</p>
                </div>
              </div>

              {job.annotated_video_url && (
                <video
                  controls
                  src={`${API_BASE_URL}${job.annotated_video_url}`}
                  className="w-full max-h-96 rounded-xl border border-slate-800 bg-black"
                />
              )}

              <EventTimeline
                events={job.summary.yawn_events}
                durationS={job.summary.duration_s}
                onExportCsv={handleExportCsv}
              />
            </>
          )}
        </div>
      )}
    </div>
  );
}
