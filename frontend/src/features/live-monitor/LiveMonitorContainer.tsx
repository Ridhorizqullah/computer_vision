"use client";

import React from "react";
import { AlertBanner } from "@/components/AlertBanner";
import { ProbabilityChart } from "@/components/ProbabilityChart";
import { useLiveStream } from "./useLiveStream";

export function LiveMonitorContainer() {
  const {
    videoRef,
    canvasRef,
    overlayRef,
    isRunning,
    threshold,
    setThreshold,
    emaAlpha,
    setEmaAlpha,
    audioEnabled,
    setAudioEnabled,
    error,
    latest,
    history,
    start,
    stop,
  } = useLiveStream();

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="space-y-4">
        <div className="relative aspect-video overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
          <video ref={videoRef} muted playsInline className="h-full w-full object-cover" />
          <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full object-cover" />
          <canvas ref={canvasRef} className="hidden" />
          {!isRunning && (
            <div className="absolute inset-0 flex items-center justify-center text-sm text-slate-400">
              Kamera nonaktif. Klik Mulai Monitoring.
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {!isRunning ? (
            <button
              onClick={start}
              className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500"
            >
              Mulai Monitoring
            </button>
          ) : (
            <button
              onClick={stop}
              className="rounded-lg bg-rose-600 px-4 py-2 text-sm font-semibold text-white hover:bg-rose-500"
            >
              Hentikan
            </button>
          )}
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={audioEnabled}
              onChange={(e) => setAudioEnabled(e.target.checked)}
            />
            Peringatan Audio
          </label>
        </div>

        {error && <p className="text-xs text-rose-400">{error}</p>}
      </div>

      <div className="space-y-4">
        <AlertBanner
          predictedClass={latest?.predicted_class ?? "NoFace"}
          isAlertActive={latest?.is_alert_active ?? false}
          faceDetected={latest?.face_detected ?? false}
          geom={latest?.geom}
          probs={latest?.smoothed_probs}
        />

        <ProbabilityChart points={history} threshold={threshold} />

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3 text-xs text-slate-300">
          <div className="flex items-center justify-between">
            <span>Ambang Yawning: {threshold.toFixed(2)}</span>
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-48"
            />
          </div>
          <div className="flex items-center justify-between">
            <span>EMA Alpha: {emaAlpha.toFixed(2)}</span>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              value={emaAlpha}
              onChange={(e) => setEmaAlpha(Number(e.target.value))}
              className="w-48"
            />
          </div>
        </div>
      </div>
    </div>
  );
}
