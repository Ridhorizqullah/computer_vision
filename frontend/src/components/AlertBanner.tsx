"use client";

import React from "react";
import type { ClassProbs, GeomFeatures } from "@/types/api";

interface AlertBannerProps {
  predictedClass: string;
  isAlertActive: boolean;
  faceDetected: boolean;
  geom?: GeomFeatures;
  probs?: ClassProbs;
}

const CLASS_STYLES: Record<string, string> = {
  Normal: "border-emerald-500/40 bg-emerald-950/40 text-emerald-300",
  Talking: "border-amber-500/40 bg-amber-950/40 text-amber-300",
  Yawning: "border-rose-500 bg-rose-950/70 text-rose-200 animate-pulse",
  NoFace: "border-slate-700 bg-slate-900/60 text-slate-400",
};

export function AlertBanner({
  predictedClass,
  isAlertActive,
  faceDetected,
  geom,
  probs,
}: AlertBannerProps) {
  const style = CLASS_STYLES[predictedClass] ?? CLASS_STYLES.NoFace;

  return (
    <div className={`rounded-xl border p-4 transition-colors ${style}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-xs uppercase tracking-wider opacity-75">Status Deteksi</p>
          <p className="text-2xl font-bold">
            {isAlertActive ? "PERINGATAN: MENGUAP TERDETEKSI" : faceDetected ? predictedClass : "Wajah Tidak Terdeteksi"}
          </p>
        </div>
        {geom && (
          <div className="flex gap-4 text-xs font-mono opacity-90">
            <span>MAR_in: {geom.mar_inner.toFixed(3)}</span>
            <span>MAR_out: {geom.mar_outer.toFixed(3)}</span>
            <span>BoxRatio: {geom.mouth_box_ratio.toFixed(3)}</span>
          </div>
        )}
      </div>
      {probs && (
        <div className="mt-3 grid grid-cols-3 gap-2 text-xs font-mono">
          <div className="rounded bg-slate-950/50 px-2.5 py-1.5 text-emerald-300">
            Normal: {(probs.Normal * 100).toFixed(1)}%
          </div>
          <div className="rounded bg-slate-950/50 px-2.5 py-1.5 text-amber-300">
            Talking: {(probs.Talking * 100).toFixed(1)}%
          </div>
          <div className="rounded bg-slate-950/50 px-2.5 py-1.5 text-rose-300">
            Yawning: {(probs.Yawning * 100).toFixed(1)}%
          </div>
        </div>
      )}
    </div>
  );
}
