"use client";

import React from "react";
import type { ClassProbs } from "@/types/api";

export interface ProbPoint {
  timestamp_s: number;
  probs: ClassProbs;
}

interface ProbabilityChartProps {
  points: ProbPoint[];
  threshold: number;
}

export function ProbabilityChart({ points, threshold }: ProbabilityChartProps) {
  const width = 560;
  const height = 180;
  const pad = 16;
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;

  const buildPath = (key: keyof ClassProbs) => {
    if (points.length < 2) return "";
    return points
      .map((pt, i) => {
        const x = pad + (i / (points.length - 1)) * innerW;
        const y = pad + (1 - Math.min(1, Math.max(0, pt.probs[key]))) * innerH;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  const thrY = pad + (1 - threshold) * innerH;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span className="font-medium text-slate-200">Probabilitas Temporal (5 detik terakhir)</span>
        <div className="flex gap-3">
          <span className="text-emerald-400">Normal</span>
          <span className="text-amber-400">Talking</span>
          <span className="text-rose-400">Yawning</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-44 bg-slate-950/80 rounded-lg">
        <line
          x1={pad}
          y1={thrY}
          x2={width - pad}
          y2={thrY}
          stroke="#94a3b8"
          strokeWidth="1"
          strokeDasharray="4 4"
        />
        <text x={pad + 4} y={thrY - 4} fill="#94a3b8" fontSize="10">
          thr={threshold.toFixed(2)}
        </text>
        <path d={buildPath("Normal")} fill="none" stroke="#34d399" strokeWidth="2" />
        <path d={buildPath("Talking")} fill="none" stroke="#fbbf24" strokeWidth="2" />
        <path d={buildPath("Yawning")} fill="none" stroke="#fb7185" strokeWidth="2.5" />
      </svg>
    </div>
  );
}
