"use client";

import React from "react";
import type { YawnEvent } from "@/types/api";

interface EventTimelineProps {
  events: YawnEvent[];
  durationS: number;
  onExportCsv: () => void;
}

export function EventTimeline({ events, durationS, onExportCsv }: EventTimelineProps) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-200">
          Timeline Kejadian Menguap ({events.length} event)
        </h3>
        <button
          onClick={onExportCsv}
          disabled={events.length === 0}
          className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
        >
          Unduh CSV
        </button>
      </div>

      {/* Visual timeline bar */}
      <div className="relative h-6 w-full overflow-hidden rounded-md bg-slate-950 border border-slate-800">
        {durationS > 0 &&
          events.map((ev, i) => {
            const left = `${(ev.start_s / durationS) * 100}%`;
            const width = `${Math.max(1.5, (ev.duration_s / durationS) * 100)}%`;
            return (
              <div
                key={i}
                title={`${ev.start_s}s - ${ev.end_s}s (peak=${ev.peak_prob})`}
                style={{ left, width }}
                className="absolute top-0 bottom-0 bg-rose-500/80"
              />
            );
          })}
      </div>

      {events.length === 0 ? (
        <p className="text-xs text-slate-400">Tidak ada kejadian menguap yang memenuhi durasi minimum.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">#</th>
                <th className="py-2 pr-4">Mulai (s)</th>
                <th className="py-2 pr-4">Selesai (s)</th>
                <th className="py-2 pr-4">Durasi (s)</th>
                <th className="py-2">Peak P(Yawn)</th>
              </tr>
            </thead>
            <tbody>
              {events.map((ev, idx) => (
                <tr key={idx} className="border-b border-slate-800/60">
                  <td className="py-2 pr-4 font-mono">{idx + 1}</td>
                  <td className="py-2 pr-4 font-mono">{ev.start_s.toFixed(2)}</td>
                  <td className="py-2 pr-4 font-mono">{ev.end_s.toFixed(2)}</td>
                  <td className="py-2 pr-4 font-mono">{ev.duration_s.toFixed(2)}</td>
                  <td className="py-2 font-mono text-rose-400">{ev.peak_prob.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
