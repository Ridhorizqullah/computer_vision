"use client";

import React from "react";
import type { BenchmarkData } from "@/types/api";

interface BenchmarkTableProps {
  data: BenchmarkData | null;
  loading: boolean;
  error: string | null;
}

export function BenchmarkTable({ data, loading, error }: BenchmarkTableProps) {
  if (loading) {
    return <p className="text-sm text-slate-400">Memuat data benchmark...</p>;
  }
  if (error) {
    return <p className="text-sm text-rose-400">{error}</p>;
  }
  if (!data || !data.available) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6 text-sm text-slate-300 space-y-2">
        <p className="font-semibold text-slate-100">Benchmark CSV Belum Tersedia</p>
        <p className="text-xs text-slate-400">
          {data?.note || "Jalankan driver_yawning_detection_v3.ipynb (QUICK_MODE=False) dan arahkan BENCHMARK_CSV_PATH ke file results_*.csv."}
        </p>
      </div>
    );
  }

  const columns = data.rows.length > 0 ? Object.keys(data.rows[0]) : [];

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-200">Hasil Evaluasi Lintas-Domain</h3>
        <span className="text-xs font-mono text-slate-400">{data.source}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs text-slate-300">
          <thead className="border-b border-slate-800 text-slate-400">
            <tr>
              {columns.map((c) => (
                <th key={c} className="py-2 pr-4 whitespace-nowrap">{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows.map((row, i) => (
              <tr key={i} className="border-b border-slate-800/60">
                {columns.map((c) => (
                  <td key={c} className="py-2 pr-4 font-mono whitespace-nowrap">{row[c]}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
