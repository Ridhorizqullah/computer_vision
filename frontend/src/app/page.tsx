"use client";

import React, { useEffect, useState } from "react";
import { fetchHealth } from "@/lib/apiClient";
import type { HealthData } from "@/types/api";
import { LiveMonitorContainer } from "@/features/live-monitor/LiveMonitorContainer";
import { VideoAnalysisContainer } from "@/features/video-analysis/VideoAnalysisContainer";
import { BenchmarkContainer } from "@/features/benchmarks/BenchmarkContainer";

type Tab = "live" | "video" | "benchmarks";

export default function HomePage() {
  const [tab, setTab] = useState<Tab>("live");
  const [health, setHealth] = useState<HealthData | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((res) => {
        if (res.status === "success" && res.data) {
          setHealth(res.data);
        }
      })
      .catch(() => setHealth(null));
  }, []);

  return (
    <main className="mx-auto max-w-6xl px-4 py-8 space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Driver Yawning Detection
          </h1>
          <p className="text-xs text-slate-400">
            Cross-Domain Evaluation Platform (YawDD Siang &rarr; NITYMED Malam)
          </p>
        </div>

        <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs">
          <span
            className={`h-2 w-2 rounded-full ${
              health ? (health.bundle_loaded ? "bg-emerald-400" : "bg-amber-400") : "bg-rose-500"
            }`}
          />
          {health ? (
            <span className="font-mono text-slate-300">
              {health.model_name} ({health.runtime})
            </span>
          ) : (
            <span className="text-slate-400">Backend offline</span>
          )}
        </div>
      </header>

      <nav className="flex gap-2">
        {(
          [
            ["live", "Live Webcam"],
            ["video", "Analisis Video"],
            ["benchmarks", "Benchmark Lintas-Domain"],
          ] as [Tab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            onClick={() => setTab(key)}
            className={`rounded-lg px-4 py-2 text-sm font-medium transition-colors ${
              tab === key
                ? "bg-slate-800 text-white"
                : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
            }`}
          >
            {label}
          </button>
        ))}
      </nav>

      <section>
        {tab === "live" && <LiveMonitorContainer />}
        {tab === "video" && <VideoAnalysisContainer />}
        {tab === "benchmarks" && <BenchmarkContainer />}
      </section>
    </main>
  );
}
