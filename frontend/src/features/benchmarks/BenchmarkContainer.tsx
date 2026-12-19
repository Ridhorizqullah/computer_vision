"use client";

import React, { useEffect, useState } from "react";
import { fetchBenchmarks } from "@/lib/apiClient";
import type { BenchmarkData } from "@/types/api";
import { BenchmarkTable } from "@/components/BenchmarkTable";

export function BenchmarkContainer() {
  const [data, setData] = useState<BenchmarkData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchBenchmarks()
      .then((res) => {
        if (res.status === "success" && res.data) {
          setData(res.data);
        } else {
          setError(res.message || "Gagal memuat benchmark.");
        }
      })
      .catch(() => setError("Gagal menghubungi server backend."))
      .finally(() => setLoading(false));
  }, []);

  return <BenchmarkTable data={data} loading={loading} error={error} />;
}
