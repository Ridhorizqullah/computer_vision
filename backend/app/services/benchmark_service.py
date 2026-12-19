import csv
import os
from typing import Any, Dict, List


class BenchmarkService:
    """Reads exported evaluation results CSV from driver_yawning_detection_v3.ipynb."""

    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path

    def get_benchmarks(self) -> Dict[str, Any]:
        if not self.csv_path or not os.path.exists(self.csv_path):
            return {
                "available": False,
                "source": self.csv_path or None,
                "rows": [],
                "note": "No results_*.csv configured. Run driver_yawning_detection_v3.ipynb (QUICK_MODE=False) and set BENCHMARK_CSV_PATH.",
            }

        rows: List[Dict[str, Any]] = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))

        return {
            "available": True,
            "source": os.path.basename(self.csv_path),
            "rows": rows,
        }
