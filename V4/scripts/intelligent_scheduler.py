
from pathlib import Path
import subprocess
import shutil
import time
import json
import os

import numpy as np
import pandas as pd
import joblib

from Bio import SeqIO


class BioAlignScheduler:

    def __init__(self, model_path, metadata_path,
                 build_dir, matrix_path):

        self.model = joblib.load(model_path)

        self.metadata = json.loads(
            Path(metadata_path).read_text()
        )

        self.build_dir = Path(build_dir)
        self.matrix_path = Path(matrix_path)

        self.cpu_threads = min(
            2, len(os.sched_getaffinity(0))
        )

        self.engines = {
            "Scalar_CPU":
                self.build_dir / "sw_openmp",

            "OpenMP_CPU":
                self.build_dir / "sw_openmp",

            "AVX2_SIMD":
                self.build_dir / "sw_simd_avx2",

            "CUDA_V3":
                self.build_dir / "sw_cuda_tunable"
        }

    def detect_hardware(self):

        cpu_info = Path(
            "/proc/cpuinfo"
        ).read_text().lower()

        hardware = {
            "cpu_threads": self.cpu_threads,
            "avx2": "avx2" in cpu_info.split(),
            "gpu_available": False,
            "gpu_name": None,
            "gpu_free_mib": 0
        }

        if shutil.which("nvidia-smi"):

            try:
                output = subprocess.check_output([
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=name,memory.free",
                    "--format=csv,noheader,nounits"
                ], text=True, timeout=10)

                name, memory = output.strip().split(",")

                hardware["gpu_available"] = True
                hardware["gpu_name"] = name.strip()
                hardware["gpu_free_mib"] = int(memory)

            except (
                subprocess.SubprocessError,
                ValueError
            ):
                pass

        return hardware

    def extract_features(self, query_path, database_path):

        query = SeqIO.read(query_path, "fasta")

        lengths = np.array([
            len(record.seq)
            for record in SeqIO.parse(
                database_path, "fasta"
            )
        ])

        if len(query.seq) == 0:
            raise ValueError("Empty query")

        if len(lengths) == 0 or np.any(lengths == 0):
            raise ValueError("Invalid database")

        mean = float(lengths.mean())
        std = float(lengths.std())

        # Approximate workload distribution.
        if lengths.min() >= 400:
            distribution = "long"
        elif lengths.max() <= 150:
            distribution = "short"
        elif lengths.min() >= 150 and lengths.max() <= 400:
            distribution = "medium"
        else:
            distribution = "mixed"

        return {
            "query_length": len(query.seq),
            "database_size": len(lengths),
            "distribution": distribution,
            "mean_target_length": mean,
            "min_target_length": int(lengths.min()),
            "max_target_length": int(lengths.max()),
            "std_target_length": std,
            "total_residues": int(lengths.sum()),
            "total_dp_cells":
                int(len(query.seq) * lengths.sum()),
            "length_cv": std / mean,
            "estimated_gpu_workspace_mib":
                len(lengths) * 3 *
                (int(lengths.max()) + 1) * 4 / 1024**2,
            "cpu_threads": self.cpu_threads
        }

    def predict_backends(self, features, hardware,
                         allow_gpu=True):

        rows = []

        for backend, executable in self.engines.items():

            if not executable.is_file():
                continue

            if backend == "AVX2_SIMD" and not hardware["avx2"]:
                continue

            if backend == "CUDA_V3":

                if not allow_gpu or not hardware["gpu_available"]:
                    continue

                if features["estimated_gpu_workspace_mib"] > (
                    hardware["gpu_free_mib"] * 0.20
                ):
                    continue

            rows.append({
                **features,
                "backend": backend
            })

        if not rows:
            raise RuntimeError("No feasible backend")

        frame = pd.DataFrame(rows)

        predictions = self.model.predict(
            frame[self.metadata["features"]]
        )

        frame["predicted_seconds"] = np.maximum(
            predictions, 1e-6
        )

        return frame.sort_values(
            "predicted_seconds"
        ).reset_index(drop=True)

    def execute_backend(self, backend,
                        query_path, database_path):

        command = [
            str(self.engines[backend]),
            str(query_path),
            str(database_path),
            str(self.matrix_path),
            "11", "1"
        ]

        if backend == "Scalar_CPU":
            command += ["1", "static"]

        elif backend == "OpenMP_CPU":
            command += [
                str(self.cpu_threads), "dynamic"
            ]

        elif backend == "CUDA_V3":
            command += ["32"]

        start = time.perf_counter()

        output = subprocess.check_output(
            command, text=True, timeout=60
        )

        elapsed = time.perf_counter() - start

        metrics = {}
        scores = []

        for line in output.splitlines():

            parts = line.split(",")

            if parts[0] == "SCORE":
                scores.append(int(parts[2]))
            else:
                metrics[parts[0]] = float(parts[1])

        return {
            "backend": backend,
            "scores": scores,
            "compute_seconds": metrics["TIME"],
            "wall_seconds": elapsed,
            "gcups": metrics["GCUPS"]
        }

    def search(self, query_path, database_path,
               allow_gpu=True):

        total_start = time.perf_counter()

        hardware = self.detect_hardware()

        features = self.extract_features(
            query_path, database_path
        )

        inference_start = time.perf_counter()

        predictions = self.predict_backends(
            features, hardware, allow_gpu
        )

        inference_seconds = (
            time.perf_counter() - inference_start
        )

        scheduling_seconds = (
            time.perf_counter() - total_start
        )

        failures = []

        for row in predictions.to_dict("records"):

            backend = row["backend"]

            try:
                result = self.execute_backend(
                    backend, query_path, database_path
                )

                if len(result["scores"]) != features["database_size"]:
                    raise RuntimeError("Incomplete results")

                result.update({
                    "predicted_seconds":
                        row["predicted_seconds"],

                    "inference_seconds":
                        inference_seconds,

                    "scheduling_seconds":
                        scheduling_seconds,

                    "total_seconds":
                        time.perf_counter() - total_start,

                    "features": features,
                    "hardware": hardware,
                    "failed_backends": failures,

                    "predictions": predictions[
                        ["backend", "predicted_seconds"]
                    ].to_dict("records")
                })

                return result

            except (
                subprocess.SubprocessError,
                OSError,
                RuntimeError
            ) as error:

                failures.append({
                    "backend": backend,
                    "error": str(error)
                })

        raise RuntimeError(
            f"All execution backends failed: {failures}"
        )
