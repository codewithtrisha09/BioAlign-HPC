
from pathlib import Path
from io import StringIO
import tempfile
import subprocess
import sys
import os
import time
import json

from Bio import SeqIO
from Bio.Align import substitution_matrices

ROOT = Path(__file__).resolve().parent.parent

BUILD = Path(
    os.environ.get(
        "BIOALIGN_BUILD_DIR",
        str(ROOT / "build")
    )
)

MATRICES = ROOT / "V3/data/matrices"

MAX_CELLS = 500_000_000
MAX_LENGTH = 5000
MAX_TARGETS = 2000


def compile_engines():

    BUILD.mkdir(parents=True, exist_ok=True)

    engines = [
        (
            "sw_openmp",
            ROOT / "V2/src/sw_openmp.cpp",
            ["-fopenmp"]
        ),
        (
            "sw_traceback_compact",
            ROOT / "V3/src/sw_traceback_compact.cpp",
            []
        )
    ]

    cpu_info = Path("/proc/cpuinfo").read_text()

    if "avx2" in cpu_info.split():

        engines.append((
            "sw_simd_avx2",
            ROOT / "V3/src/sw_simd_avx2.cpp",
            ["-mavx2"]
        ))

    for name, source, flags in engines:

        executable = BUILD / name

        if (
            executable.exists()
            and executable.stat().st_mtime
                >= source.stat().st_mtime
        ):
            continue

        subprocess.run([
            "g++", "-O3", "-std=c++17",
            *flags,
            str(source),
            "-o", str(executable)
        ], check=True, timeout=120)


def parse_fasta(text, matrix):

    records = list(
        SeqIO.parse(StringIO(text), "fasta")
    )

    if not records:
        raise ValueError("No valid FASTA records")

    if matrix == "DNA":
        alphabet = set("ACGT")
    else:
        alphabet = set(
            substitution_matrices.load(matrix).alphabet
        )

    for record in records:

        sequence = str(record.seq).upper()

        if not sequence:
            raise ValueError("Empty sequence")

        if len(sequence) > MAX_LENGTH:
            raise ValueError(
                "Maximum sequence length is 5000"
            )

        if set(sequence) - alphabet:
            raise ValueError(
                f"Invalid residues in {record.id}"
            )

        record.seq = record.seq.upper()

    return records


def search(query_text, database_text,
           matrix="BLOSUM62",
           mode="Performance",
           gap_open=11,
           gap_extend=1,
           top_k=5):

    start = time.perf_counter()

    if matrix not in ["DNA", "BLOSUM62", "PAM250"]:
        raise ValueError("Unsupported scoring matrix")

    if not 1 <= gap_extend <= gap_open <= 100:
        raise ValueError("Invalid gap penalties")

    if not 1 <= top_k <= 20:
        raise ValueError("Top K must be between 1 and 20")

    queries = parse_fasta(query_text, matrix)
    targets = parse_fasta(database_text, matrix)

    if len(queries) != 1:
        raise ValueError("Provide exactly one query")

    if len(targets) > MAX_TARGETS:
        raise ValueError("Database exceeds target limit")

    query = str(queries[0].seq)

    cells = len(query) * sum(
        len(r.seq) for r in targets
    )

    if cells > MAX_CELLS:
        raise ValueError(
            "Workload exceeds demo computation limit"
        )

    compile_engines()

    matrix_path = (
        "DNA" if matrix == "DNA"
        else str(MATRICES / f"{matrix}.txt")
    )

    cpu_info = Path("/proc/cpuinfo").read_text()

    simd_available = (
        "avx2" in cpu_info.split()
        and (BUILD / "sw_simd_avx2").exists()
        and matrix != "DNA"
    )

    predictions = []
    warning = None

    with tempfile.TemporaryDirectory() as tmp:

        qp = Path(tmp) / "query.fasta"
        dp = Path(tmp) / "database.fasta"

        SeqIO.write(queries, qp, "fasta")
        SeqIO.write(targets, dp, "fasta")

        use_ml = (
            mode == "Intelligent"
            and matrix == "BLOSUM62"
            and gap_open == 11
            and gap_extend == 1
        )

        if use_ml:

            sys.path.insert(
                0, str(ROOT / "V4/scripts")
            )

            from intelligent_scheduler import (
                BioAlignScheduler
            )

            scheduler = BioAlignScheduler(
                ROOT / "V4/models/best_scheduler.joblib",
                ROOT / "V4/models/model_metadata.json",
                BUILD,
                MATRICES / "BLOSUM62.txt"
            )

            result = scheduler.search(qp, dp)

            scores = result["scores"]
            backend = result["backend"]
            compute_time = result["compute_seconds"]
            predictions = result["predictions"]

            warning = (
                "Experimental ML scheduler. "
                "Runtime predictions are calibrated "
                "for the original Colab hardware."
            )

        else:

            if mode == "Intelligent":
                warning = (
                    "ML model supports BLOSUM62 with "
                    "gap penalties 11/1 only. "
                    "Using CPU execution instead."
                )

            backend = "Scalar_CPU"

            if (
                mode in ["Performance", "SIMD"]
                and simd_available
            ):
                backend = "AVX2_SIMD"

            elif mode == "OpenMP":
                backend = "OpenMP_CPU"

            elif mode == "SIMD":
                warning = (
                    "SIMD unavailable for this configuration. "
                    "Using scalar CPU."
                )

            if backend == "AVX2_SIMD":

                command = [
                    str(BUILD / "sw_simd_avx2"),
                    str(qp), str(dp),
                    matrix_path,
                    str(gap_open),
                    str(gap_extend)
                ]

            else:

                threads = (
                    min(2, len(os.sched_getaffinity(0)))
                    if backend == "OpenMP_CPU"
                    else 1
                )

                command = [
                    str(BUILD / "sw_openmp"),
                    str(qp), str(dp),
                    matrix_path,
                    str(gap_open),
                    str(gap_extend),
                    str(threads),
                    "dynamic" if threads > 1 else "static"
                ]

            output = subprocess.check_output(
                command, text=True, timeout=60
            )

            scores = []
            metrics = {}

            for line in output.splitlines():

                parts = line.split(",")

                if parts[0] == "SCORE":
                    scores.append(int(parts[2]))
                else:
                    metrics[parts[0]] = float(parts[1])

            compute_time = metrics["TIME"]

        if len(scores) != len(targets):
            raise RuntimeError("Incomplete search results")

        order = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        hits = []

        for rank, index in enumerate(order, 1):

            target = targets[index]

            output = subprocess.check_output([
                str(BUILD / "sw_traceback_compact"),
                query,
                str(target.seq),
                matrix_path,
                str(gap_open),
                str(gap_extend)
            ], text=True, timeout=30)

            fields = dict(
                line.split(": ", 1)
                for line in output.splitlines()
                if ": " in line
            )

            if int(fields["Score"]) != scores[index]:
                raise RuntimeError(
                    "Score and traceback mismatch"
                )

            hits.append({
                "rank": rank,
                "target": target.id,
                "score": scores[index],
                "identity": float(fields["Identity"]),
                "query_coverage":
                    float(fields["Query coverage"]),
                "target_coverage":
                    float(fields["Target coverage"]),
                "matches": int(fields["Matches"]),
                "mismatches": int(fields["Mismatches"]),
                "gaps": int(fields["Gaps"]),
                "alignment": output
            })

    return {
        "backend": backend,
        "matrix": matrix,
        "database_size": len(targets),
        "query_length": len(query),
        "dp_cells": cells,
        "compute_seconds": compute_time,
        "total_seconds": time.perf_counter() - start,
        "predictions": predictions,
        "warning": warning,
        "hits": hits
    }
