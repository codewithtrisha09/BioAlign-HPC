
from pathlib import Path
import subprocess
import tempfile
import time

from Bio import SeqIO


def adaptive_gpu_search(
    executable,
    query_path,
    database_path,
    matrix_path,
    gap_open=11,
    gap_extend=1,
    block_size=32,
    max_workspace_mib=4,
    max_batch_size=512
):
    if max_workspace_mib <= 0 or max_batch_size <= 0:
        raise ValueError("Invalid batch limits")

    start = time.perf_counter()

    records = list(
        SeqIO.parse(database_path, "fasta")
    )

    if not records:
        raise ValueError("Empty database")

    if any(len(r.seq) == 0 for r in records):
        raise ValueError("Empty target sequence")

    query = SeqIO.read(query_path, "fasta")

    indexed_records = sorted(
        enumerate(records),
        key=lambda item: len(item[1].seq)
    )

    memory_budget = int(
        max_workspace_mib * 1024**2
    )

    batches = []
    current = []

    for index, record in indexed_records:

        length = len(record.seq)

        required_bytes = (
            (len(current) + 1)
            * 3
            * (length + 1)
            * 4
        )

        if current and (
            required_bytes > memory_budget
            or len(current) >= max_batch_size
        ):
            batches.append(current)
            current = []

        single_bytes = 3 * (length + 1) * 4

        if single_bytes > memory_budget:
            raise MemoryError(
                "Single sequence exceeds workspace budget"
            )

        current.append((index, record))

    if current:
        batches.append(current)

    final_scores = [None] * len(records)

    kernel_time = 0
    peak_workspace = 0
    total_cells = 0
    batch_details = []

    with tempfile.TemporaryDirectory() as tmp:

        for batch_id, batch in enumerate(batches):

            batch_path = (
                Path(tmp) / f"batch_{batch_id}.fasta"
            )

            SeqIO.write(
                [record for _, record in batch],
                batch_path,
                "fasta"
            )

            output = subprocess.check_output([
                str(executable),
                str(query_path),
                str(batch_path),
                str(matrix_path),
                str(gap_open),
                str(gap_extend),
                str(block_size)
            ], text=True, timeout=60)

            metrics = {}
            scores = []

            for line in output.splitlines():

                parts = line.split(",")

                if parts[0] == "SCORE":
                    scores.append(int(parts[2]))
                else:
                    metrics[parts[0]] = float(parts[1])

            if len(scores) != len(batch):
                raise RuntimeError("Missing alignment scores")

            for (original_index, _), score in zip(
                batch, scores
            ):
                final_scores[original_index] = score

            kernel_time += metrics["TIME"]

            peak_workspace = max(
                peak_workspace,
                metrics["WORKSPACE_BYTES"]
            )

            total_cells += metrics["CELLS"]

            batch_details.append({
                "batch": batch_id,
                "sequences": len(batch),
                "max_length": max(
                    len(record.seq)
                    for _, record in batch
                ),
                "workspace_mib":
                    metrics["WORKSPACE_BYTES"] / 1024**2,
                "kernel_seconds": metrics["TIME"]
            })

    if any(score is None for score in final_scores):
        raise RuntimeError("Incomplete search")

    elapsed = time.perf_counter() - start

    return {
        "scores": final_scores,
        "batches": len(batches),
        "kernel_seconds": kernel_time,
        "end_to_end_seconds": elapsed,
        "peak_workspace_mib":
            peak_workspace / 1024**2,
        "gcups":
            total_cells / (kernel_time * 1e9)
            if kernel_time > 0 else 0,
        "batch_details": batch_details
    }
