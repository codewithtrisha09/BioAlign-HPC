
import subprocess
from adaptive_batch import adaptive_gpu_search


def get_free_gpu_memory_mib():

    output = subprocess.check_output([
        "nvidia-smi",
        "--id=0",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits"
    ], text=True, timeout=10)

    return int(output.strip())


def automatic_gpu_search(
    executable,
    query_path,
    database_path,
    matrix_path,
    memory_fraction=0.20,
    workspace_cap_mib=256,
    block_size=32,
    max_batch_size=4096,
    gap_open=11,
    gap_extend=1
):
    if not 0 < memory_fraction <= 0.5:
        raise ValueError("Invalid memory fraction")

    if workspace_cap_mib <= 0:
        raise ValueError("Invalid workspace cap")

    free_memory = get_free_gpu_memory_mib()

    budget = min(
        workspace_cap_mib,
        int(free_memory * memory_fraction)
    )

    if budget < 1:
        raise MemoryError("Insufficient GPU memory")

    result = adaptive_gpu_search(
        executable=executable,
        query_path=query_path,
        database_path=database_path,
        matrix_path=matrix_path,
        gap_open=gap_open,
        gap_extend=gap_extend,
        block_size=block_size,
        max_workspace_mib=budget,
        max_batch_size=max_batch_size
    )

    result["available_gpu_mib"] = free_memory
    result["selected_budget_mib"] = budget

    return result
