# BioAlign-HPC
https://bioalign-hpc.streamlit.app

### Intelligent High-Performance Biological Sequence Alignment

**Developed by Trisha Shetty**

BioAlign-HPC is a heterogeneous computing framework for
DNA and protein sequence alignment, combining CPU and GPU
optimization, machine learning and interactive visualization.

## Key Features

- Smith-Waterman with Gotoh affine gap penalties
- DNA and protein sequence alignment
- BLOSUM62 and PAM250 scoring matrices
- Full sequence traceback
- Sequence identity and coverage metrics
- OpenMP parallel database search
- AVX2 SIMD acceleration
- CUDA GPU acceleration
- Coalesced GPU memory access
- Length-aware workload scheduling
- CUDA block-size tuning
- Adaptive GPU memory budgeting
- Compact traceback representation
- ML-based runtime prediction
- Hardware-aware backend selection
- Streamlit application
- FastAPI REST API

## Experimental Results

| Metric | Measured Result |
|---|---:|
| Peak GPU speedup vs V2 | 1.71x |
| Peak GPU speedup vs scalar CPU | 5.64x |
| Peak GPU throughput | 1.5389 GCUPS |
| Peak AVX2 SIMD speedup | 2.33x |
| Traceback RSS reduction | 92.48% |
| GPU DP workspace reduction | 82.55% |
| Core reference comparisons | 2048/2048 |
| Compact traceback tests | 900/900 |

Peak results may correspond to different workloads.

## Performance Visualizations

### GPU Optimization

![GPU](V3/results/graphs/final_gpu_optimization.png)

### SIMD Acceleration

![SIMD](V3/results/graphs/final_simd_comparison.png)

### Computational Throughput

![Throughput](V3/results/graphs/final_gcups.png)

### Memory-Efficient Traceback

![Memory](V3/results/graphs/final_traceback_memory.png)

### Adaptive GPU Batching

![Batching](V3/results/graphs/final_adaptive_batching.png)

## Machine Learning Scheduler

Four regression models were evaluated using grouped
cross-validation and scheduling regret.

- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting

| Metric | Result |
|---|---:|
| Selected model | Linear_Regression |
| Independent workloads | 8 |
| Backend selection accuracy | 50.00% |
| Mean scheduling regret | 14.96% |
| Mean inference overhead | 15.04 ms |
| Speedup vs static SIMD | 0.999x |
| Estimated speedup including overhead | 0.955x |

![Scheduler](V4/results/graphs/final_scheduler_comparison.png)

The experimental ML scheduler did not outperform static
SIMD on independent workloads. Performance mode is
therefore the default application setting.

## Project Evolution

| Version | Contribution |
|---|---|
| V1 | Parallel computing mini-project |
| V2 | Advanced biological alignment |
| V3 | CPU/GPU and memory optimization |
| V4 | ML-based adaptive scheduling |
| V5 | Interactive application and REST API |

## Technology Stack

C++, CUDA, OpenMP, AVX2 SIMD, Python, Scikit-learn,
Biopython, Parasail, Streamlit, FastAPI and Plotly.

## Installation

    git clone https://github.com/codewithtrisha09/BioAlign-HPC.git
    cd BioAlign-HPC
    pip install -r requirements.txt

## Run Streamlit

    streamlit run V5/app.py

The application automatically compiles its CPU engines
on supported Linux environments with g++ installed.

## Run FastAPI

    uvicorn api:app --app-dir V5 --port 8000

API documentation: http://localhost:8000/docs

## CUDA Experiments

    CUDA_ARCH=sm_75 bash build.sh

Adjust the CUDA architecture for your available GPU.

## Experimental Environment

Google Colab, NVIDIA Tesla T4 GPU and Intel Xeon CPU.

## Limitations

- Single-GPU validation only.
- ML predictions are hardware-specific.
- Traceback is limited to 5000 residues.
- GPU workspace reduction excludes other allocations.
- Smaller batches increase execution overhead.
- GPU kernel and wall-time measurements differ.
- Public demonstration uses bounded workloads.
- Not clinically validated.

## 🚀 Live Demo

[![Streamlit App](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://bioalign-hpc.streamlit.app)

**[Launch BioAlign-HPC](https://bioalign-hpc.streamlit.app)**

Try biological sequence alignment, interactive performance dashboards and ML-based backend selection directly in your browser.

> The hosted demo uses CPU execution. CUDA acceleration is available through the source implementation. The app may take a moment to wake up after inactivity.

## Acknowledgements

Biological sequence data from UniProt.
Reference validation using Parasail and Biopython.

## Author

**Trisha Shetty**

GitHub: https://github.com/codewithtrisha09
