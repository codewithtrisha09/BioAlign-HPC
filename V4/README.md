# BioAlign-HPC V4

## Machine Learning-Based Adaptive Execution Scheduler

V4 extends BioAlign-HPC with a learned runtime
prediction and hardware-aware execution layer.

### Features

- Runtime prediction using supervised regression
- Linear Regression, Decision Tree, Random Forest
  and Gradient Boosting comparison
- Workload-grouped cross-validation
- Scheduling regret-based model selection
- Automatic hardware detection
- CPU and GPU backend selection
- GPU workspace feasibility checks
- CPU fallback and execution failure recovery
- Independent workload evaluation

### Results

| Metric | Result |
|---|---:|
| Selected model | Linear_Regression |
| Initial independent workload configurations | 24 |
| Initial aggregated training dataset rows | 96 |
| Additional evaluation workloads | 8 |
| Independent selection accuracy | 50.00% |
| Mean scheduling regret | 14.96% |
| Speedup vs always SIMD, excluding scheduling | 0.999x |
| Estimated speedup including scheduling | 0.955x |
| Mean inference overhead | 15.043 ms |
| Alignment correctness | True |

### Limitations

- Training data was collected on one Colab hardware
  configuration.
- AVX2 SIMD dominated the initial sampled workloads.
- ML scheduling is not guaranteed to outperform
  static SIMD selection.
- Larger independent workloads include extrapolation
  beyond the original training distribution.
- GPU workspace checks do not guarantee total
  device memory availability.
- The scheduler currently uses BLOSUM62 with
  gap opening 11 and extension 1.
- The runtime model requires recalibration for
  different hardware and execution protocols.

### Visualizations

![Model Comparison](results/graphs/model_comparison.png)

![Scheduler Evaluation](results/graphs/final_scheduler_comparison.png)

![Independent Predictions](results/graphs/independent_predictions.png)
