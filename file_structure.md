cuda_kernel_library/
├── CMakeLists.txt
├── README.md
│
├── include/
│ └── ckl/
│ ├── common.cuh # shared macros, CUDA error-checking wrapper
│ ├── vector_add.cuh
│ ├── reduction.cuh
│ ├── gemm.cuh
│ ├── softmax.cuh
│ ├── layernorm.cuh
│ └── attention.cuh # stretch stage
│
├── src/
│ ├── vector_add.cu
│ ├── reduction.cu
│ ├── gemm_naive.cu
│ ├── gemm_tiled.cu
│ ├── softmax.cu
│ ├── layernorm.cu
│ └── attention.cu # stretch stage
│
├── reference/ # CPU reference implementations for correctness checks
│ ├── reference_ops.h
│ └── reference_ops.cpp
│
├── tests/
│ ├── test_vector_add.cpp
│ ├── test_reduction.cpp
│ ├── test_gemm.cpp
│ ├── test_softmax.cpp
│ └── test_layernorm.cpp
│
├── benchmarks/
│ ├── bench_common.h # shared timing harness (steady_clock, median aggregation)
│ ├── bench_gemm.cu
│ ├── bench_softmax.cu
│ ├── bench_layernorm.cu
│ └── results/ # CSV output lands here, gitignored except a sample
│
└── scripts/
└── run_all_benchmarks.sh # runs every bench*\*, collects CSVs, maybe plots
