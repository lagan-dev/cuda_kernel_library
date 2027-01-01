#ifndef TEST_UTILS_H
#define TEST_UTILS_H

#include <cuda_runtime.h>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at "         \
                << __FILE__ << ":" << __LINE__ << "\n";                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

template <typename T>
void InitializeData(std::vector<T> &input, int64_t n,
                    std::string format = "random");

template <typename T>
int64_t VerifyResults(const T *cpu, const T *gpu, int64_t n);

#endif // TEST_UTILS_H
