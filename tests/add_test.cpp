#include "cuda_ops.h"
#include "reference_ops.h"
#include "test_utils.h"
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

template <typename T> bool add_test(int64_t n) {
  auto size = n * sizeof(T);

  std::vector<T> host_in1(n);
  std::vector<T> host_in2(n);
  std::vector<T> host_out_cuda(n);
  std::vector<T> host_out_cpu(n);

  InitializeData(host_in1, n);
  InitializeData(host_in2, n);

  T *dev_in1;
  T *dev_in2;
  T *dev_out;

  CUDA_CHECK(cudaMalloc(&dev_in1, size));
  CUDA_CHECK(cudaMalloc(&dev_in2, size));
  CUDA_CHECK(cudaMalloc(&dev_out, size));

  CUDA_CHECK(cudaMemcpy(dev_in1, host_in1.data(), size,
                        cudaMemcpyKind::cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dev_in2, host_in2.data(), size,
                        cudaMemcpyKind::cudaMemcpyHostToDevice));

  // Call GPU impl
  ckl::add(dev_out, dev_in1, dev_in2, n);
  cudaDeviceSynchronize();

  // Copy the result to host
  CUDA_CHECK(cudaMemcpy(host_out_cuda.data(), dev_out, size,
                        cudaMemcpyKind::cudaMemcpyDeviceToHost));

  // Call CPU impl
  add_cpu(host_out_cpu.data(), host_in1.data(), host_in2.data(), n);

  // Verify results
  auto mismatch = VerifyResults(host_out_cpu.data(), host_out_cuda.data(), n);

  if (mismatch > 0) {
    std::cout << "Verification failed!! Total Mismatches: " << mismatch
              << std::endl;
  }

  // Free cuda memory
  CUDA_CHECK(cudaFree(dev_out));
  CUDA_CHECK(cudaFree(dev_in1));
  CUDA_CHECK(cudaFree(dev_in2));

  return (mismatch == 0);
}

TEST(ADD, test_1) {
  int n = 1000;

  EXPECT_TRUE(add_test<int>(n));
}

TEST(ADD, test_2) {
  auto n = 10000000;

  EXPECT_TRUE(add_test<int>(n));
}