#include "cuda_ops.h"
#include "reference_ops.h"
#include "test_utils.h"
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

template <typename T> bool reduce_test(int64_t n) {
  auto size = n * sizeof(T);
  auto out_size = 1 * sizeof(T);

  std::vector<T> host_in(n);
  std::vector<T> host_out_cuda(1);
  std::vector<T> host_out_cpu(1);

  InitializeData(host_in, n);

  T *dev_in;
  T *dev_out;

  CUDA_CHECK(cudaMalloc(&dev_in, size));
  CUDA_CHECK(cudaMalloc(&dev_out, out_size));

  CUDA_CHECK(cudaMemcpy(dev_in, host_in.data(), size,
                        cudaMemcpyKind::cudaMemcpyHostToDevice));

  // Call GPU impl
  ckl::reduce(dev_out, dev_in, n);
  cudaDeviceSynchronize();

  // Copy the result to host
  CUDA_CHECK(cudaMemcpy(host_out_cuda.data(), dev_out, out_size,
                        cudaMemcpyKind::cudaMemcpyDeviceToHost));

  // Call CPU impl
  reduce_cpu(host_out_cpu.data(), host_in.data(), n);

  // Verify results
  auto mismatch = VerifyResults(host_out_cpu.data(), host_out_cuda.data(), 1);

  if (mismatch > 0) {
    std::cout << "Verification failed!! Total Mismatches: " << mismatch
              << std::endl;
  }

  // Free cuda memory
  CUDA_CHECK(cudaFree(dev_out));
  CUDA_CHECK(cudaFree(dev_in));

  return (mismatch == 0);
}

TEST(REDUCE, test_1) {
  int n = 1000;

  EXPECT_TRUE(reduce_test<int>(n));
}

TEST(REDUCE, test_2) {
  int n = 10000;

  EXPECT_TRUE(reduce_test<int>(n));
}

TEST(REDUCE, test_3) {
  int n = 1000000;

  EXPECT_TRUE(reduce_test<int>(n));
}
