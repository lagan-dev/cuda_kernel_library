#include <cuda_runtime.h>

template <typename T>
__global__ void add_kernel(T *g_out, const T *g_in1, const T *g_in2,
                           int64_t n) {
  auto idx = blockDim.x * blockIdx.x + threadIdx.x;
  auto gridSize = blockDim.x * gridDim.x;

  while (idx < n) {
    g_out[idx] = g_in1[idx] + g_in2[idx];
    idx += gridSize;
  }
}

namespace ckl {
template <typename T> void add(T *out, const T *in1, const T *in2, int64_t n) {
  constexpr int blockSize = 256;

  int numSMs, numBlocksPerSM;
  cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSM, add_kernel<T>,
                                                blockSize, 0);

  auto numBlocks = numSMs * numBlocksPerSM;

  // Call kernel
  add_kernel<<<numBlocks, blockSize>>>(out, in1, in2, n);
}

template void add<int>(int *, int const *, int const *, int64_t);

} // namespace ckl
