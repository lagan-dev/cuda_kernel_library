#include <cuda_runtime.h>

#define MAX_THREADS 1024
#define WARP_SIZE 32
#define MAX_WARPS (MAX_THREADS / WARP_SIZE)

template <typename T> __device__ T warpReduce(T val, unsigned int mask = 0xffffffff) {
  val += __shfl_down_sync(mask, val, 16);
  val += __shfl_down_sync(mask, val, 8);
  val += __shfl_down_sync(mask, val, 4);
  val += __shfl_down_sync(mask, val, 2);
  val += __shfl_down_sync(mask, val, 1);

  return val;
}

template <typename T>
__global__ void reduce_kernel(T *g_out, const T *g_in, int64_t n) {
  auto tid = threadIdx.x;
  auto idx = blockDim.x * blockIdx.x + threadIdx.x;
  auto gridSize = blockDim.x * gridDim.x;
  auto numWarps = blockDim.x / WARP_SIZE;

  T sum = static_cast<T>(0);
  while (idx < n) {
    sum += g_in[idx];
    idx += gridSize;
  }

  // Use warpReduce to get the sum per warp
  sum = warpReduce(sum);

  __shared__ T warpSums[MAX_WARPS];

  // Calc lane and warpId
  auto lane = tid % WARP_SIZE;
  auto warpId = tid / WARP_SIZE;

  if (lane == 0) {
    warpSums[warpId] = sum;
  }
  __syncthreads();

  if (warpId == 0) {
    sum = (tid < numWarps) ? warpSums[tid] : static_cast<T>(0);

    sum = warpReduce(sum);

    if (tid == 0) {
      atomicAdd(g_out, sum);
    }
  }
}

namespace ckl {

template <typename T>
void reduce(T *out, const T *in, int64_t n) {
  constexpr int blockSize = 256;

  int numSMs, numBlocksPerSM;
  cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSM,
                                                reduce_kernel<T>, blockSize, 0);

  auto numBlocks = numSMs * numBlocksPerSM;

  cudaMemset(out, static_cast<T>(0), sizeof(T));

  // Call kernel
  reduce_kernel<<<numBlocks, blockSize>>>(out, in, n);
}

template void reduce<int>(int *, const int *, int64_t);

} // namespace ckl
