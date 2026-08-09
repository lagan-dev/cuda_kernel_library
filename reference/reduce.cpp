#include <cstdint>

template <typename T>
void reduce_cpu(T *out, const T *in, int64_t n) {
    out[0] = 0;
  for (int64_t i = 0; i < n; ++i) {
    out[0] += in[i];
  }
}

template void reduce_cpu<int>(int*, int const*, int64_t);