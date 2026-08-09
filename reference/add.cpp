#include <cstdint>

template <typename T>
void add_cpu(T *out, const T *in1, const T *in2, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    out[i] = in1[i] + in2[i];
  }
}

template void add_cpu<int>(int*, int const*, int const*, int64_t);