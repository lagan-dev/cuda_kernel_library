// This file constains the signature for all the supported operators
#ifndef CUDA_OPS_H
#define CUDA_OPS_H

#include <cstdint>

namespace ckl {

template <typename T> void add(T *out, const T *in1, const T *in2, int64_t n);

template <typename T> void reduce(T *out, const T *in, int64_t n);

} // namespace ckl

#endif // CUDA_OPS_H