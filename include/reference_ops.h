#ifndef REF_OPS_H
#define REF_OPS_H

#include <cstdint>

template <typename T>
void add_cpu(T *out, const T *in1, const T *in2, int64_t n);

template <typename T>
void reduce_cpu(T *out, const T *in, int64_t n);

#endif // REF_OPS_H
