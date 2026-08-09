#include "test_utils.h"
#include <cstdint>
#include <random>

std::mt19937 rng(42);

template <typename T>
void InitializeData(std::vector<T> &input, int64_t n) {
  if constexpr (std::is_integral_v<T>) {
    std::uniform_int_distribution<T> dis(-10, 10);
    for (auto &val : input) {
      val = dis(rng);
    }
  } else {
    std::uniform_real_distribution<T> dis(-10.0, 10.0);
    for (auto &val : input) {
      val = dis(rng);
    }
  }
}

template <typename T>
int64_t VerifyResults(const T *cpu, const T *gpu, int64_t n) {
  int64_t errors = 0;
  float tol = 1e-5;
  for (int64_t i = 0; i < n; i++) {
    auto diff = std::abs(cpu[i] - gpu[i]);
    if (diff > tol) {
      ++errors;

      if (errors < 10) {
        std::cout << "idx: " << i << " cpu: " << cpu[i] << " gpu: " << gpu[i] << "\n";
      }
    }
  }

  return errors;
}

template void InitializeData<int>(std::vector<int>&, int64_t);
template int64_t VerifyResults<int>(int const*, int const*, int64_t);