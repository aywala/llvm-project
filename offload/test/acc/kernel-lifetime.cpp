// RUN: %libacctarget-image && %clangxx %flags %flags_clang -std=c++17 %s %t.image.o -lacctarget -o %t
// RUN: env ACC_NATIVE_TRACE=1 %t 2>&1 | %fcheck-generic
// REQUIRES: libacctarget, amdgpu

// A failed kernel call must release the implicit data region. The next
// independent loop on the same thread must be able to map the same array.
// CHECK: ACC_NATIVE H2D bytes=12
// CHECK: OpenACC kernel: invalid or unsupported launch arguments
// CHECK: ACC_NATIVE H2D bytes=12
// CHECK: PASS

#include "../../libacctarget/Interface.h"
#include <cstdio>
int main() {
  int32_t a[] = {1, 3, 5};
  void *device = nullptr, *host = a;
  int64_t size = sizeof(a), flags = 65, exitFlags = 1;
  auto enter = [&] {
    __tgt_acc_data_begin(nullptr, 1, 0, 1, &device, &host, &size, &flags,
                         nullptr, nullptr, nullptr, -1);
  };
  enter();
  AccKernelArgs invalid{};
  if (!device || __tgt_acc_kernel(nullptr, nullptr, 0, 0, &invalid, -1, nullptr,
                                  nullptr) != 1)
    return 1;
  device = nullptr;
  enter();
  if (!device)
    return 2;
  __tgt_acc_data_end(nullptr, 1, 0, 1, nullptr, &host, &size, &exitFlags,
                     nullptr, nullptr, nullptr, -1);
  std::puts("PASS");
}
