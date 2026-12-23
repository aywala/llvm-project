// RUN: %clangxx %flags %flags_clang -std=c++17 %s -lacctarget -o %t
// RUN: %t 2>&1 | %fcheck-generic
// REQUIRES: libacctarget

#include "../../libacctarget/Interface.h"
#include <cstddef>
#include <cstdio>

// Check every field offset and width against the MLIR lowering contract.
using Int32 = int32_t;
using Int64 = int64_t;
using Ptr = void *;
using Int64x3 = int64_t[3];
struct CompilerArgs {
#define ACC_KERNEL_ARG_FIELD(Name, Type) Type Name;
#include "../../../mlir/include/mlir/Dialect/OpenACC/OpenACCRuntimeKernelArgs.def"
};

static_assert(sizeof(CompilerArgs) == sizeof(AccKernelArgs));
static_assert(alignof(CompilerArgs) == alignof(AccKernelArgs));
#define ACC_KERNEL_ARG_FIELD(Name, Type)                                       \
  static_assert(offsetof(AccKernelArgs, Name) ==                               \
                offsetof(CompilerArgs, Name));                                 \
  static_assert(sizeof(AccKernelArgs::Name) == sizeof(Type));
#include "../../../mlir/include/mlir/Dialect/OpenACC/OpenACCRuntimeKernelArgs.def"

int main() {
  // No implicit data region is active. No kernel or host fallback may run.
  // CHECK: OpenACC kernel: invalid or unsupported launch arguments
  if (__tgt_acc_kernel(nullptr, nullptr, 0, 0, nullptr, -1, nullptr, nullptr) !=
      1)
    return 1;
  // CHECK: PASS
  std::puts("PASS");
}
