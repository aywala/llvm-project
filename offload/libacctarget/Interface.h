//===-------- Interface.h ----------------------------------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBACCTARGET_INTERFACE_H_
#define _LIBACCTARGET_INTERFACE_H_

#include <cstdint>

#define EXTERN extern "C"

EXTERN void __tgt_acc_rtl_init();

EXTERN void __tgt_acc_rtl_deinit();

struct __tgt_bin_desc;

/// Register the device images in \p Desc.
EXTERN void __tgt_acc_register_lib(__tgt_bin_desc *Desc);

/// Unregister the device images in \p Desc.
EXTERN void __tgt_acc_unregister_lib(__tgt_bin_desc *Desc);

/// Compiler ABI v0. Field order and widths follow OpenACCRuntimeKernelArgs.def.
/// This layout differs from the OpenMP KernelArgsTy used by the shared code.
struct AccKernelArgs {
  uint32_t Version;
  uint32_t ArgNum;
  void **ArgBasePtrs;
  void **ArgPtrs;
  int64_t *ArgSizes;
  int64_t *ArgTypes;
  char **ArgNames;
  void **ArgMappers;
  void **ArgDescs;
  int64_t Tripcount;
  int64_t NumGangs[3];
  int64_t NumWorkers;
  int64_t VectorLength;
  int64_t SmemSize;
};

EXTERN void __tgt_acc_data_begin(void *Ident, int64_t Flags, int64_t DeviceType,
                                 uint32_t ArgNum, void **ArgBasePtrs,
                                 void **ArgPtrs, int64_t *ArgSizes,
                                 int64_t *ArgTypes, char **ArgNames,
                                 void **ArgMappers, void **ArgDescs,
                                 int64_t Async);

EXTERN int32_t __tgt_acc_kernel(void *Ident, void *Kernel, int64_t Flags,
                                int64_t DeviceType, AccKernelArgs *Args,
                                int64_t Async, const char *KernelName,
                                void *BinDesc);

EXTERN void __tgt_acc_data_end(void *Ident, int64_t Flags, int64_t DeviceType,
                               uint32_t ArgNum, void **ArgBasePtrs,
                               void **ArgPtrs, int64_t *ArgSizes,
                               int64_t *ArgTypes, char **ArgNames,
                               void **ArgMappers, void **ArgDescs,
                               int64_t Async);

#endif // _LIBACCTARGET_INTERFACE_H_
