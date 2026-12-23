//===- ACCNativeDevice.h - OpenACC AMDGPU device compilation ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_OPENACC_ACCNATIVEDEVICE_H
#define FORTRAN_OPTIMIZER_OPENACC_ACCNATIVEDEVICE_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace mlir {
class DialectRegistry;
class ModuleOp;
} // namespace mlir

namespace llvm {
class Module;
}

namespace fir::acc {
/// Populate both frontend and pass dependencies before running the device
/// pipeline. The LLVM and builtin dialect translators come from Flang.
void registerNativeDevice(mlir::DialectRegistry &);

/// Compile outlined GPU kernels together, preserving their original definitions
/// for host-side launch lowering. Callers must remove them after resolving
/// launches and before translating the host module.
mlir::LogicalResult compileNativeDevice(mlir::ModuleOp, llvm::StringRef arch,
                                        llvm::StringRef tempPrefix);

/// Convert the packaged device image on the MLIR module to a registered
/// OpenACC binary descriptor in the translated host module.
llvm::Error embedNativeImages(mlir::ModuleOp, llvm::Module &);
} // namespace fir::acc
#endif
