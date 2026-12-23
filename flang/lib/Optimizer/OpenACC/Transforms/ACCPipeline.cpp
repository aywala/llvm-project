//===- ACCPipeline.cpp - OpenACC flang pass pipelines ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/OpenACC/ACCNativeDevice.h"
#include "flang/Optimizer/OpenACC/Passes.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/OpenACCToLLVM/ACCToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"

namespace fir::acc {
namespace {
/// Keep gpu.func symbols available until OpenACCToLLVM resolves their host
/// entry points. Only the extracted copy goes through GPU-to-ROCDL. In
/// particular, the generic GPU runtime launch lowering must never see the
/// host's acc.kernel_environment.
class NativeOffloadPass
    : public mlir::PassWrapper<NativeOffloadPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NativeOffloadPass)

  NativeOffloadPass(llvm::StringRef arch, llvm::StringRef tempPrefix)
      : arch(arch), tempPrefix(tempPrefix) {}
  llvm::StringRef getArgument() const override { return "acc-native-offload"; }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registerNativeDevice(registry);
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    if (mlir::failed(compileNativeDevice(module, arch, tempPrefix)))
      return signalPassFailure();

    // Retain the host HLFIR and convert only ACC operations. This avoids
    // converting the Fortran function signatures with a generic LLVM ABI.
    auto &support = getAnalysis<mlir::acc::OpenACCSupport>();
    mlir::SymbolTable symbols(module);
    mlir::LLVMTypeConverter converter(&getContext());
    // The surrounding FIR pipeline still uses index. Let the launch pattern
    // cast its geometry to the runtime's i64 fields at the call site.
    converter.addConversion([](mlir::IndexType t) -> mlir::Type { return t; });
    mlir::RewritePatternSet patterns(&getContext());
    mlir::populateACCKernelLaunchPatterns(
        converter, patterns, support, module.getBodyRegion(), symbols);
    mlir::populateACCDataClauseOpPatterns(
        converter, patterns, support, module.getBodyRegion(), symbols);
    mlir::ConversionTarget target(getContext());
    target.addLegalDialect<mlir::LLVM::LLVMDialect, mlir::arith::ArithDialect>();
    target.addIllegalDialect<mlir::acc::OpenACCDialect>();
    if (mlir::failed(mlir::applyPartialConversion(
            module, target, std::move(patterns))))
      return signalPassFailure();
    for (auto gpuModule : llvm::make_early_inc_range(
             module.getOps<mlir::gpu::GPUModuleOp>()))
      gpuModule.erase();
    module->removeAttr(mlir::gpu::GPUDialect::getContainerModuleAttrName());
  }

private:
  std::string arch;
  std::string tempPrefix;
};
} // namespace

void populateHLFIROpenACCPassPipeline(mlir::PassManager &pm,
                                      llvm::StringRef arch,
                                      llvm::StringRef tempPrefix) {
  ACCInitializeFIRAnalysesOptions opts;
  opts.addFIRAliasAnalysis = false;
  pm.addPass(createACCInitializeFIRAnalyses(opts));
  if (!arch.empty()) {
    populateNativeGPU(pm);
    pm.addPass(std::make_unique<NativeOffloadPass>(arch, tempPrefix));
  }
  // Diagnose every directive which the selected pipeline did not consume.
  pm.addPass(createACCEmitNYIFlang());
}

} // namespace fir::acc
