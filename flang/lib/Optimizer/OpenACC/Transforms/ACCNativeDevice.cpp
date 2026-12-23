//===- ACCNativeDevice.cpp - OpenACC AMDGPU device compilation ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/OpenACC/ACCNativeDevice.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/ROCDL/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVM/ROCDL/Utils.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include <cstdlib>

using namespace mlir;

namespace {
constexpr llvm::StringLiteral imagesAttr = "fir.acc_native_images";

/// The device part of GPUToROCDLPipeline. Host-side launches and mappings
/// must be left to OpenACCToLLVM, never converted to GPU runtime calls.
void buildDevicePipeline(OpPassManager &pm, StringRef arch) {
  pm.addPass(createSCFToControlFlowPass());
  GpuROCDLAttachTargetOptions target;
  target.arch = arch.str();
  target.abiVersion = "600";
  target.optLevel = 2;
  pm.addPass(createGpuROCDLAttachTarget(target));
  pm.addPass(createArithToLLVMConversionPass());
  ConvertIndexToLLVMPassOptions index;
  index.indexBitwidth = 64;
  pm.addPass(createConvertIndexToLLVMPass(index));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  ConvertGpuOpsToROCDLOpsOptions rocdl;
  rocdl.arch = arch.str();
  rocdl.indexBitwidth = 64;
  rocdl.useBarePtrCallConv = true;
  pm.addNestedPass<gpu::GPUModuleOp>(createConvertGpuOpsToROCDLOps(rocdl));
  pm.addNestedPass<gpu::GPUModuleOp>(createCanonicalizerPass());
  pm.addNestedPass<gpu::GPUModuleOp>(createCSEPass());
  pm.addNestedPass<gpu::GPUModuleOp>(createReconcileUnrealizedCastsPass());
}

LogicalResult writeDump(Operation &op, StringRef path,
                        llvm::function_ref<void(llvm::raw_ostream &)> write) {
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_None);
  if (ec)
    return op.emitError() << "cannot open " << path << ": " << ec.message();
  write(os);
  os.close();
  if (os.has_error()) {
    os.clear_error();
    return op.emitError() << "cannot write " << path;
  }
  return success();
}

// Keep explicit debug dumps independent of the driver's per-input files.
LogicalResult dumpDevice(Operation &op, StringRef prefix, StringRef filename,
                         llvm::function_ref<void(llvm::raw_ostream &)> write) {
  if (!prefix.empty() && failed(writeDump(op, (prefix + filename).str(), write)))
    return failure();
  const char *dir = std::getenv("FLANG_ACC_DUMP_DIR");
  if (!dir || !*dir)
    return success();
  llvm::SmallString<128> path(dir);
  if (auto ec = llvm::sys::fs::create_directories(path))
    return op.emitError() << "cannot create " << path << ": " << ec.message();
  llvm::sys::path::append(path, filename);
  return writeDump(op, path, write);
}

/// Check the actual LLVM kernel ABI before serializing. The OpenACC host
/// lowering currently packs one device address per whole-array argument.
class Serializer final : public ROCDL::SerializeGPUModuleBase {
public:
  Serializer(Operation &module, ROCDL::ROCDLTargetAttr target,
             ArrayRef<std::pair<StringRef, unsigned>> entries, StringRef tempPrefix)
      : SerializeGPUModuleBase(module, target), entries(entries),
        tempPrefix(tempPrefix) {}

private:
  FailureOr<SmallVector<char, 0>> moduleToObject(llvm::Module &m) override {
    for (auto [name, count] : entries) {
      llvm::Function *fn = m.getFunction(name);
      if (!fn || fn->isDeclaration() ||
          fn->getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL ||
          fn->arg_size() != count ||
          !llvm::all_of(fn->args(), [](llvm::Argument &arg) {
            return arg.getType()->isPointerTy();
          }))
        return getOperation().emitError()
               << "invalid AMDGPU kernel ABI for " << name;
    }

    if (failed(
            dumpDevice(getOperation(), tempPrefix, "device.ll",
                       [&](llvm::raw_ostream &os) { m.print(os, nullptr); })))
      return failure();
    gpu::TargetOptions opts({}, {}, {}, {}, gpu::CompilationTarget::Binary);
    return moduleToObjectImpl(opts, m);
  }
  ArrayRef<std::pair<StringRef, unsigned>> entries;
  StringRef tempPrefix;
};
} // namespace

void fir::acc::registerNativeDevice(DialectRegistry &registry) {
  registerGPUDialectTranslation(registry);
  registerROCDLDialectTranslation(registry);
  cf::registerConvertControlFlowToLLVMInterface(registry);
  // Collect the same dependencies before the outer pass manager starts, so
  // compiling the detached device module never mutates the active registry.
  OpPassManager pm(ModuleOp::getOperationName());
  buildDevicePipeline(pm, {});
  pm.getDependentDialects(registry);
}

LogicalResult fir::acc::compileNativeDevice(ModuleOp host, StringRef arch,
                                             StringRef tempPrefix) {
  if (host.getOps<gpu::GPUModuleOp>().empty())
    return success();

  // A descriptor has a single matching image per target. Combine all kernels
  // for this translation unit into that image, without copying host data
  // layout, target triple, FIR dependencies, or any host globals.
  auto loc = host.getLoc();
  OwningOpRef<ModuleOp> device(ModuleOp::create(loc));
  OpBuilder builder = OpBuilder::atBlockEnd(device->getBody());
  auto kernels = gpu::GPUModuleOp::create(builder, loc, "__acc_device");
  SmallVector<std::pair<StringRef, unsigned>> entries;
  for (auto part : host.getOps<gpu::GPUModuleOp>()) {
    for (Operation &op : part.getBody()->getOperations()) {
      auto fn = dyn_cast<gpu::GPUFuncOp>(op);
      if (!fn || !fn.isKernel())
        return op.emitError("expected an outlined OpenACC GPU kernel");
      if (!llvm::all_of(fn.getArgumentTypes(),
                        [](Type t) { return isa<LLVM::LLVMPointerType>(t); }))
        return op.emitError(
            "OpenACC kernel arguments must be bare device pointers");
      entries.emplace_back(fn.getName(), fn.getNumArguments());
      kernels.getBody()->push_back(op.clone());
    }
  }
  if (entries.empty())
    return host.emitError("missing OpenACC GPU kernel");

  // Capture both the host launch sites and the isolated kernels before
  // conversion replaces GPU operations with ROCDL and LLVM operations.
  if (failed(dumpDevice(*host, tempPrefix, "gpu.mlir",
                        [&](llvm::raw_ostream &os) { host.print(os); })) ||
      failed(dumpDevice(*kernels, tempPrefix, "device-gpu.mlir",
                        [&](llvm::raw_ostream &os) { device->print(os); })))
    return failure();

  PassManager pm(host.getContext());
  buildDevicePipeline(pm, arch);
  if (failed(pm.run(*device)))
    return failure();
  if (failed(dumpDevice(*kernels, tempPrefix, "rocdl.mlir",
                        [&](llvm::raw_ostream &os) { device->print(os); })))
    return failure();

  auto target = cast<ROCDL::ROCDLTargetAttr>(kernels.getTargetsAttr()[0]);
  Serializer::init();
  Serializer serializer(*kernels, target, entries, tempPrefix);
  auto binary = serializer.run();
  if (!binary)
    return kernels.emitError("failed to compile OpenACC device image");
  StringRef hsaco(binary->data(), binary->size());
  if (failed(dumpDevice(*kernels, tempPrefix, "device.hsaco",
                        [&](llvm::raw_ostream &os) { os << hsaco; })))
    return failure();

  // Package one complete OffloadBinary so llvm-objdump --offloading can
  // identify the producer and recover the image from the host executable.
  llvm::object::OffloadBinary::OffloadingImage image;
  image.TheOffloadKind = llvm::object::OFK_OpenACC;
  image.TheImageKind = llvm::object::IMG_Object;
  image.Image = llvm::MemoryBuffer::getMemBuffer(hsaco, "OpenACC", false);
  image.StringData["arch"] = target.getChip();
  image.StringData["triple"] = target.getTriple();
  auto bytes = llvm::object::OffloadBinary::write(image);
  SmallVector<Attribute> names;
  for (const auto &entry : entries)
    names.push_back(builder.getStringAttr(entry.first));
  auto packaged = builder.getDictionaryAttr(
      {builder.getNamedAttr("kernels", builder.getArrayAttr(names)),
       builder.getNamedAttr("binary", builder.getStringAttr(StringRef(
                                          bytes.data(), bytes.size())))});
  host->setAttr(imagesAttr, builder.getArrayAttr({packaged}));
  return success();
}

llvm::Error fir::acc::embedNativeImages(ModuleOp host, llvm::Module &m) {
  auto images = host->getAttrOfType<ArrayAttr>(imagesAttr);
  if (!images)
    return llvm::Error::success();

  SmallVector<llvm::Constant *> entries;
  SmallVector<ArrayRef<char>> buffers;
  for (Attribute attr : images) {
    auto image = cast<DictionaryAttr>(attr);
    StringRef binary = image.getAs<StringAttr>("binary").getValue();
    buffers.emplace_back(binary.data(), binary.size());
    for (Attribute entry : image.getAs<ArrayAttr>("kernels")) {
      StringRef name = cast<StringAttr>(entry).getValue();
      // The host kernel address is a lookup key, never a CPU implementation.
      auto *stub = m.getFunction(name);
      if (!stub || !stub->isDeclaration())
        return llvm::createStringError(
            "missing or conflicting OpenACC kernel declaration: %s",
            name.str().c_str());
      stub->setLinkage(llvm::GlobalValue::InternalLinkage);
      auto *block = llvm::BasicBlock::Create(m.getContext(), "entry", stub);
      llvm::IRBuilder<>(block).CreateRetVoid();
      entries.push_back(
          llvm::offloading::getOffloadingEntryInitializer(
              m, llvm::object::OFK_OpenACC, stub, name, 0, 0, 0, nullptr)
              .first);
    }
  }
  // Registration happens per translation unit, not at final link time. Using
  // __start/__stop here would ask every image to resolve every other object's
  // kernels. Bound this descriptor to exactly its own entries instead.
  auto *entryTy = llvm::offloading::getEntryTy(m);
  auto *tableTy = llvm::ArrayType::get(entryTy, entries.size());
  auto *table = new llvm::GlobalVariable(
      m, tableTy, true, llvm::GlobalValue::InternalLinkage,
      llvm::ConstantArray::get(tableTy, entries), ".acc.entries");
  table->setSection(llvm::offloading::getOffloadEntrySection(m));
  table->setAlignment(llvm::Align(llvm::object::OffloadBinary::getAlignment()));
  auto *one = llvm::ConstantInt::get(llvm::Type::getInt64Ty(m.getContext()), 1);
  auto *end = llvm::ConstantExpr::getGetElementPtr(m.getDataLayout(), tableTy,
                                                   table, one);
  return llvm::offloading::wrapOpenACCBinaries(m, buffers, {table, end}, false);
}
