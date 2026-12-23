//===- ACCNativeGPU.cpp - Lower a subset of FIR/OpenACC to GPU ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Preserve the ACC data environment for host lowering. Normalize the device
// body before ACC's loop planner runs, so only mapped device addresses cross
// the launch boundary. Do not let the outliner capture Fortran descriptors,
// the address of the host DO variable, or the original host array base.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/OpenACC/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMMemoryOps.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/xxhash.h"

using namespace mlir;

namespace {
constexpr int64_t threadsPerBlock = 256;

// The host maps the whole contiguous array. Keep its static storage type on
// the mapping, even though both the host address and kernel parameter become
// opaque pointers. ACCDataRuntime needs this type to compute the byte count.
struct ArrayMapping {
  Value mapped;
  Operation *exit;
  int64_t lower;
};

static LogicalResult prepareMapping(Value value, acc::ParallelOp parallel,
                                    SmallVectorImpl<ArrayMapping> &maps) {
  Operation *entry = value.getDefiningOp();
  if (!entry)
    return parallel.emitError("expected an OpenACC data entry");
  auto clause = acc::getDataClause(entry);
  auto modifiers =
      entry->getAttrOfType<acc::DataClauseModifierAttr>("modifiers");
  bool input =
      isa<acc::CopyinOp>(entry) && clause == acc::DataClause::acc_copyin;
  bool output =
      isa<acc::CreateOp>(entry) && clause == acc::DataClause::acc_copyout;
  if ((!input && !output) || acc::getImplicitFlag(entry) ||
      entry->getNumOperands() != 1 ||
      (modifiers && modifiers.getValue() != acc::DataClauseModifier::none))
    return entry->emitError("expected explicit whole-array copyin or copyout");

  Value host = acc::getVar(entry);
  int64_t lower = 1;
  // A constant non-unit lower bound makes hlfir.declare return a box.
  // Use its storage, never the host descriptor, as the mapped address.
  if (isa<fir::BoxType>(host.getType())) {
    auto decl = host.getDefiningOp<hlfir::DeclareOp>();
    if (!decl || !decl.getShape() ||
        !decl.getShape().getDefiningOp<fir::ShapeShiftOp>())
      return entry->emitError("unsupported OpenACC descriptor");
    auto origin =
        getConstantIntValue(decl.getShape().getDefiningOp()->getOperand(0));
    if (!origin)
      return entry->emitError("expected a constant array origin");
    lower = *origin;
    host = decl.getMemref();
  }
  auto array = dyn_cast<fir::SequenceType>(fir::unwrapRefType(host.getType()));
  if (!isa<fir::ReferenceType>(host.getType()) || !array ||
      array.getDimension() != 1 || array.getShape()[0] < 0 ||
      array.getShape()[0] > UINT32_MAX || !array.getEleTy().isInteger(32))
    return entry->emitError(
        "expected an explicit-shape rank-one integer(4) array");

  Operation *exit = nullptr;
  for (auto *user : value.getUsers()) {
    if ((input && isa<acc::DeleteOp>(user)) ||
        (output && isa<acc::CopyoutOp>(user))) {
      if (exit)
        return user->emitError("more than one exit per mapping");
      exit = user;
    } else if (user != parallel && !parallel->isProperAncestor(user))
      return user->emitError("OpenACC mapping escapes its parallel loop");
  }
  if (!exit)
    return entry->emitError("missing OpenACC data exit");

  OpBuilder builder(entry);
  auto ptrTy = LLVM::LLVMPointerType::get(builder.getContext());
  auto arrayTy =
      LLVM::LLVMArrayType::get(array.getEleTy(), array.getShape()[0]);
  auto ptr = fir::ConvertOp::create(builder, entry->getLoc(), ptrTy, host);
  entry->setOperand(0, ptr);
  entry->setAttr("varType", TypeAttr::get(arrayTy));
  value.setType(ptrTy);
  if (auto copy = dyn_cast<acc::CopyoutOp>(exit)) {
    copy.getVarMutable().set(ptr);
    copy.setVarType(arrayTy);
  }
  maps.push_back({value, exit, lower});
  return success();
}

static Value getStorage(Value v) {
  if (auto decl = v.getDefiningOp<hlfir::DeclareOp>())
    v = decl.getMemref();
  if (auto box = v.getDefiningOp<fir::BoxAddrOp>())
    v = box.getVal();
  return v;
}

// Replace the implicit DO private slot with the induction SSA value and
// lower scalar subscripts into GEPs relative to the mapped array origin.
static LogicalResult lowerBody(acc::LoopOp loop, ArrayRef<ArrayMapping> maps) {
  Value iv = loop.getBody().getArgument(0);
  Value slot = loop.getPrivateOperands().front();
  DenseMap<Value, Value> addresses;
  SmallVector<Operation *> obsolete;
  for (Operation &op : loop.getBody().without_terminator()) {
    OpBuilder builder(&op);
    auto loc = op.getLoc();
    auto i32 = builder.getI32Type();
    if (isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
      continue;

    if (auto decl = dyn_cast<hlfir::DeclareOp>(op)) {
      if (decl.getMemref() != slot)
        return op.emitError("only the implicit DO variable may be private");
    } else if (auto store = dyn_cast<fir::StoreOp>(op)) {
      if (getStorage(store.getMemref()) != slot || store.getValue() != iv)
        return op.emitError("unexpected store in OpenACC loop");
    } else if (auto cvt = dyn_cast<fir::ConvertOp>(op)) {
      if (!cvt.getValue().getType().isInteger(32) ||
          !cvt.getType().isInteger(64))
        return op.emitError("unsupported integer conversion in OpenACC loop");
      cvt.getRes().replaceAllUsesWith(
          arith::ExtSIOp::create(builder, loc, cvt.getType(), cvt.getValue()));
    } else if (auto element = dyn_cast<hlfir::DesignateOp>(op)) {
      Value storage = getStorage(element.getMemref());
      auto map = llvm::find_if(
          maps, [&](const auto &m) { return m.mapped == storage; });
      if (map == maps.end() || element.getIndices().size() != 1 ||
          !fir::unwrapRefType(element.getType()).isInteger(32))
        return op.emitError(
            "expected a scalar element of an explicitly mapped array");
      Value index = element.getIndices().front();
      if (index.getType().isIndex())
        index = arith::IndexCastOp::create(builder, loc, builder.getI64Type(),
                                           index);
      if (!index.getType().isInteger(64))
        return op.emitError("expected a 64-bit Fortran subscript");
      Value origin = arith::ConstantIntOp::create(builder, loc, map->lower, 64);
      Value offset = arith::SubIOp::create(builder, loc, index, origin);
      addresses[element.getResult()] = LLVM::GEPOp::create(
          builder, loc, storage.getType(), i32, storage, ValueRange{offset});
    } else if (auto load = dyn_cast<fir::LoadOp>(op)) {
      Value addr = load.getMemref();
      if (getStorage(addr) == slot)
        load.getResult().replaceAllUsesWith(iv);
      else if (Value ptr = addresses.lookup(addr))
        load.getResult().replaceAllUsesWith(
            LLVM::LoadOp::create(builder, loc, i32, ptr));
      else
        return op.emitError("unmapped OpenACC load");
    } else if (auto assign = dyn_cast<hlfir::AssignOp>(op)) {
      Value ptr = addresses.lookup(assign.getLhs());
      if (!ptr || !assign.getRhs().getType().isInteger(32))
        return op.emitError("expected integer assignment to a mapped element");
      LLVM::StoreOp::create(builder, loc, assign.getRhs(), ptr);
    } else {
      return op.emitOpError("unsupported in native OpenACC loop");
    }
    obsolete.push_back(&op);
  }
  for (auto *op : llvm::reverse(obsolete)) {
    if (!op->use_empty())
      return op->emitError("unexpected use of device-local Fortran storage");
    op->erase();
  }
  loop.getPrivateOperandsMutable().clear();
  return success();
}

static LogicalResult prepareLoop(acc::ParallelOp parallel) {
  if (!parallel.getCombined() || !parallel.getRegion().hasOneBlock() ||
      parallel.getDataClauseOperands().empty() ||
      parallel->getNumOperands() != parallel.getDataClauseOperands().size() ||
      parallel.getAsyncOnlyAttr() || parallel.getWaitOnlyAttr() ||
      parallel.getSelfAttr() || parallel.getDefaultAttr())
    return parallel.emitError("expected synchronous OpenACC parallel loop with "
                              "explicit data mappings");

  auto loops = parallel.getBody().getOps<acc::LoopOp>();
  if (!llvm::hasSingleElement(loops))
    return parallel.emitError("expected a single OpenACC loop");
  acc::LoopOp loop = *loops.begin();
  if (!loop.getRegion().hasOneBlock() ||
      loop.getBody().getNumArguments() != 1 ||
      !loop.getBody().getArgument(0).getType().isInteger(32) ||
      loop.getPrivateOperands().size() != 1 || loop->getNumOperands() != 4 ||
      loop.getLowerbound().size() != 1 || loop.getUpperbound().size() != 1 ||
      loop.getStep().size() != 1 || !loop.getInclusiveUpperbound() ||
      !loop.getInclusiveUpperbound()->front() || !loop.getIndependentAttr() ||
      loop.getGangAttr() || loop.getVectorAttr() || loop.getWorkerAttr() ||
      loop.getCollapseAttr() || loop.getUnstructured())
    return loop.emitError(
        "expected a one-dimensional independent integer DO loop");
  auto priv = loop.getPrivateOperands().front().getDefiningOp<acc::PrivateOp>();
  if (!priv || !priv.getImplicit())
    return loop.emitError(
        "expected only the implicit loop variable as private");
  auto low = getConstantIntValue(loop.getLowerbound().front());
  auto high = getConstantIntValue(loop.getUpperbound().front());
  if (!low || !high || getConstantIntValue(loop.getStep().front()) != 1)
    return loop.emitError("expected constant bounds and positive unit step");

  SmallVector<ArrayMapping> maps;
  llvm::SmallDenseSet<Value, 4> seen;
  for (Value v : parallel.getDataClauseOperands()) {
    // Reject duplicate mappings before replacing the original host addresses
    // with distinct fir.convert results.
    if (Operation *entry = v.getDefiningOp()) {
      if (Value var = acc::getVar(entry))
        if (!seen.insert(var).second)
          return entry->emitError("duplicate OpenACC array mapping");
    }
    if (failed(prepareMapping(v, parallel, maps)))
      return failure();
  }
  if (failed(lowerBody(loop, maps)))
    return failure();

  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(parallel.getBody()))) {
    if (isa<acc::LoopOp, acc::YieldOp, arith::ConstantOp>(op))
      continue;
    if (!isa<hlfir::DeclareOp, fir::BoxAddrOp, fir::DummyScopeOp,
             acc::PrivateOp>(op) ||
        !op.use_empty())
      return op.emitOpError("unsupported in native OpenACC compute region");
    op.erase();
  }

  if (*high < *low) {
    // A zero-trip loop must not launch a kernel with a zero-sized grid.
    parallel.erase();
    for (auto &map : maps) {
      map.exit->erase();
      map.mapped.getDefiningOp()->erase();
    }
    return success();
  }

  OpBuilder builder(parallel);
  auto loc = parallel.getLoc();
  auto devices = builder.getArrayAttr(
      {acc::DeviceTypeAttr::get(builder.getContext(), acc::DeviceType::None)});
  int64_t blocks = llvm::divideCeil(*high - *low + 1, threadsPerBlock);
  Value gangs = arith::ConstantIntOp::create(builder, loc, blocks, 32);
  Value width = arith::ConstantIntOp::create(builder, loc, threadsPerBlock, 32);
  parallel.getNumGangsMutable().assign(gangs);
  parallel.setNumGangsSegmentsAttr(builder.getDenseI32ArrayAttr({1}));
  parallel.setNumGangsDeviceTypeAttr(devices);
  parallel.getVectorLengthMutable().assign(width);
  parallel.setVectorLengthDeviceTypeAttr(devices);
  loop.setGangAttr(devices);
  loop.setVectorAttr(devices);
  return success();
}

struct PrepareNative : PassWrapper<PrepareNative, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareNative)
  StringRef getArgument() const override { return "acc-prepare-native-gpu"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, arith::ArithDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<acc::ParallelOp> parallels;
    SmallVector<acc::PrivateRecipeOp> recipes;
    auto scan = module.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto parallel = dyn_cast<acc::ParallelOp>(op)) {
        parallels.push_back(parallel);
        return WalkResult::skip();
      }
      if (auto recipe = dyn_cast<acc::PrivateRecipeOp>(op)) {
        recipes.push_back(recipe);
        return WalkResult::skip();
      }
      if (!isa<acc::OpenACCDialect>(op->getDialect()) ||
          isa<acc::CopyinOp, acc::CreateOp, acc::CopyoutOp, acc::DeleteOp>(op))
        return WalkResult::advance();
      op->emitOpError("unsupported by native OpenACC execution");
      return WalkResult::interrupt();
    });
    if (scan.wasInterrupted())
      return signalPassFailure();
    for (auto parallel : parallels)
      if (failed(prepareLoop(parallel)))
        return signalPassFailure();
    for (auto recipe : recipes)
      recipe.erase();
  }
};

// Assign stable distinct names before outlining. Launch operands are ordered
// by first use in the kernel, independently of the order of the map clauses.
struct NameKernels : PassWrapper<NameKernels, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NameKernels)
  StringRef getArgument() const override { return "acc-name-native-kernels"; }
  void runOnOperation() override {
    unsigned ordinal = 0;
    auto result = getOperation().walk([&](gpu::LaunchOp launch) {
      auto env = launch->getParentOfType<acc::KernelEnvironmentOp>();
      if (!env)
        return WalkResult::advance();
      llvm::SetVector<Value> inputs;
      getUsedValuesDefinedAbove(launch.getBody(), inputs);
      for (Value input : inputs) {
        if (!isa<LLVM::LLVMPointerType>(input.getType()) ||
            !llvm::is_contained(env.getDataClauseOperands(), input)) {
          launch.emitError("unexpected live-in value in native OpenACC kernel");
          return WalkResult::interrupt();
        }
      }
      std::string identity;
      llvm::raw_string_ostream os(identity);
      os << launch->getParentOfType<func::FuncOp>().getName()
         << launch.getLoc();
      std::string suffix =
          llvm::utohexstr(llvm::xxh3_64bits(llvm::StringRef(identity))) + "_" +
          std::to_string(ordinal++);
      launch.setModule(("__acc_module_" + suffix).c_str());
      launch.setFunction(("__acc_kernel_" + suffix).c_str());
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace

namespace fir::acc {
static void buildNativeGPU(mlir::OpPassManager &pm) {
  pm.addPass(std::make_unique<PrepareNative>());
  auto &functions = pm.nest<mlir::func::FuncOp>();
  functions.addPass(mlir::acc::createACCComputeLowering());
  functions.addPass(mlir::acc::createACCParallelDimAssignment());
  functions.addPass(mlir::acc::createACCPartitionKernelLoops());
  mlir::acc::ACCCGToGPUOptions opts;
  opts.subgroupSize = 64;
  opts.deviceType = mlir::acc::DeviceType::Radeon;
  functions.addPass(mlir::acc::createACCCGToGPU(opts));
  functions.addPass(mlir::createGpuLaunchSinkIndexComputationsPass());
  pm.addPass(std::make_unique<NameKernels>());
  pm.addPass(mlir::createGpuKernelOutliningPass());
}

void populateNativeGPU(mlir::PassManager &pm) { buildNativeGPU(pm); }

void registerNativeGPUPipeline() {
  static mlir::PassPipelineRegistration<> reg(
      "acc-native-gpu", "Outline native Fortran OpenACC GPU kernels",
      buildNativeGPU);
}
} // namespace fir::acc
