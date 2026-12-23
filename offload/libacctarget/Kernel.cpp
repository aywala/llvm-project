//===- Kernel.cpp - Synchronous OpenACC compute regions
//--------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DeviceManager.h"
#include "Interface.h"
#include "QueueManager.h"
#include "RuntimeState.h"
#include "openacc.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

using namespace llvm::acc::target;

namespace {
// Bit assignments from OpenACCCGEnums.td, using the default MLIR encoding.
enum MapFlag : int64_t {
  To = 1 << 0,
  From = 1 << 1,
  ReturnParam = 1 << 6,
  Literal = 1 << 8,
  Implicit = 1 << 9,
  Devptr = 1 << 10,
};

bool traceEnabled() {
  static const bool Enabled = [] {
    auto *Value = std::getenv("ACC_NATIVE_TRACE");
    return Value && llvm::StringRef(Value) == "1";
  }();
  return Enabled;
}

struct Mapping {
  void *Host;
  void *Target;
  int64_t Bytes;
  int64_t Type;
};

// Each host thread executes a single synchronous implicit data region at a
// time. The mappings are kept here because the exit call has fresh arrays.
struct DataRegion {
  DeviceTy *Device = nullptr;
  llvm::SmallVector<Mapping, 4> Objects;

  bool release() {
    bool Success = true;
    for (auto &M : llvm::reverse(Objects)) {
      if (Device->deleteData(M.Target) != OFFLOAD_SUCCESS) {
        REPORT() << "OpenACC failed to release device allocation " << M.Target;
        Success = false;
      }
    }
    Objects.clear();
    Device = nullptr;
    return Success;
  }
};

DataRegion &currentRegion() {
  static thread_local DataRegion Region;
  return Region;
}

// The data entry points have no error result. Free even a partially constructed
// region before reporting failure. There is no implicit host fallback.
[[noreturn]] void dataError(llvm::StringRef Message) {
  currentRegion().release();
  REPORT_FATAL() << "OpenACC data region: " << Message;
}

void checkDataArguments(int64_t Flags, int64_t DeviceType, uint32_t Count,
                        void **Ptrs, int64_t *Sizes, int64_t *Types,
                        void **Mappers, void **Descs, int64_t Async) {
  if (Flags != 1 || DeviceType != 0 || Async != acc_async_sync || Mappers)
    dataError("expected a synchronous implicit data region");
  if (!Count || !Ptrs || !Types || !Sizes)
    dataError("missing data mapping");
  for (unsigned I = 0; I < Count; ++I) {
    if (!Ptrs[I] || Sizes[I] <= 0 || (Descs && Descs[I]) ||
        (Types[I] & ~(To | From | ReturnParam | Implicit)))
      dataError("unsupported mapping, expected a contiguous whole array");
  }
}

ol_symbol_handle_t lookupKernel(DeviceTy &Device, void *Kernel,
                                llvm::StringRef Name) {
  auto &Manager = getPM();
  std::lock_guard<std::mutex> Guard(Manager.TrlTblMtx);
  for (auto &Pair : Manager.HostEntriesBeginToTransTable) {
    auto &Table = Pair.second;
    size_t ID = Device.DeviceID;
    if (ID >= Table.TargetsEntries.size())
      continue;
    auto &Targets = Table.TargetsEntries[ID];
    for (const auto &Entry : llvm::make_range(Table.HostTable.EntriesBegin,
                                              Table.HostTable.EntriesEnd)) {
      if (Entry.Kind != llvm::object::OffloadKind::OFK_OpenACC ||
          Entry.Address != Kernel || Entry.Size || Name != Entry.SymbolName)
        continue;
      size_t Index = &Entry - Table.HostTable.EntriesBegin;
      if (Index < Targets.size())
        return static_cast<ol_symbol_handle_t>(Targets[Index].Address);
    }
  }
  return nullptr;
}

// End the queue's lifetime, including its final synchronization attempt,
// before the caller releases device allocations on any failure path.
const char *launch(DeviceTy &Device, int64_t Async, ol_symbol_handle_t Handle,
                   const char *KernelName, int64_t Blocks, int64_t Threads,
                   const AccKernelArgs *Args, llvm::ArrayRef<size_t> Sizes) {
  auto Queue = getQM().getQueue(Device, Async);
  auto &Info = Queue.getAsyncInfo();
  auto Q = Info.getQueue();
  if (!Q)
    return "queue creation failed";
  ol_kernel_launch_size_args_t Size = {
      1, {uint32_t(Blocks), 1, 1}, {uint32_t(Threads), 1, 1}, 0};
  if (auto Err = olLaunchKernel(Q, Device.DeviceHandle, Handle, &Size, nullptr,
                                Args->ArgNum, Args->ArgPtrs, Sizes.data())) {
    REPORT() << "OpenACC launch " << KernelName << " failed: " << Err->Details;
    return "device launch failed";
  }
  if (Info.synchronize() != OFFLOAD_SUCCESS)
    return "device synchronization failed";
  return nullptr;
}

int32_t kernelError(llvm::StringRef Message) {
  currentRegion().release();
  REPORT() << "OpenACC kernel: " << Message;
  // RuntimeResult::Error in OpenACCRuntimeUtils.h.
  return 1;
}
} // namespace

EXTERN void __tgt_acc_data_begin(void *Ident, int64_t Flags, int64_t DeviceType,
                                 uint32_t ArgNum, void **ArgBasePtrs,
                                 void **ArgPtrs, int64_t *ArgSizes,
                                 int64_t *ArgTypes, char **ArgNames,
                                 void **ArgMappers, void **ArgDescs,
                                 int64_t Async) {
  auto &Region = currentRegion();
  if (Region.Device)
    dataError("nested mappings are not supported");
  checkDataArguments(Flags, DeviceType, ArgNum, ArgPtrs, ArgSizes, ArgTypes,
                     ArgMappers, ArgDescs, Async);
  if (!ArgBasePtrs)
    dataError("missing address return slots");
  auto Device = getDM().getDevice();
  if (!Device)
    dataError(llvm::toString(Device.takeError()));
  if (Device->getBackend() != OL_PLATFORM_BACKEND_AMDGPU)
    dataError("an AMDGPU device is required");
  Region.Device = &*Device;
  for (unsigned I = 0; I < ArgNum; ++I) {
    auto *Host = ArgPtrs[I];
    if (llvm::any_of(Region.Objects,
                     [Host](const Mapping &M) { return M.Host == Host; }))
      dataError("duplicate mapping");
    const int64_t Size = ArgSizes[I];
    void *Target = Device->allocData(Size, Host, TARGET_ALLOC_DEVICE);
    if (!Target)
      dataError("device allocation failed");
    Region.Objects.push_back({Host, Target, Size, ArgTypes[I]});
    if (ArgTypes[I] & To)
      if (Device->submitDataSync(Target, Host, Size) != OFFLOAD_SUCCESS)
        dataError("host-to-device copy failed");
    if (ArgTypes[I] & ReturnParam)
      ArgBasePtrs[I] = Target;
    if (traceEnabled())
      llvm::errs() << "ACC_NATIVE " << ((ArgTypes[I] & To) ? "H2D" : "alloc")
                   << " bytes=" << Size << " device=" << Device->DeviceID
                   << "\n";
  }
}

EXTERN int32_t __tgt_acc_kernel(void *Ident, void *Kernel, int64_t Flags,
                                int64_t DeviceType, AccKernelArgs *Args,
                                int64_t Async, const char *KernelName,
                                void *BinDesc) {
  auto &Region = currentRegion();
  if (!Region.Device || !Args || !Kernel || !KernelName || Flags ||
      DeviceType || Async != acc_async_sync || Args->Version || !Args->ArgNum ||
      !Args->ArgTypes || !Args->ArgPtrs || !Args->ArgSizes || Args->ArgMappers)
    return kernelError("invalid or unsupported launch arguments");
  const int64_t Blocks = Args->NumGangs[0];
  const int64_t Threads = Args->VectorLength;
  if (Blocks < 0 || Blocks > std::numeric_limits<uint32_t>::max() ||
      Threads <= 0 || Threads > 1024 || Args->NumWorkers != 1 ||
      Args->NumGangs[1] != 1 || Args->NumGangs[2] != 1 || Args->SmemSize)
    return kernelError("invalid one-dimensional launch geometry");
  if (Blocks == 0)
    return 0;
  DeviceTy &Device = *Region.Device;
  auto Handle = lookupKernel(Device, Kernel, KernelName);
  if (!Handle)
    return kernelError("no registered OpenACC kernel matches the host entry");

  // Each ArgPtrs slot points to the storage of the actual device pointer,
  // exactly the representation required by olLaunchKernel.
  llvm::SmallVector<size_t, 4> Sizes;
  for (unsigned I = 0; I < Args->ArgNum; ++I) {
    if ((Args->ArgTypes[I] & ~Implicit) != (Literal | Devptr) ||
        Args->ArgSizes[I] != sizeof(void *) || !Args->ArgPtrs[I] ||
        (Args->ArgDescs && Args->ArgDescs[I]))
      return kernelError("expected a bare device pointer argument");
    void *Address;
    std::memcpy(&Address, Args->ArgPtrs[I], sizeof(Address));
    if (llvm::none_of(Region.Objects, [Address](const Mapping &M) {
          return M.Target == Address;
        }))
      return kernelError(
          "argument does not belong to the active device mapping");
    Sizes.push_back(sizeof(void *));
  }

  if (auto *Error = launch(Device, Async, Handle, KernelName, Blocks, Threads,
                           Args, Sizes))
    return kernelError(Error);
  if (traceEnabled())
    llvm::errs() << "ACC_NATIVE launch " << KernelName
                 << " backend=AMDGPU device=" << Device.DeviceID
                 << " blocks=" << Blocks << " threads=" << Threads
                 << " synchronized\n";
  return 0;
}

EXTERN void __tgt_acc_data_end(void *Ident, int64_t Flags, int64_t DeviceType,
                               uint32_t ArgNum, void **ArgBasePtrs,
                               void **ArgPtrs, int64_t *ArgSizes,
                               int64_t *ArgTypes, char **ArgNames,
                               void **ArgMappers, void **ArgDescs,
                               int64_t Async) {
  auto &Region = currentRegion();
  checkDataArguments(Flags, DeviceType, ArgNum, ArgPtrs, ArgSizes, ArgTypes,
                     ArgMappers, ArgDescs, Async);
  if (!Region.Device || ArgNum != Region.Objects.size())
    dataError("data exit does not match the active region");
  for (unsigned I = 0; I < ArgNum; ++I) {
    const Mapping &M = Region.Objects[I];
    if (ArgPtrs[I] != M.Host || ArgSizes[I] != M.Bytes ||
        ((M.Type ^ ArgTypes[I]) & (To | From)))
      dataError("data exit does not match the active mapping");
    if (M.Type & From) {
      if (Region.Device->retrieveDataSync(M.Host, M.Target, M.Bytes) !=
          OFFLOAD_SUCCESS)
        dataError("device-to-host copy failed");
      if (traceEnabled())
        llvm::errs() << "ACC_NATIVE D2H bytes=" << M.Bytes
                     << " device=" << Region.Device->DeviceID << "\n";
    }
  }
  if (!Region.release())
    dataError("device allocation cleanup failed");
}
