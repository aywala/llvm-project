<!--===- docs/OpenACC-AMDGPU.md

   Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
   See https://llvm.org/LICENSE.txt for license information.
   SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

-->

# Building and testing Flang OpenACC on AMDGPU

This guide builds Flang, the Fortran runtime and `libacctarget` from one
LLVM checkout. It uses the experimental native OpenACC path on Linux x86-64.
The example was tested on an AMD Instinct MI210 (`gfx90a`) with ROCm 10.2.
See [OpenACC in Flang](OpenACC.md) for the supported Fortran constructs.

## Prepare the environment

Install CMake 3.31 or newer, Ninja, Python 3, GNU binutils and the ROCm
development tools under `/opt/rocm`, including Clang, LLD and the HSA runtime.
The execution tests require access to the GPU. In a container, expose
`/dev/kfd` and the appropriate `/dev/dri` devices and grant the user access.
Run the following Bash commands in one shell from the LLVM checkout root.

```bash
src="$PWD"
build="$src/../build-native/obj"
export PATH="/opt/rocm/llvm/bin:/opt/rocm/bin:$PATH"
# Prefer the local CMake distribution when available in the test container.
if [ -x "$src/../build-native/cmake-dist/bin/cmake" ]; then
  export PATH="$src/../build-native/cmake-dist/bin:$PATH"
fi
cmake --version
ninja --version
rocminfo | grep gfx90a
```

## Configure and build

Use an empty build directory for the first configuration. The ROCm compiler
bootstraps the LLVM tools. The runtimes build uses the new tools and receives
its options through `RUNTIMES_CMAKE_ARGS`. Keep that list quoted so Bash
passes it to CMake as one argument.

```bash
cmake -S "$src/llvm" -B "$build" -G Ninja \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE='-O0 -DNDEBUG' \
  -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DLLVM_ENABLE_PROJECTS='clang;mlir;flang;lld' \
  -DLLVM_ENABLE_RUNTIMES='flang-rt;offload' \
  -DLLVM_TARGETS_TO_BUILD='X86;AMDGPU' \
  -DLLVM_USE_LINKER=lld \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_PARALLEL_LINK_JOBS=4 \
  -DLLVM_OPTIMIZED_TABLEGEN=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DROCM_PATH=/opt/rocm \
  -DLLVM_ENABLE_BINDINGS=OFF \
  -DRUNTIMES_CMAKE_ARGS='-DBUILD_LIBACCTARGET=ON;-DBUILD_LIBOMPTARGET=OFF;-DLIBOMPTARGET_PLUGINS_TO_BUILD=amdgpu;-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath,/opt/rocm/lib;-DCMAKE_BUILD_TYPE=Release;-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG'
```

These development settings reduce compiler build time by compiling the C++
sources at `-O0`. You can still pass `-O2` to Flang for a Fortran program.
The runtime configuration enables the AMDGPU plugin and selects
`libacctarget` with `libomptarget` disabled.

Set the parallelism to fit available memory. The test machine used 60 jobs
and up to four concurrent links. Reduce `LLVM_PARALLEL_LINK_JOBS` on smaller
machines. Repeat the Ninja command for incremental builds after source edits.

```bash
jobs=8
ninja -C "$build" -j "$jobs" \
  flang clang lld fir-opt llvm-objdump llvm-readobj \
  FileCheck not count split-file llvm-offload-wrapper llvm-offload-binary \
  bbc tco llvm-symbolizer llvm-nm runtimes
```

## Run a parallel loop on the MI210

Use the build tree directly. The driver links `libacctarget` from the
toolchain's library directory and adds its runtime search path by default.

```bash
export PATH="$build/bin:$PATH"
inputs="$src/offload/test/acc/Inputs"
out=$(mktemp -d)
echo "Test results in $out"
flang --version
flang -fopenacc -fexperimental-openacc-exec --offload-arch=gfx90a \
  "$inputs/parallel-gfx90a.f90" -o "$out/test"
ACC_NATIVE_TRACE=1 "$out/test"
llvm-objdump --offloading "$out/test"
ldd "$out/test" | grep libacctarget
```

The program checks 1,025 integers and prints `PASS`. Expect 4,100 bytes
copied in each direction and a synchronized launch of five workgroups with
256 threads each. The image should report `producer openacc` and `arch gfx90a`.
If the runtime reports no device, check `rocminfo` and `ROCR_VISIBLE_DEVICES`.
The experimental path has no CPU fallback.

## Run regression tests

```bash
bash "$inputs/verify-gfx90a.sh" "$build/bin" "$out/verify"
"$build/bin/llvm-lit" -sv --show-unsupported --show-xfail -j "$jobs" \
  --filter='(?i)openacc' "$src/flang/test"
```

The GPU script covers workgroup boundaries, empty loops, separate compilation
at `-O2`, image contents and unsupported constructs. The last negative test
deliberately hides the GPU and may print `Aborted`. Look for
`PASS device unavailable` and a zero exit status from the script.
Inspect `stages.mlir`, `outlined.mlir`, `rocdl.mlir`, `device.ll`,
`device.hsaco` and `host.ll` under `$out/verify` to follow the lowering.

To confirm the dispatch independently, run the following optional check
with ROCm's `rocprofv3`. The kernel trace should show a grid of 1,280 work
items and a workgroup size of 256 along the x dimension.

```bash
rocprofv3 --kernel-trace --output-format csv \
  --output-directory "$out/profile" -- "$out/test"
grep KERNEL_DISPATCH "$out"/profile/*/*_kernel_trace.csv
```
