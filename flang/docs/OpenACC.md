<!--===- docs/Extensions.md

   Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
   See https://llvm.org/LICENSE.txt for license information.
   SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

-->

# OpenACC in Flang

## Experimental execution on AMDGPU

See [Building and testing Flang OpenACC on AMDGPU](OpenACC-AMDGPU.md)
for the CMake configuration and MI210 regression tests.

On Linux, build clang, mlir, flang and lld with the X86 and AMDGPU targets,
plus the flang-rt and offload runtimes with BUILD_LIBACCTARGET enabled.
Make ROCm and the HSA runtime available to the device compiler and loader.
For a local build, place the directory containing libacctarget.so on the
linker's search path if it is not in the toolchain's lib directory.

```sh
flang -fopenacc --offload-arch=gfx90a test.f90 -o test
ACC_NATIVE_TRACE=1 ./test
```

The experimental path supports synchronous combined parallel loops with
constant integer(4) bounds and a positive unit step. Use explicit copyin
and copyout clauses on distinct whole rank-one integer(4) arrays of known
size. The device body supports element loads and stores, integer constants,
the loop index, addition, subtraction, and multiplication. The implementation
targets gfx90a, uses 256 threads per workgroup, and skips empty loops.
A missing device or failed kernel launch terminates execution. There is
no host fallback. The default -fopenacc behavior is unchanged.

With `-fopenacc` and `--offload-arch=gfx90a`, Flang enables experimental
execution automatically. The explicit `-fexperimental-openacc-exec` flag
is still accepted.

With `--save-temps`, compiling `test.f90` also saves these OpenACC files:

| File | Contents |
| --- | --- |
| `test-gpu.mlir` | Host launches and outlined GPU kernels before conversion |
| `test-device-gpu.mlir` | Isolated GPU module before GPU-to-ROCDL lowering |
| `test-rocdl.mlir` | Lowered device module |
| `test-host.ll` | Host LLVM IR with the embedded image and registration |
| `test-device.ll` | AMDGPU kernel LLVM IR |
| `test-device.hsaco` | Device code object |

Use `--save-temps=obj` to place the files alongside the object file.

For separate compilation, pass the same two options at compile and link
time. Each object contains its own OpenACC device image and entry table.
For separate debug dumps, set FLANG_ACC_DUMP_DIR to a unique directory per
compilation to save gpu.mlir, device-gpu.mlir, rocdl.mlir, device.ll and
device.hsaco without a source prefix. Inspect intermediate stages using
fir-opt --acc-native-gpu on the HLFIR emitted by flang -fc1 -fopenacc
-emit-hlfir. The MI210 regression script is located at
`offload/test/acc/Inputs/verify-gfx90a.sh`. It accepts the toolchain bin
directory and a results directory.


## Intentional deviation from the specification

See [OpenACC-extensions.md](OpenACC-extensions.md) for the full list of
extensions supported by Flang. Flang also adds the following restrictions:

* The OpenACC specification does not prohibit the same variable from appearing
  in multiple data clauses, but this is disallowed for variables appearing in
  `reduction` clauses.
* The OpenACC specification does not prohibit the same variable from appearing
  multiple times in a `use_device` clause on a `host_data` construct, but this
  is disallowed.

## Remarks about incompatibilities with other implementations
* Array element references in the data clauses are equivalent to array sections
  consisting of this single element, i.e. `copyin(a(n))` is equivalent to
  `copyin(a(n:n))`.  Some other implementations have treated it as
  `copyin(a(:n))`, which does not correspond to OpenACC spec – Flang does not
  support this interpretation of an array element reference.
