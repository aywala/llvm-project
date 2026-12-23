#!/usr/bin/env bash
# Compile and execute native OpenACC on an AMD Instinct MI210.
# Usage: verify-gfx90a.sh <toolchain bin directory> <new results directory>
set -euo pipefail
bin=$(realpath "${1:?compiler bin directory}")
src=$(realpath "$(dirname "$0")/parallel-gfx90a.f90")
mkdir -p "${2:?output directory}"
cd "$2"
export PATH="$bin:$PATH"
opts=(-fopenacc -fexperimental-openacc-exec --offload-arch=gfx90a)
fc="$bin/flang"
export ACC_NATIVE_TRACE=1
ulimit -c 0
"$fc" --version
for n in 1 16 255 256 257 1025 65537 0; do
  sed "s/n = 1025/n = $n/" "$src" >"loop-$n.f90"
  "$fc" "${opts[@]}" "loop-$n.f90" -o "loop-$n"
  "./loop-$n" >"loop-$n.log" 2>&1
  grep -q PASS "loop-$n.log"
  if (( n == 0 )); then
    if grep -q 'ACC_NATIVE launch' "loop-$n.log"; then exit 1; fi
  else
    grep -q "ACC_NATIVE H2D bytes=$((4*n)) " "loop-$n.log"
    grep -q "ACC_NATIVE D2H bytes=$((4*n)) " "loop-$n.log"
    grep -q "ACC_NATIVE launch .*backend=AMDGPU .*blocks=$(((n+255)/256)) threads=256 synchronized" "loop-$n.log"
  fi
  echo "PASS n=$n"
done

"$fc" "${opts[@]}" -O2 -c "$src" -o separate.o
"$fc" "${opts[@]}" separate.o -o separate
./separate >separate.log 2>&1
grep -q PASS separate.log
grep -q 'ACC_NATIVE launch' separate.log
echo "PASS separate compile and link at -O2"

"$fc" -fc1 -fopenacc -emit-hlfir "$src" -o hlfir.mlir
grep -q 'acc.parallel' hlfir.mlir
grep -q 'acc.loop' hlfir.mlir
"$bin/fir-opt" hlfir.mlir --acc-native-gpu --mlir-disable-threading \
  --mlir-print-ir-after=acc-compute-lowering --mlir-print-ir-after=acc-cg-to-gpu \
  -o outlined.mlir 2>stages.mlir
grep -q 'acc.compute_region' stages.mlir
grep -q 'scf.parallel' stages.mlir
grep -q 'gpu.launch ' stages.mlir
grep -q 'gpu.func' outlined.mlir
FLANG_ACC_DUMP_DIR="$PWD" "$fc" "${opts[@]}" -S -emit-llvm "$src" -o host.ll
grep -q 'rocdl.' rocdl.mlir
grep -q 'amdgpu_kernel' device.ll
for sym in register_lib data_begin kernel data_end unregister_lib; do
  grep -q "call .*@__tgt_acc_$sym(" host.ll
done
if grep -Eq '__tgt_target_|__kmpc_|@mgpu' host.ll; then exit 1; fi
"$bin/llvm-objdump" --offloading loop-1025 >image.txt
grep -q gfx90a image.txt
grep -q openacc image.txt
"$bin/llvm-readobj" --file-headers --symbols device.hsaco >hsaco.txt
grep -q '__acc_kernel_' hsaco.txt
ldd loop-1025 >libs.txt
grep -q 'libacctarget' libs.txt
if grep -Eq 'libomptarget|libomp\.so|not found' libs.txt; then exit 1; fi
echo "PASS IR, image, host linkage"

for kind in async kernels step; do
  case $kind in
    async) expr='s/copyout(b)/copyout(b) async(1)/' ;;
    kernels) expr='s/parallel loop/kernels loop/g' ;;
    step) expr='s/do i = 1, n/do i = 1, n, 2/g' ;;
  esac
  sed "$expr" "$src" >"$kind.f90"
  if "$fc" "${opts[@]}" -c "$kind.f90" -o "$kind.o" >"$kind.log" 2>&1; then
    echo "unexpected success: $kind" >&2
    exit 1
  fi
  grep -iq 'error:' "$kind.log"
  echo "PASS rejected $kind"
done
if ROCR_VISIBLE_DEVICES='' ./loop-1025 >no-device.log 2>&1; then
  echo "unexpected host fallback" >&2
  exit 1
fi
grep -iE 'no devices|no .*device|no compatible|unavailable' no-device.log
echo "PASS device unavailable"
