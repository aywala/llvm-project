! Inspect a single code object containing both kernels. Compiling the second
! loop also checks that each launch resolves its own host lookup key.
! REQUIRES: flang, libacctarget, amdgpu
! RUN: env FLANG_ACC_DUMP_DIR=%t.dump %flang -fopenacc -fexperimental-openacc-exec --offload-arch=gfx90a -S -emit-llvm %s -o %t.ll
! RUN: %fcheck-generic --check-prefix=ROCDL < %t.dump/rocdl.mlir
! RUN: %fcheck-generic --check-prefix=DEVICE < %t.dump/device.ll
! RUN: %fcheck-generic --check-prefix=HOST --implicit-check-not=__tgt_target --implicit-check-not=mgpuLaunchKernel < %t.ll

! ROCDL: gpu.module @__acc_device
! ROCDL-DAG: rocdl.workgroup.id.x
! ROCDL-DAG: rocdl.workitem.id.x
! DEVICE: define {{.*}}amdgpu_kernel void @[[FIRST:__acc_kernel_.*_0]](ptr {{[^,]*}}, ptr
! DEVICE: define {{.*}}amdgpu_kernel void @[[SECOND:__acc_kernel_.*_1]](ptr {{[^,]*}}, ptr
! HOST-DAG: @.acc.entries = internal constant [2 x %struct.__tgt_offload_entry]
! HOST-DAG: section ".llvm.offloading"
! HOST-DAG: call void @__tgt_acc_register_lib(
! HOST-DAG: call void @__tgt_acc_unregister_lib(
! HOST-DAG: call {{.*}}@__tgt_acc_kernel({{.*}}@__acc_kernel_{{[A-Fa-f0-9]+}}_0
! HOST-DAG: call {{.*}}@__tgt_acc_kernel({{.*}}@__acc_kernel_{{[A-Fa-f0-9]+}}_1

program native_device
  implicit none
  integer :: a(1025), b(1025), i
  a = 4
  !$acc parallel loop copyin(a) copyout(b)
  do i = 1, 1025
    b(i) = a(i) + 1
  end do
  !$acc end parallel loop
  !$acc parallel loop copyin(b) copyout(a)
  do i = 1, 1025
    a(i) = 2 * b(i)
  end do
  !$acc end parallel loop
  if (any(a /= 10)) error stop 1
end program
