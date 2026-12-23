! RUN: split-file %s %t
! RUN: %flang_fc1 -fopenacc -emit-hlfir %t/loop.f90 -o %t/loop.fir
! RUN: fir-opt --pass-pipeline='builtin.module(acc-native-gpu)' %t/loop.fir | FileCheck %s
! RUN: %flang_fc1 -fopenacc -emit-hlfir %t/empty.f90 -o %t/empty.fir
! RUN: fir-opt --pass-pipeline='builtin.module(acc-native-gpu)' %t/empty.fir | FileCheck %s --check-prefix=EMPTY
! RUN: %flang_fc1 -fopenacc -emit-hlfir %t/negative.f90 -o %t/negative.fir
! RUN: not fir-opt --pass-pipeline='builtin.module(acc-native-gpu)' %t/negative.fir 2>&1 | FileCheck %s --check-prefix=ERROR

! RUN: %flang_fc1 -fopenacc -emit-hlfir %t/duplicate.f90 -o %t/duplicate.fir
! RUN: not fir-opt --pass-pipeline='builtin.module(acc-native-gpu)' %t/duplicate.fir 2>&1 | FileCheck %s --check-prefix=DUP

! CHECK-LABEL: func.func @_QPexample
! CHECK-DAG: %[[W:.*]] = arith.constant 256 : index
! CHECK-DAG: %[[G:.*]] = arith.constant 5 : index
! CHECK-DAG: %[[A:.*]] = acc.copyin varPtr({{.*}} : !llvm.ptr) varType(!llvm.array<1025 x i32>)
! CHECK-DAG: %[[B:.*]] = acc.create varPtr({{.*}} : !llvm.ptr) varType(!llvm.array<1025 x i32>)
! CHECK: acc.kernel_environment dataOperands(%[[A]], %[[B]] : !llvm.ptr, !llvm.ptr)
! CHECK: gpu.launch_func @__acc_module_{{[A-F0-9_]+}}::@[[KERNEL:__acc_kernel_[A-F0-9_]+]]
! CHECK-SAME: blocks in (%[[G]],
! CHECK-SAME: threads in (%[[W]],
! CHECK-SAME: args(%[[A]] : !llvm.ptr, %[[B]] : !llvm.ptr)
! CHECK: acc.copyout accPtr(%[[B]] : !llvm.ptr)
! CHECK: gpu.module
! CHECK: gpu.func @[[KERNEL]](%{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr) kernel
! CHECK: gpu.block_id x
! CHECK: gpu.thread_id x
! CHECK-NOT: fir.
! CHECK: %[[TRIP:.*]] = arith.constant 1025 : index
! CHECK: scf.parallel ({{.*}}) = ({{.*}}) to (%[[TRIP]]) step
! CHECK: llvm.getelementptr
! CHECK: llvm.load
! CHECK: arith.muli
! CHECK: llvm.store
! CHECK: gpu.return
! EMPTY-LABEL: func.func @_QPempty
! EMPTY-NOT: acc.kernel_environment
! EMPTY-NOT: gpu.launch
! EMPTY-NOT: gpu.module
! ERROR: expected constant bounds and positive unit step
! DUP: duplicate OpenACC array mapping

!--- loop.f90
subroutine example(a, b)
  implicit none
  integer :: i, a(1025), b(1025)
  !$acc parallel loop copyin(a) copyout(b)
  do i = 1, 1025
    b(i) = a(i) * 2 + 1
  end do
  !$acc end parallel loop
end subroutine

!--- empty.f90
subroutine empty(b)
  implicit none
  integer :: b(5), i
  !$acc parallel loop copyout(b)
  do i = 3, 1
    b(i) = i
  end do
end subroutine

!--- negative.f90
subroutine negative(b)
  implicit none
  integer :: b(16), i
  !$acc parallel loop copyout(b)
  do i = 1, 16, 2
    b(i) = i
  end do
end subroutine

!--- duplicate.f90
subroutine duplicate(a)
  implicit none
  integer :: a(16), i
  !$acc parallel loop copyin(a) copyout(a)
  do i = 1, 16
    a(i) = a(i) + 1
  end do
end subroutine
