! REQUIRES: system-linux
! RUN: %flang -### -fopenacc -fexperimental-openacc-exec --offload-arch=gfx90a %s 2>&1 | FileCheck %s
! RUN: %flang -### -c -fopenacc -fexperimental-openacc-exec --offload-arch=gfx90a %s 2>&1 | FileCheck %s --check-prefix=OBJ
! RUN: %flang -### -fopenacc %s 2>&1 | FileCheck %s --check-prefix=DEFAULT
! RUN: not %flang_fc1 -fopenacc -fexperimental-openacc-exec -emit-llvm %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOARCH
! RUN: not %flang_fc1 -fopenacc -fexperimental-openacc-exec --offload-arch=gfx1100 -emit-llvm %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BADARCH

! CHECK: "-fc1"
! CHECK-SAME: "-fopenacc" "-fexperimental-openacc-exec" "--offload-arch=gfx90a"
! CHECK-NOT: "-fopenmp"
! CHECK: "-lacctarget"
! CHECK-NOT: "-lomptarget"
! OBJ: "-emit-obj"
! OBJ-SAME: "--offload-arch=gfx90a"
! OBJ-NOT: "-lacctarget"
! DEFAULT: "-fopenacc"
! DEFAULT-NOT: "-lacctarget"
! NOARCH: error: experimental OpenACC execution requires --offload-arch=gfx90a
! BADARCH: error: invalid value 'gfx1100'

program test
end program
