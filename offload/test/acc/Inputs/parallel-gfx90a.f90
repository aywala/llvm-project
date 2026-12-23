program test
  implicit none
  integer, parameter :: n = 1025
  integer :: a(n), b(n), i

  do i = 1, n
    a(i) = i
  end do

  !$acc parallel loop copyin(a) copyout(b)
  do i = 1, n
    b(i) = a(i) * 2 + 1
  end do
  !$acc end parallel loop

  do i = 1, n
    if (b(i) /= 2 * i + 1) error stop 1
  end do
  print *, "PASS"
end program
