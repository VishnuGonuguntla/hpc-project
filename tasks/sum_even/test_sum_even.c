/* Tests for sum_even. Exit code 0 = everything passed. */
#include <stdio.h>

int sum_even(const int *a, int n);   /* code under test */

static int check(const char *name, const int *a, int n, int expected)
{
    int got = sum_even(a, n);
    if (got == expected) return 0;
    printf("FAIL %s: expected %d, got %d\n", name, expected, got);
    return 1;
}

int main(void)
{
    const int mixed[] = {1, 2, 3, 4}, odd[] = {1, 3, 5}, negative[] = {-4, -3, 2, 7, -6};
    int failed = check("mixed numbers", mixed, 4, 6)
               + check("only odd numbers", odd, 3, 0)
               + check("negative numbers", negative, 5, -8)
               + check("empty array", mixed, 0, 0)
               + check("last element counts", mixed, 2, 2);
    if (failed) return 1;
    printf("PASS correctness\nPASS all tests\n");
    return 0;
}
