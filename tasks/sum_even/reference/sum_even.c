/* Returns the sum of all even numbers in the array a with n elements. */
int sum_even(const int *a, int n)
{
    int sum = 0;
    for (int i = 0; i < n; i++)
        if (a[i] % 2 == 0)
            sum += a[i];
    return sum;
}
