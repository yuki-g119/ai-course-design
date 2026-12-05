def boundary(n):
    return math.floor(0.8 * n)

def count_windows(n, input_size, horizon):
    return max(0, n - input_size - horizon + 1)
