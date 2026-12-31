# 8:2 训练集切分点与有效滑动窗口数计算
def boundary(n):
    return math.floor(0.8 * n)

def count_windows(n, input_size, horizon):
    return max(0, n - input_size - horizon + 1)
