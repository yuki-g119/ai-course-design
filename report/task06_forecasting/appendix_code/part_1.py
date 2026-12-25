# 按 8:2 比例计算训练集切分边界（向下取整）
def boundary(n):
    return math.floor(0.8 * n)

# 计算给定序列长度、输入窗口与预测步长下可构造的有效滑动窗口数
def count_windows(n, input_size, horizon):
    return max(0, n - input_size - horizon + 1)
