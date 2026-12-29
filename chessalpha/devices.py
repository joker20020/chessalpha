"""Device placement shared by training and native ONNX inference."""


def gpu_ids(first, count, visible):
    """Resolve contiguous logical CUDA IDs. A count of zero uses all remaining cards."""
    if type(first) is not int or not 0 <= first < visible:
        raise ValueError(f"CUDA 设备 {first} 不可用，当前可见 {visible} 张显卡")
    if type(count) is not int or not 0 <= count <= 128:
        raise ValueError("GPU 数量应为 0–128")
    return list(range(first, min(visible, first + (count or visible))))
