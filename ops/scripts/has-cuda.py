"""Check the NVIDIA driver before installing a CUDA build of PyTorch."""

import ctypes


def main():
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 1
    count = ctypes.c_int()
    return int(driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value == 0)


if __name__ == "__main__":
    raise SystemExit(main())
