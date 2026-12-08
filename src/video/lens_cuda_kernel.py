"""One CUDA kernel for native NV12 remapping, compiled with PyTorch's NVRTC."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path


SOURCE = r'''
extern "C" __global__ void remap_nv12(
    const unsigned char* src, unsigned char* dst,
    const float* mx, const float* my,
    int width, int height, int pitch, int black)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int luma_size = width * height;
    if (index >= luma_size * 3 / 2) return;
    float x, y;
    int columns, rows, offset, step, channel, background;
    if (index < luma_size) {
        x = mx[index]; y = my[index];
        columns = width; rows = height; offset = 0;
        step = 1; channel = 0; background = black;
    } else {
        const int pixel = (index - luma_size) / 2;
        const int base = (pixel / (width / 2) * 2) * width + pixel % (width / 2) * 2;
        x = (mx[base] + mx[base + width]) * 0.25f;
        y = (my[base] + my[base + width] - 1.0f) * 0.25f;
        columns = width / 2; rows = height / 2; offset = height * pitch;
        step = 2; channel = (index - luma_size) % 2; background = 128;
    }
    if (!isfinite(x) || !isfinite(y)) { dst[index] = background; return; }
    const int ix = (int)floorf(x), iy = (int)floorf(y);
    const float dx = x - ix, dy = y - iy;
    float value = 0.0f;
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col) {
            const int sx = ix + col, sy = iy + row;
            const float sample = sx >= 0 && sx < columns && sy >= 0 && sy < rows
                ? src[offset + sy * pitch + sx * step + channel] : background;
            value += sample * (col ? dx : 1.0f - dx) * (row ? dy : 1.0f - dy);
        }
    }
    dst[index] = (unsigned char)__float2uint_rn(fminf(255.0f, fmaxf(0.0f, value)));
}
'''


def nvrtc_path():
    import torch
    root = Path(torch.__file__).parent / "lib"
    matches = list(root.glob("nvrtc64_*.dll")) if os.name == "nt" else list(root.glob("libnvrtc.so*"))
    matches = sorted(path for path in matches if ".alt." not in path.name)
    return matches[0] if matches else None


def _checked(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed with CUDA error {code}")


@lru_cache(maxsize=4)
def _kernel(device, context):
    import torch

    path = nvrtc_path()
    if path is None:
        raise RuntimeError("CUDA lens correction requires NVRTC from the CUDA PyTorch installation")
    load = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
    if os.name == "nt":
        # PyTorch ships the standard NVRTC compiler and its matching builtins.
        builtins = list(path.parent.glob("nvrtc-builtins64_*.dll"))
        if builtins:
            load(str(builtins[0]))
    rtc = load(str(path))
    program = ctypes.c_void_p()
    rtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                      ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    rtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    for name in ("nvrtcGetPTXSize", "nvrtcGetProgramLogSize"):
        getattr(rtc, name).argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    for name in ("nvrtcGetPTX", "nvrtcGetProgramLog"):
        getattr(rtc, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    _checked(rtc.nvrtcCreateProgram(ctypes.byref(program), SOURCE.encode(), b"lens_nv12.cu", 0, None, None), "NVRTC program creation")
    try:
        major, minor = torch.cuda.get_device_capability(device)
        architecture = min(major * 10 + minor, 90)
        options = (ctypes.c_char_p * 3)(f"--gpu-architecture=compute_{architecture}".encode(), b"--std=c++11", b"--fmad=false")
        result = rtc.nvrtcCompileProgram(program, len(options), options)
        if result:
            size = ctypes.c_size_t()
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError("CUDA lens kernel compilation failed: " + log.value.decode(errors="replace"))
        size = ctypes.c_size_t()
        _checked(rtc.nvrtcGetPTXSize(program, ctypes.byref(size)), "NVRTC PTX size")
        ptx = ctypes.create_string_buffer(size.value)
        _checked(rtc.nvrtcGetPTX(program, ptx), "NVRTC PTX export")
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
    driver = load("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    driver.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    driver.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    driver.cuLaunchKernel.argtypes = [ctypes.c_void_p, *([ctypes.c_uint] * 7),
                                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    _checked(driver.cuModuleLoadData(ctypes.byref(module), ptx), "CUDA lens module load")
    _checked(driver.cuModuleGetFunction(ctypes.byref(function), module, b"remap_nv12"), "CUDA lens function lookup")
    return driver, module, function


class CudaRemap:
    def __init__(self, maps, width, height, black):
        import torch

        self.maps = [torch.from_numpy(value).to("cuda").contiguous() for value in maps]
        self.output = torch.empty((height * 3 // 2, width), device="cuda", dtype=torch.uint8)
        self.width, self.height, self.black = width, height, black
        load = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
        driver = load("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        context = ctypes.c_void_p()
        _checked(driver.cuCtxGetCurrent(ctypes.byref(context)), "CUDA context lookup")
        self.driver, self.module, self.function = _kernel(torch.cuda.current_device(), context.value)

    def __call__(self, frame, stream):
        scalars = [ctypes.c_void_p(value) for value in
                   (frame.data_ptr(), self.output.data_ptr(), self.maps[0].data_ptr(), self.maps[1].data_ptr())]
        scalars += [ctypes.c_int(value) for value in (self.width, self.height, frame.stride(0), self.black)]
        arguments = (ctypes.c_void_p * len(scalars))(*(ctypes.addressof(value) for value in scalars))
        blocks = (self.width * self.height * 3 // 2 + 255) // 256
        _checked(self.driver.cuLaunchKernel(self.function, blocks, 1, 1, 256, 1, 1, 0,
                                          stream.cuda_stream, arguments, None), "CUDA lens remapping")
        return self.output
