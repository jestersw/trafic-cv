#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

template <typename T>
__device__ __forceinline__ T cast_out(float v);

template <>
__device__ __forceinline__ float cast_out<float>(float v) { return v; }

template <>
__device__ __forceinline__ __half cast_out<__half>(float v) { return __float2half(v); }

template <typename T>
__global__ void letterbox_kernel(
    const uint8_t* __restrict__ src, T* __restrict__ dst,
    int sh, int sw, int size, int nh, int nw, int top, int left,
    float scale_x, float scale_y, float pad) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int b = blockIdx.z;
  if (x >= size || y >= size) return;
  const int plane = size * size;
  const int o = y * size + x;
  const uint8_t* img = src + (size_t)b * sh * sw * 3;
  T* out = dst + (size_t)b * 3 * plane;
  const int rx = x - left;
  const int ry = y - top;
  float c0 = pad, c1 = pad, c2 = pad;
  if (rx >= 0 && ry >= 0 && rx < nw && ry < nh) {
    float fx = fmaxf((rx + 0.5f) * scale_x - 0.5f, 0.0f);
    float fy = fmaxf((ry + 0.5f) * scale_y - 0.5f, 0.0f);
    const int x0 = min((int)fx, sw - 1);
    const int y0 = min((int)fy, sh - 1);
    const int x1 = min(x0 + 1, sw - 1);
    const int y1 = min(y0 + 1, sh - 1);
    const float ax = fminf(fx - x0, 1.0f);
    const float ay = fminf(fy - y0, 1.0f);
    const uint8_t* p00 = img + (y0 * sw + x0) * 3;
    const uint8_t* p01 = img + (y0 * sw + x1) * 3;
    const uint8_t* p10 = img + (y1 * sw + x0) * 3;
    const uint8_t* p11 = img + (y1 * sw + x1) * 3;
    float v[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float top_row = p00[c] + ax * (p01[c] - p00[c]);
      const float bot_row = p10[c] + ax * (p11[c] - p10[c]);
      v[c] = top_row + ay * (bot_row - top_row);
    }
    c0 = v[2];
    c1 = v[1];
    c2 = v[0];
  }
  const float k = 1.0f / 255.0f;
  out[o] = cast_out<T>(c0 * k);
  out[plane + o] = cast_out<T>(c1 * k);
  out[2 * plane + o] = cast_out<T>(c2 * k);
}

torch::Tensor letterbox(torch::Tensor src, int64_t size, int64_t nh, int64_t nw, int64_t top,
                        int64_t left, double pad, bool half) {
  TORCH_CHECK(src.is_cuda(), "src must be a CUDA tensor");
  TORCH_CHECK(src.scalar_type() == torch::kUInt8, "src must be uint8");
  TORCH_CHECK(src.dim() == 4 && src.size(3) == 3, "src must be (B, H, W, 3)");
  src = src.contiguous();
  const int bsz = src.size(0), sh = src.size(1), sw = src.size(2);
  auto dst = torch::empty({bsz, 3, size, size},
                          src.options().dtype(half ? torch::kHalf : torch::kFloat));
  const dim3 block(32, 8);
  const dim3 grid((size + block.x - 1) / block.x, (size + block.y - 1) / block.y, bsz);
  const float sx = (float)sw / (float)nw;
  const float sy = (float)sh / (float)nh;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (half) {
    letterbox_kernel<__half><<<grid, block, 0, stream>>>(
        src.data_ptr<uint8_t>(), reinterpret_cast<__half*>(dst.data_ptr<at::Half>()),
        sh, sw, size, nh, nw, top, left, sx, sy, (float)pad);
  } else {
    letterbox_kernel<float><<<grid, block, 0, stream>>>(
        src.data_ptr<uint8_t>(), dst.data_ptr<float>(),
        sh, sw, size, nh, nw, top, left, sx, sy, (float)pad);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("letterbox", &letterbox, "fused letterbox + BGR->RGB + /255 + HWC->CHW");
}
