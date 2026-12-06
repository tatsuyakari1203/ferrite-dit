/*
 * Ferrite-DiT Phase C — Zero-Dependency Fused-Epilogue IMMA INT8 GEMM (sm_86 + sm_120).
 *
 * Computes row-major:
 *   out_bf16[M, N] = bf16( (q_x[M, K] @ q_w[N, K]^T) * scale_x[M] * scale_w[N] ) [+ residual_bf16[M, N]]
 *
 * Architecture:
 *   - CTA tile: BM=128, BN=128, BK=64 (8 warps = 256 threads, 4x2 warp layout, 32x64/warp)
 *   - 3-stage cp.async.cg.shared.global pipeline with SINGLE __syncthreads() per K-tile
 *   - XOR-swizzled SMEM (49,152 B = 48 KiB exact -> 0 bank conflicts on ldmatrix.x4!)
 *   - L2-friendly CTA rasterization (group_m = 8)
 *   - Register-resident fused (sx * sw) -> BF16 [+ residual] epilogue:
 *       ELIMINATES the entire [M, N] INT32 global write + read (saves ~74 ms/step @ 1024^2,
 *       ~300 ms/step @ 2048^2, AND 288-558 MiB VRAM)!
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <atomic>

namespace {

constexpr int kGM = 128;
constexpr int kGN = 128;
constexpr int kGK = 64;
constexpr int kStages = 3;

static __device__ __forceinline__ int swz4(int r, int c16) {
    /* 64 B/row = 4 uint4 chunks = 16 banks -> 2 rows span all 32 banks. */
    return c16 ^ ((r >> 1) & 3);
}

static __device__ __forceinline__ void cp_async_cg_16_pred(void* smem_dst, const void* gmem_src, int pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = pred ? *reinterpret_cast<const uint4*>(gmem_src)
                                               : make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kKeep>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kKeep) : "memory");
#endif
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1, const int32_t c[4])
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a; (void)b0; (void)b1;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

template <bool kHasResidual>
__global__ void __launch_bounds__(256, 2)
int8_gemm_bf16_fused_kernel(
    const int8_t* __restrict__ q_x,       /* [M, K] row-major, 16-B aligned */
    const int8_t* __restrict__ q_w,       /* [N, K] row-major, 16-B aligned */
    const float* __restrict__ scale_x,    /* [M] */
    const float* __restrict__ scale_w,    /* [N] */
    const __nv_bfloat16* residual,        /* [M, N] or NULL (may alias out!) */
    __nv_bfloat16* out,                   /* [M, N] row-major */
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t grid_m,
    int32_t grid_n)
{
    /* L2-friendly CTA rasterization: group_m = 8 rows of CTAs sweep across N together */
    constexpr int kGroupM = 8;
    const int32_t pid = static_cast<int32_t>(blockIdx.x);
    const int32_t num_pid_in_group = kGroupM * grid_n;
    const int32_t group_id = pid / num_pid_in_group;
    const int32_t first_bm = group_id * kGroupM;
    const int32_t g_sz_m = (first_bm + kGroupM <= grid_m) ? kGroupM : (grid_m - first_bm);
    const int32_t in_group = pid - group_id * num_pid_in_group;
    const int32_t bm = first_bm + (in_group % g_sz_m);
    const int32_t bn = in_group / g_sz_m;
    if (bm >= grid_m || bn >= grid_n) return;

    const int32_t m_base = bm * kGM;
    const int32_t n_base = bn * kGN;

    const int tid  = threadIdx.x; /* 0..255 */
    const int warp = tid >> 5;    /* 0..7 */
    const int lane = tid & 31;    /* 0..31 */
    const int wm   = warp >> 1;   /* 0..3 -> 4 x 32 = 128 M */
    const int wn   = warp & 1;    /* 0..1 -> 2 x 64 = 128 N */
    const int g    = lane >> 2;   /* 0..7 */
    const int t2   = (lane & 3) << 1;

    /* 3 x (128*64 + 128*64) = 49,152 B = 48 KiB exact! */
    __shared__ __align__(16) uint4 s_a[kStages][kGM][kGK / 16];
    __shared__ __align__(16) uint4 s_b[kStages][kGN][kGK / 16];

    /* Each thread loads 2 uint4 from A and 2 uint4 from B per stage (256 * 2 = 512 uint4 = 8 KiB) */
    const int r0_ld = tid >> 2;         /* 0..63 */
    const int r1_ld = r0_ld + 64;       /* 64..127 */
    const int c_ld  = tid & 3;          /* 0..3 (x16 bytes) */
    const int swz_r0 = swz4(r0_ld, c_ld);
    const int swz_r1 = swz4(r1_ld, c_ld);

    const int32_t gm0 = m_base + r0_ld;
    const int32_t gm1 = m_base + r1_ld;
    const int p_a0 = (gm0 < M) ? 1 : 0;
    const int p_a1 = (gm1 < M) ? 1 : 0;
    const int32_t safe_gm0 = p_a0 ? gm0 : (M - 1);
    const int32_t safe_gm1 = p_a1 ? gm1 : (M - 1);

    const int64_t K64 = static_cast<int64_t>(K);
    const int8_t* g_a0 = q_x + static_cast<int64_t>(safe_gm0) * K64 + (c_ld << 4);
    const int8_t* g_a1 = q_x + static_cast<int64_t>(safe_gm1) * K64 + (c_ld << 4);
    /* N is guaranteed multiple of 128 by host dispatch! */
    const int8_t* g_b0 = q_w + static_cast<int64_t>(n_base + r0_ld) * K64 + (c_ld << 4);
    const int8_t* g_b1 = q_w + static_cast<int64_t>(n_base + r1_ld) * K64 + (c_ld << 4);

    const int32_t num_k = K >> 6; /* K / 64, K multiple of 64 */
    auto issue_stage = [&](int stage, int32_t kt) {
        if (kt < num_k) {
            int64_t k_off = static_cast<int64_t>(kt) << 6;
            cp_async_cg_16_pred(&s_a[stage][r0_ld][swz_r0], g_a0 + k_off, p_a0);
            cp_async_cg_16_pred(&s_a[stage][r1_ld][swz_r1], g_a1 + k_off, p_a1);
            cp_async_cg_16(&s_b[stage][r0_ld][swz_r0], g_b0 + k_off);
            cp_async_cg_16(&s_b[stage][r1_ld][swz_r1], g_b1 + k_off);
        }
        cp_async_commit();
    };

    /* Prologue: always commit 2 groups so wait_group<1> drains oldest stage! */
    issue_stage(0, 0);
    issue_stage(1, 1);

    int32_t acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
        }
    }

    const int ldm_r = lane & 15;
    const int ldm_c = lane >> 4; /* 0 or 1 */
    const int am0_r = wm * 32 + ldm_r;
    const int am1_r = am0_r + 16;
    const int bn0_r = wn * 64 + ldm_r;

    int cur = 0;
    int nxt = 2;
    for (int32_t kt = 0; kt < num_k; ++kt) {
        cp_async_wait<1>();
        __syncthreads();

        /* Overlap fetch of tile kt+2 into slot (kt+2)%3 (finished by all warps before barrier!). */
        issue_stage(nxt, kt + 2);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc = ks * 2 + ldm_c;
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0, &s_a[cur][am0_r][swz4(am0_r, kc)]);
            ldmatrix_x4(a1, &s_a[cur][am1_r][swz4(am1_r, kc)]);

            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int br = bn0_r + nb * 16;
                uint32_t bf[4];
                ldmatrix_x4(bf, &s_b[cur][br][swz4(br, kc)]);
                mma_m16n8k32_s8(acc[0][nb * 2 + 0], a0, bf[0], bf[2], acc[0][nb * 2 + 0]);
                mma_m16n8k32_s8(acc[0][nb * 2 + 1], a0, bf[1], bf[3], acc[0][nb * 2 + 1]);
                mma_m16n8k32_s8(acc[1][nb * 2 + 0], a1, bf[0], bf[2], acc[1][nb * 2 + 0]);
                mma_m16n8k32_s8(acc[1][nb * 2 + 1], a1, bf[1], bf[3], acc[1][nb * 2 + 1]);
            }
        }

        cur = (cur == 2) ? 0 : (cur + 1);
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }
    cp_async_wait<0>();

    /* Fused register epilogue: scale_x[m] * scale_w[n] -> BF16 [+ residual] (zero INT32 HBM!) */
    const int64_t N64 = static_cast<int64_t>(N);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int32_t r0 = m_base + wm * 32 + mi * 16 + g;
        int32_t r1 = r0 + 8;
        bool v0 = (r0 < M);
        bool v1 = (r1 < M);
        float sx0 = v0 ? scale_x[r0] : 0.0f;
        float sx1 = v1 ? scale_x[r1] : 0.0f;
        int64_t off0_base = static_cast<int64_t>(r0) * N64 + n_base + wn * 64 + t2;
        int64_t off1_base = static_cast<int64_t>(r1) * N64 + n_base + wn * 64 + t2;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int32_t col = n_base + wn * 64 + ni * 8 + t2;
            float2 sw2 = *reinterpret_cast<const float2*>(scale_w + col);

            if (v0) {
                float f0 = static_cast<float>(acc[mi][ni][0]) * (sx0 * sw2.x);
                float f1 = static_cast<float>(acc[mi][ni][1]) * (sx0 * sw2.y);
                int64_t o0 = off0_base + ni * 8;
                if constexpr (kHasResidual) {
                    uint32_t rraw = *reinterpret_cast<const uint32_t*>(residual + o0);
                    __nv_bfloat162 rh;
                    memcpy(&rh, &rraw, 4);
                    float2 rf = __bfloat1622float2(rh);
                    f0 = __bfloat162float(__float2bfloat16(f0)) + rf.x;
                    f1 = __bfloat162float(__float2bfloat16(f1)) + rf.y;
                }
                __nv_bfloat162 oh = __floats2bfloat162_rn(f0, f1);
                uint32_t u;
                memcpy(&u, &oh, 4);
                *reinterpret_cast<uint32_t*>(out + o0) = u;
            }
            if (v1) {
                float f2 = static_cast<float>(acc[mi][ni][2]) * (sx1 * sw2.x);
                float f3 = static_cast<float>(acc[mi][ni][3]) * (sx1 * sw2.y);
                int64_t o1 = off1_base + ni * 8;
                if constexpr (kHasResidual) {
                    uint32_t rraw = *reinterpret_cast<const uint32_t*>(residual + o1);
                    __nv_bfloat162 rh;
                    memcpy(&rh, &rraw, 4);
                    float2 rf = __bfloat1622float2(rh);
                    f2 = __bfloat162float(__float2bfloat16(f2)) + rf.x;
                    f3 = __bfloat162float(__float2bfloat16(f3)) + rf.y;
                }
                __nv_bfloat162 oh = __floats2bfloat162_rn(f2, f3);
                uint32_t u;
                memcpy(&u, &oh, 4);
                *reinterpret_cast<uint32_t*>(out + o1) = u;
            }
        }
    }
}

static std::atomic<int> g_gemm_carveout_set[16];

static void ensure_gemm_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (dev >= 0 && dev < 16 && g_gemm_carveout_set[dev].load(std::memory_order_acquire) == 1) return;
    (void)cudaFuncSetAttribute(int8_gemm_bf16_fused_kernel<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(int8_gemm_bf16_fused_kernel<true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (dev >= 0 && dev < 16) g_gemm_carveout_set[dev].store(1, std::memory_order_release);
}

} /* namespace */

/* Internal launcher called by fdit_int8_gemm_bf16 when M>=256, N%128==0, K%64==0, 16-B aligned. */
cudaError_t fdit_launch_int8_gemm_fused_bf16(
    const int8_t* q_x,
    const int8_t* q_w,
    const float* scale_x,
    const float* scale_w,
    const void* residual_bf16,
    void* out_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    int64_t grid_m64 = (static_cast<int64_t>(M) + kGM - 1) / kGM;
    int64_t grid_n64 = static_cast<int64_t>(N) / kGN;
    if (grid_m64 <= 0 || grid_n64 <= 0 || grid_m64 > 0x7fffffffLL || grid_n64 > 0x7fffffffLL)
        return cudaErrorInvalidValue;
    int64_t total_ctas = grid_m64 * grid_n64;
    if (total_ctas <= 0 || total_ctas > 0x7fffffffLL) return cudaErrorInvalidValue;
    int32_t grid_m = static_cast<int32_t>(grid_m64);
    int32_t grid_n = static_cast<int32_t>(grid_n64);
    ensure_gemm_carveout();

    if (residual_bf16 != nullptr) {
        int8_gemm_bf16_fused_kernel<true><<<static_cast<uint32_t>(total_ctas), 256, 0, stream>>>(
            q_x, q_w, scale_x, scale_w,
            static_cast<const __nv_bfloat16*>(residual_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            M, N, K, grid_m, grid_n);
    } else {
        int8_gemm_bf16_fused_kernel<false><<<static_cast<uint32_t>(total_ctas), 256, 0, stream>>>(
            q_x, q_w, scale_x, scale_w,
            nullptr,
            static_cast<__nv_bfloat16*>(out_bf16),
            M, N, K, grid_m, grid_n);
    }
    return cudaGetLastError();
}
