// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

#include "fastmedoid_cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FM_BLOCK 256
#define FM_M_BLK 4096
#define FM_CV_REF_BLK 256

struct FmCudaCtx {
    size_t n;
    size_t d;
    int metric_code;
    int precision_mode;
    int use_f64;
    double cancel_thr;

    cublasHandle_t cublas;

    /* Resident feature data on GPU */
    float* d_x_f32;       /* n * d (f32 modes) */
    float* d_s_f32;       /* n (L2/SqL2 in f32 modes) */
    double* d_x_f64;      /* n * d (FM_PREC_F64 only) */
    double* d_s_f64;      /* n (L2/SqL2 in FM_PREC_F64 only) */
    uint8_t* d_zero_mask; /* n (Cosine only) */
    double* d_x_raw_f64;  /* n * d (uploaded upfront or lazily on Higham repair in f32 modes) */
    int raw_f64_uploaded;
    int raw_f64_oom;

    /* Reusable scratch buffers */
    float* d_a_f32;
    size_t cap_a_f32;
    float* d_b_f32;
    size_t cap_b_f32;
    double* d_a_f64;
    size_t cap_a_f64;
    double* d_b_f64;
    size_t cap_b_f64;
    float* d_tile_f32;
    size_t cap_tile_f32;
    double* d_tile_f64;
    size_t cap_tile_f64;

    int32_t* d_idx_a;
    size_t cap_idx_a;
    int32_t* d_idx_b;
    size_t cap_idx_b;

    int32_t* d_flag_r;
    size_t cap_flag_r;
    int32_t* d_flag_c;
    size_t cap_flag_c;
    int32_t* d_flag_count;

    /* Auxiliary buffers for nearest_two / swap / cv / dualbridge */
    int32_t* d_n1;
    size_t cap_n1;
    int32_t* d_n2;
    size_t cap_n2;
    double* d_d1;
    size_t cap_d1;
    double* d_d2;
    size_t cap_d2;
    double* d_weights;
    size_t cap_weights;

    double* d_rem_losses;
    size_t cap_rem;
    double* d_deltas;
    size_t cap_deltas;
    double* d_dxc;
    size_t cap_dxc;

    double* d_ref_d1;
    size_t cap_ref_d1;
    double* d_ref_d2;
    size_t cap_ref_d2;
    double* d_ref_alpha;
    size_t cap_ref_alpha;
    int32_t* d_ref_n1;
    size_t cap_ref_n1;

    double* d_sn;
    size_t cap_sn;
    double* d_qn;
    size_t cap_qn;
    double* d_so;
    size_t cap_so;
    double* d_qo;
    size_t cap_qo;

    double* d_w_core;
    size_t cap_w_core;
    double* d_lam;
    size_t cap_lam;
    double* d_out_c;
    size_t cap_out_c;

    int32_t* d_prop_off;
    int32_t* d_prop_cols;
    double* d_prop_tds;
    size_t cap_prop_off;
    size_t cap_prop_cols;
    size_t cap_prop_tds;
};

template <typename T>
static int ensure_buf(T** ptr, size_t* cap, size_t needed) {
    if (needed == 0) return FM_CUDA_OK;
    if (*cap >= needed && *ptr != nullptr) return FM_CUDA_OK;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc_elems = needed + (needed >> 2);
    if (alloc_elems < needed) alloc_elems = needed;
    cudaError_t err = cudaMalloc((void**)ptr, alloc_elems * sizeof(T));
    if (err != cudaSuccess) {
        err = cudaMalloc((void**)ptr, needed * sizeof(T));
        if (err != cudaSuccess) {
            cudaGetLastError();
            return FM_CUDA_ERR_OOM;
        }
        *cap = needed;
        return FM_CUDA_OK;
    }
    *cap = alloc_elems;
    return FM_CUDA_OK;
}

static int ensure_raw_f64(FmCudaCtx* ctx, const double* x_raw_f64) {
    if (ctx->raw_f64_uploaded && ctx->d_x_raw_f64 != nullptr) return FM_CUDA_OK;
    if (ctx->raw_f64_oom || x_raw_f64 == nullptr) return FM_CUDA_ERR_OOM;

    size_t bytes = ctx->n * ctx->d * sizeof(double);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        ctx->raw_f64_oom = 1;
        return FM_CUDA_ERR_OOM;
    }
    if (bytes > (free_b / 2)) {
        ctx->raw_f64_oom = 1;
        return FM_CUDA_ERR_OOM;
    }
    if (cudaMalloc((void**)&ctx->d_x_raw_f64, bytes) != cudaSuccess) {
        cudaGetLastError();
        ctx->d_x_raw_f64 = nullptr;
        ctx->raw_f64_oom = 1;
        return FM_CUDA_ERR_OOM;
    }
    if (cudaMemcpy(ctx->d_x_raw_f64, x_raw_f64, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(ctx->d_x_raw_f64);
        ctx->d_x_raw_f64 = nullptr;
        ctx->raw_f64_oom = 1;
        return FM_CUDA_ERR_CUDA;
    }
    ctx->raw_f64_uploaded = 1;
    return FM_CUDA_OK;
}

/* ============================================================================
 * CUDA Kernels (sm_89)
 * ========================================================================== */

__global__ void k_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    size_t m,
    size_t d,
    float* __restrict__ dst
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * d;
    if (tid >= total) return;
    size_t r = tid / d;
    size_t u = tid - r * d;
    int32_t g = idx[r];
    dst[tid] = src[(size_t)g * d + u];
}

__global__ void k_gather_rows_f64(
    const double* __restrict__ src,
    const int32_t* __restrict__ idx,
    size_t m,
    size_t d,
    double* __restrict__ dst
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * d;
    if (tid >= total) return;
    size_t r = tid / d;
    size_t u = tid - r * d;
    int32_t g = idx[r];
    dst[tid] = src[(size_t)g * d + u];
}

__global__ void k_epilogue_and_flag(
    const float* __restrict__ tile_f32,
    const float* __restrict__ s_f32,
    const uint8_t* __restrict__ zero_mask,
    const int32_t* __restrict__ rows,
    size_t row_offset,
    const int32_t* __restrict__ cols,
    size_t col_offset,
    size_t m,
    size_t b,
    int metric_code,
    int repair_enabled,
    double cancel_thr,
    size_t max_flags,
    double* __restrict__ tile_f64,
    int32_t* __restrict__ flag_r,
    int32_t* __restrict__ flag_c,
    int32_t* __restrict__ flag_count
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * b;
    if (tid >= total) return;
    size_t ri = tid / b;
    size_t cj = tid - ri * b;

    int32_t r = rows ? rows[ri] : (int32_t)(row_offset + ri);
    int32_t c = cols ? cols[cj] : (int32_t)(col_offset + cj);

    if (r == c) {
        tile_f64[tid] = 0.0;
        return;
    }

    if (metric_code == FM_METRIC_COSINE) {
        uint8_t zr = zero_mask[r];
        uint8_t zc = zero_mask[c];
        if (zr || zc) {
            tile_f64[tid] = (zr && zc) ? 0.0 : 1.0;
            return;
        }
        double dot = (double)tile_f32[tid];
        if (dot > 1.0) dot = 1.0;
        if (dot < -1.0) dot = -1.0;
        double dc = 1.0 - dot;
        if (dc < 0.0) dc = 0.0;
        if (dc > 2.0) dc = 2.0;
        if (repair_enabled && (!isfinite(dc) || dc <= 1e-3)) {
            int32_t pos = atomicAdd(flag_count, 1);
            if ((size_t)pos < max_flags) {
                flag_r[pos] = (int32_t)ri;
                flag_c[pos] = (int32_t)cj;
            }
        }
        tile_f64[tid] = dc;
    } else {
        double sr = (double)s_f32[r];
        double sc = (double)s_f32[c];
        double sum_s = sr + sc;
        double g = (double)tile_f32[tid];
        double d2 = sum_s - 2.0 * g;
        if (d2 < 0.0) d2 = 0.0;
        if (repair_enabled && (!isfinite(d2) || !isfinite(sum_s) || d2 <= cancel_thr * sum_s)) {
            int32_t pos = atomicAdd(flag_count, 1);
            if ((size_t)pos < max_flags) {
                flag_r[pos] = (int32_t)ri;
                flag_c[pos] = (int32_t)cj;
            }
        }
        tile_f64[tid] = (metric_code == FM_METRIC_SQEUCLIDEAN) ? d2 : sqrt(d2);
    }
}

__global__ void k_epilogue_and_flag_f64(
    double* __restrict__ tile_f64,
    const double* __restrict__ s_f64,
    const uint8_t* __restrict__ zero_mask,
    const int32_t* __restrict__ rows,
    size_t row_offset,
    const int32_t* __restrict__ cols,
    size_t col_offset,
    size_t m,
    size_t b,
    int metric_code,
    double cancel_thr,
    size_t max_flags,
    int32_t* __restrict__ flag_r,
    int32_t* __restrict__ flag_c,
    int32_t* __restrict__ flag_count
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = m * b;
    if (tid >= total) return;
    size_t ri = tid / b;
    size_t cj = tid - ri * b;

    int32_t r = rows ? rows[ri] : (int32_t)(row_offset + ri);
    int32_t c = cols ? cols[cj] : (int32_t)(col_offset + cj);

    if (r == c) {
        tile_f64[tid] = 0.0;
        return;
    }

    if (metric_code == FM_METRIC_COSINE) {
        uint8_t zr = zero_mask[r];
        uint8_t zc = zero_mask[c];
        if (zr || zc) {
            tile_f64[tid] = (zr && zc) ? 0.0 : 1.0;
            return;
        }
        double dot = tile_f64[tid];
        if (dot > 1.0) dot = 1.0;
        if (dot < -1.0) dot = -1.0;
        double dc = 1.0 - dot;
        if (dc < 0.0) dc = 0.0;
        if (dc > 2.0) dc = 2.0;
        if (!isfinite(dc) || dc <= 1e-3) {
            int32_t pos = atomicAdd(flag_count, 1);
            if ((size_t)pos < max_flags) {
                flag_r[pos] = (int32_t)ri;
                flag_c[pos] = (int32_t)cj;
            }
        }
        tile_f64[tid] = dc;
    } else {
        double sr = s_f64[r];
        double sc = s_f64[c];
        double sum_s = sr + sc;
        double g = tile_f64[tid];
        double d2 = sum_s - 2.0 * g;
        if (d2 < 0.0) d2 = 0.0;
        if (!isfinite(d2) || !isfinite(sum_s) || d2 <= cancel_thr * sum_s) {
            int32_t pos = atomicAdd(flag_count, 1);
            if ((size_t)pos < max_flags) {
                flag_r[pos] = (int32_t)ri;
                flag_c[pos] = (int32_t)cj;
            }
        }
        tile_f64[tid] = (metric_code == FM_METRIC_SQEUCLIDEAN) ? d2 : sqrt(d2);
    }
}

__global__ void k_sparse_f64_repair(
    const double* __restrict__ x_raw_f64,
    const int32_t* __restrict__ rows,
    size_t row_offset,
    const int32_t* __restrict__ cols,
    size_t col_offset,
    size_t b,
    size_t d,
    int metric_code,
    const int32_t* __restrict__ flag_r,
    const int32_t* __restrict__ flag_c,
    int32_t n_flags,
    double* __restrict__ tile_f64
) {
    int fid = blockIdx.x;
    if (fid >= n_flags) return;
    int lane = threadIdx.x & 31;
    int32_t ri = flag_r[fid];
    int32_t cj = flag_c[fid];
    int32_t r = rows ? rows[ri] : (int32_t)(row_offset + (size_t)ri);
    int32_t c = cols ? cols[cj] : (int32_t)(col_offset + (size_t)cj);

    const double* xr = x_raw_f64 + (size_t)r * d;
    const double* xc = x_raw_f64 + (size_t)c * d;
    double acc = 0.0;
    for (size_t u = (size_t)lane; u < d; u += 32) {
        double diff = xr[u] - xc[u];
        acc += diff * diff;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }
    if (lane == 0) {
        double sq = (acc < 0.0) ? 0.0 : acc;
        double val;
        if (metric_code == FM_METRIC_COSINE) {
            val = fmin(2.0, fmax(0.0, 0.5 * sq));
        } else {
            val = (metric_code == FM_METRIC_SQEUCLIDEAN) ? sq : sqrt(sq);
        }
        tile_f64[(size_t)ri * b + (size_t)cj] = val;
    }
}

__device__ __forceinline__ void insert_slot(
    double& d1, int32_t& s1, double& d2, int32_t& s2, double vd, int32_t vs
) {
    if (vs < 0) return;
    if (vd < d1 || (vd == d1 && vs < s1)) {
        d2 = d1;
        s2 = s1;
        d1 = vd;
        s1 = vs;
    } else if (vd < d2 || (vd == d2 && vs < s2)) {
        d2 = vd;
        s2 = vs;
    }
}

/* 1 warp (32 threads) per row; coalesced across slot = 0..k-1 */
__global__ void k_nearest_two_rows(
    const double* __restrict__ tile_f64,
    size_t m_len,
    size_t k,
    size_t row_offset,
    int32_t* __restrict__ out_n1,
    int32_t* __restrict__ out_n2,
    double* __restrict__ out_d1,
    double* __restrict__ out_d2
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if ((size_t)warp_id >= m_len) return;

    const double* row = tile_f64 + (size_t)warp_id * k;
    double bd1 = INFINITY;
    double bd2 = INFINITY;
    int32_t bs1 = -1;
    int32_t bs2 = -1;

    for (size_t s = (size_t)lane; s < k; s += 32) {
        insert_slot(bd1, bs1, bd2, bs2, row[s], (int32_t)s);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        double od1 = __shfl_down_sync(0xffffffff, bd1, offset);
        int32_t os1 = __shfl_down_sync(0xffffffff, bs1, offset);
        double od2 = __shfl_down_sync(0xffffffff, bd2, offset);
        int32_t os2 = __shfl_down_sync(0xffffffff, bs2, offset);
        insert_slot(bd1, bs1, bd2, bs2, od1, os1);
        insert_slot(bd1, bs1, bd2, bs2, od2, os2);
    }

    if (lane == 0) {
        size_t o = row_offset + (size_t)warp_id;
        out_n1[o] = (bs1 >= 0) ? bs1 : 0;
        out_d1[o] = bd1;
        out_n2[o] = (bs2 >= 0) ? bs2 : 0;
        out_d2[o] = bd2;
    }
}

/* Grid: (b, n_row_tiles), Block: 256. Dynamic shared mem: k * sizeof(double) when k <= 2048. */
__global__ void k_batched_swap_reduce(
    const double* __restrict__ tile_f64,
    size_t row_offset,
    size_t m_len,
    size_t b,
    size_t k,
    const int32_t* __restrict__ n1,
    const double* __restrict__ d1,
    const double* __restrict__ d2,
    const double* __restrict__ weights,
    double* __restrict__ d_deltas,
    double* __restrict__ d_dxc
) {
    extern __shared__ double sh_slots[];
    size_t j = blockIdx.x;
    if (j >= b) return;

    int tid = threadIdx.x;
    int use_shmem = (k <= 2048);
    if (use_shmem) {
        for (size_t s = (size_t)tid; s < k; s += blockDim.x) {
            sh_slots[s] = 0.0;
        }
        __syncthreads();
    }

    size_t total_threads_y = (size_t)gridDim.y * blockDim.x;
    size_t start_ri = (size_t)blockIdx.y * blockDim.x + (size_t)tid;

    double local_dxc = 0.0;
    for (size_t ri = start_ri; ri < m_len; ri += total_threads_y) {
        size_t o = row_offset + ri;
        double w_o = weights[o];
        if (w_o == 0.0) continue;
        double d_oc = tile_f64[ri * b + j];
        double d1_o = d1[o];
        double d2_o = d2[o];
        int32_t own = n1[o];
        if (d_oc < d1_o) {
            local_dxc += w_o * (d_oc - d1_o);
            double term = w_o * (d1_o - d2_o);
            if (use_shmem) {
                atomicAdd(&sh_slots[own], term);
            } else {
                atomicAdd(&d_deltas[j * k + (size_t)own], term);
            }
        } else if (d_oc < d2_o) {
            double term = w_o * (d_oc - d2_o);
            if (use_shmem) {
                atomicAdd(&sh_slots[own], term);
            } else {
                atomicAdd(&d_deltas[j * k + (size_t)own], term);
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_dxc += __shfl_down_sync(0xffffffff, local_dxc, offset);
    }
    __shared__ double warp_dxc[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) warp_dxc[wid] = local_dxc;
    __syncthreads();
    if (wid == 0) {
        int n_warps = blockDim.x >> 5;
        double v = (lane < n_warps) ? warp_dxc[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0 && v != 0.0) {
            atomicAdd(&d_dxc[j], v);
        }
    }

    if (use_shmem) {
        __syncthreads();
        for (size_t s = (size_t)tid; s < k; s += blockDim.x) {
            double v = sh_slots[s];
            if (v != 0.0) {
                atomicAdd(&d_deltas[j * k + s], v);
            }
        }
    }
}

__global__ void k_finalize_batched_deltas(
    size_t b,
    size_t k,
    const double* __restrict__ d_rem_losses,
    const double* __restrict__ d_dxc,
    double* __restrict__ d_deltas
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= b * k) return;
    size_t j = tid / k;
    size_t s = tid - j * k;
    d_deltas[tid] += d_rem_losses[s] + d_dxc[j];
}

/* 1 block per candidate j in [0..c_len). tile_f64 is [c_len, m_ref] row-major (coalesced!).
 * Dynamic shared mem: 2 * k * sizeof(double) when k <= 2048. */
__global__ void k_cv_epoch_reduce(
    const double* __restrict__ tile_f64,
    size_t c_offset,
    size_t c_len,
    size_t m_ref,
    size_t k,
    const double* __restrict__ d1_ref,
    const double* __restrict__ d2_ref,
    const double* __restrict__ a_ref,
    const int32_t* __restrict__ n1_ref,
    int use_cv,
    double* __restrict__ d_sn,
    double* __restrict__ d_qn,
    double* __restrict__ d_so,
    double* __restrict__ d_qo
) {
    extern __shared__ double sh_cv[];
    size_t j = blockIdx.x;
    if (j >= c_len) return;

    int tid = threadIdx.x;
    int use_shmem = (k <= 2048);
    double* sh_so = sh_cv;
    double* sh_qo = sh_cv + k;
    if (use_shmem) {
        for (size_t s = (size_t)tid; s < k; s += blockDim.x) {
            sh_so[s] = 0.0;
            sh_qo[s] = 0.0;
        }
        __syncthreads();
    }

    size_t cg_idx = c_offset + j;
    const double* row_d = tile_f64 + j * m_ref;
    double acc_sn = 0.0;
    double acc_qn = 0.0;

    for (size_t r = (size_t)tid; r < m_ref; r += blockDim.x) {
        double a_r = a_ref[r];
        if (a_r == 0.0) continue;
        double d_oc = row_d[r];
        double d1_r = d1_ref[r];
        double d2_r = d2_ref[r];
        int32_t s = n1_ref[r];
        if (use_cv) {
            if (d_oc < d1_r) {
                double z_non = a_r * (d_oc - d1_r);
                double d_own = a_r * (d1_r - d2_r);
                acc_sn += z_non;
                acc_qn += z_non * z_non;
                double q_term = d_own * (2.0 * z_non + d_own);
                if (use_shmem) {
                    atomicAdd(&sh_so[s], d_own);
                    atomicAdd(&sh_qo[s], q_term);
                } else {
                    atomicAdd(&d_so[cg_idx * k + (size_t)s], d_own);
                    atomicAdd(&d_qo[cg_idx * k + (size_t)s], q_term);
                }
            } else if (d_oc < d2_r) {
                double d_own = a_r * (d_oc - d2_r);
                double q_term = d_own * d_own;
                if (use_shmem) {
                    atomicAdd(&sh_so[s], d_own);
                    atomicAdd(&sh_qo[s], q_term);
                } else {
                    atomicAdd(&d_so[cg_idx * k + (size_t)s], d_own);
                    atomicAdd(&d_qo[cg_idx * k + (size_t)s], q_term);
                }
            }
        } else {
            if (d_oc < d1_r) {
                double z_non = a_r * (d_oc - d1_r);
                acc_sn += z_non;
                acc_qn += z_non * z_non;
            } else {
                double d_own = a_r * (fmin(d_oc, d2_r) - d1_r);
                if (d_own != 0.0) {
                    double q_term = d_own * d_own;
                    if (use_shmem) {
                        atomicAdd(&sh_so[s], d_own);
                        atomicAdd(&sh_qo[s], q_term);
                    } else {
                        atomicAdd(&d_so[cg_idx * k + (size_t)s], d_own);
                        atomicAdd(&d_qo[cg_idx * k + (size_t)s], q_term);
                    }
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_sn += __shfl_down_sync(0xffffffff, acc_sn, offset);
        acc_qn += __shfl_down_sync(0xffffffff, acc_qn, offset);
    }
    __shared__ double warp_sn[32];
    __shared__ double warp_qn[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        warp_sn[wid] = acc_sn;
        warp_qn[wid] = acc_qn;
    }
    __syncthreads();
    if (wid == 0) {
        int n_warps = blockDim.x >> 5;
        double vsn = (lane < n_warps) ? warp_sn[lane] : 0.0;
        double vqn = (lane < n_warps) ? warp_qn[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            vsn += __shfl_down_sync(0xffffffff, vsn, offset);
            vqn += __shfl_down_sync(0xffffffff, vqn, offset);
        }
        if (lane == 0) {
            d_sn[cg_idx] += vsn;
            d_qn[cg_idx] += vqn;
        }
    }
    if (use_shmem) {
        __syncthreads();
        for (size_t s = (size_t)tid; s < k; s += blockDim.x) {
            if (sh_so[s] != 0.0) d_so[cg_idx * k + s] += sh_so[s];
            if (sh_qo[s] != 0.0) d_qo[cg_idx * k + s] += sh_qo[s];
        }
    }
}

/* 1 thread per column j in [0..c_len); tile_f64 is [m, c_len] row-major (100% coalesced). */
__global__ void k_lagrangian_col_reduce(
    const double* __restrict__ tile_f64,
    size_t m,
    size_t c_len,
    size_t col_offset,
    const double* __restrict__ w_core,
    const double* __restrict__ lam,
    double* __restrict__ out_c
) {
    size_t cj = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cj >= c_len) return;
    double sum = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double v = w_core[i] * tile_f64[i * c_len + cj] - lam[i];
        if (v < 0.0) sum += v;
    }
    out_c[col_offset + cj] = sum;
}

__global__ void k_eval_union_td(
    const double* __restrict__ tile_f64,
    size_t row_offset,
    size_t m_len,
    size_t u_len,
    const double* __restrict__ weights,
    const int32_t* __restrict__ prop_off,
    const int32_t* __restrict__ prop_cols,
    size_t p_len,
    double* __restrict__ out_tds
) {
    size_t ri = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double w_o = (ri < m_len) ? weights[row_offset + ri] : 0.0;
    const double* row_t = (ri < m_len) ? (tile_f64 + ri * u_len) : nullptr;
    int lane = threadIdx.x & 31;

    for (size_t pi = 0; pi < p_len; ++pi) {
        double contrib = 0.0;
        if (ri < m_len && w_o != 0.0) {
            int32_t s = prop_off[pi];
            int32_t e = prop_off[pi + 1];
            double mn = INFINITY;
            for (int32_t idx = s; idx < e; ++idx) {
                double dv = row_t[prop_cols[idx]];
                if (dv < mn) mn = dv;
            }
            contrib = w_o * mn;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            contrib += __shfl_down_sync(0xffffffff, contrib, offset);
        }
        if (lane == 0 && contrib != 0.0) {
            atomicAdd(&out_tds[pi], contrib);
        }
    }
}

/* ============================================================================
 * Shared Tile Distance Helper: computes [m_len, b_len] row-major in ctx->d_tile_f64
 * ========================================================================== */
static int eval_tile_gpu(
    FmCudaCtx* ctx,
    const int32_t* d_rows,
    size_t row_offset,
    size_t m_len,
    const int32_t* d_cols,
    size_t col_offset,
    size_t b_len,
    int metric_code,
    const double* x_raw_f64
) {
    if (m_len == 0 || b_len == 0) return FM_CUDA_OK;
    int rc;

    size_t tile_elems = m_len * b_len;
    rc = ensure_buf(&ctx->d_tile_f64, &ctx->cap_tile_f64, tile_elems);
    if (rc != FM_CUDA_OK) return rc;

    size_t max_flags = (tile_elems / 4) + 16;
    rc = ensure_buf(&ctx->d_flag_r, &ctx->cap_flag_r, max_flags);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_flag_c, &ctx->cap_flag_c, max_flags);
    if (rc != FM_CUDA_OK) return rc;

    if (ctx->use_f64) {
        const double* a_ptr;
        if (d_rows != nullptr) {
            rc = ensure_buf(&ctx->d_a_f64, &ctx->cap_a_f64, m_len * ctx->d);
            if (rc != FM_CUDA_OK) return rc;
            size_t tot = m_len * ctx->d;
            int grid = (int)((tot + FM_BLOCK - 1) / FM_BLOCK);
            k_gather_rows_f64<<<grid, FM_BLOCK>>>(ctx->d_x_f64, d_rows, m_len, ctx->d, ctx->d_a_f64);
            a_ptr = ctx->d_a_f64;
        } else {
            a_ptr = ctx->d_x_f64 + row_offset * ctx->d;
        }

        const double* b_ptr;
        if (d_cols != nullptr) {
            rc = ensure_buf(&ctx->d_b_f64, &ctx->cap_b_f64, b_len * ctx->d);
            if (rc != FM_CUDA_OK) return rc;
            size_t tot = b_len * ctx->d;
            int grid = (int)((tot + FM_BLOCK - 1) / FM_BLOCK);
            k_gather_rows_f64<<<grid, FM_BLOCK>>>(ctx->d_x_f64, d_cols, b_len, ctx->d, ctx->d_b_f64);
            b_ptr = ctx->d_b_f64;
        } else {
            b_ptr = ctx->d_x_f64 + col_offset * ctx->d;
        }

        double alpha_d = 1.0;
        double beta_d = 0.0;
        cublasStatus_t cb = cublasDgemm(
            ctx->cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            (int)b_len,
            (int)m_len,
            (int)ctx->d,
            &alpha_d,
            b_ptr,
            (int)ctx->d,
            a_ptr,
            (int)ctx->d,
            &beta_d,
            ctx->d_tile_f64,
            (int)b_len
        );
        if (cb != CUBLAS_STATUS_SUCCESS) return FM_CUDA_ERR_CUBLAS;

        if (cudaMemsetAsync(ctx->d_flag_count, 0, sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            return FM_CUDA_ERR_CUDA;
        }

        int grid_e = (int)((tile_elems + FM_BLOCK - 1) / FM_BLOCK);
        k_epilogue_and_flag_f64<<<grid_e, FM_BLOCK>>>(
            ctx->d_tile_f64,
            ctx->d_s_f64,
            ctx->d_zero_mask,
            d_rows,
            row_offset,
            d_cols,
            col_offset,
            m_len,
            b_len,
            metric_code,
            ctx->cancel_thr,
            max_flags,
            ctx->d_flag_r,
            ctx->d_flag_c,
            ctx->d_flag_count
        );

        int32_t n_flags = 0;
        if (cudaMemcpy(&n_flags, ctx->d_flag_count, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return FM_CUDA_ERR_CUDA;
        }
        if (n_flags > 0) {
            if ((tile_elems >= 16 && (size_t)n_flags * 4 > tile_elems) || (size_t)n_flags > max_flags) {
                return FM_CUDA_ERR_HIGH_REPAIR;
            }
            k_sparse_f64_repair<<<n_flags, 32>>>(
                ctx->d_x_f64,
                d_rows,
                row_offset,
                d_cols,
                col_offset,
                b_len,
                ctx->d,
                metric_code,
                ctx->d_flag_r,
                ctx->d_flag_c,
                n_flags,
                ctx->d_tile_f64
            );
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return FM_CUDA_ERR_CUDA;
        return FM_CUDA_OK;
    }

    const float* a_ptr;
    if (d_rows != nullptr) {
        rc = ensure_buf(&ctx->d_a_f32, &ctx->cap_a_f32, m_len * ctx->d);
        if (rc != FM_CUDA_OK) return rc;
        size_t tot = m_len * ctx->d;
        int grid = (int)((tot + FM_BLOCK - 1) / FM_BLOCK);
        k_gather_rows_f32<<<grid, FM_BLOCK>>>(ctx->d_x_f32, d_rows, m_len, ctx->d, ctx->d_a_f32);
        a_ptr = ctx->d_a_f32;
    } else {
        a_ptr = ctx->d_x_f32 + row_offset * ctx->d;
    }

    const float* b_ptr;
    if (d_cols != nullptr) {
        rc = ensure_buf(&ctx->d_b_f32, &ctx->cap_b_f32, b_len * ctx->d);
        if (rc != FM_CUDA_OK) return rc;
        size_t tot = b_len * ctx->d;
        int grid = (int)((tot + FM_BLOCK - 1) / FM_BLOCK);
        k_gather_rows_f32<<<grid, FM_BLOCK>>>(ctx->d_x_f32, d_cols, b_len, ctx->d, ctx->d_b_f32);
        b_ptr = ctx->d_b_f32;
    } else {
        b_ptr = ctx->d_x_f32 + col_offset * ctx->d;
    }

    rc = ensure_buf(&ctx->d_tile_f32, &ctx->cap_tile_f32, tile_elems);
    if (rc != FM_CUDA_OK) return rc;

    float alpha_f = 1.0f;
    float beta_f = 0.0f;
    cublasStatus_t cb = cublasSgemm(
        ctx->cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        (int)b_len,
        (int)m_len,
        (int)ctx->d,
        &alpha_f,
        b_ptr,
        (int)ctx->d,
        a_ptr,
        (int)ctx->d,
        &beta_f,
        ctx->d_tile_f32,
        (int)b_len
    );
    if (cb != CUBLAS_STATUS_SUCCESS) return FM_CUDA_ERR_CUBLAS;

    if (cudaMemsetAsync(ctx->d_flag_count, 0, sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    int repair_enabled = (ctx->precision_mode != FM_PREC_F32_UNCENTERED) ? 1 : 0;
    int grid_e = (int)((tile_elems + FM_BLOCK - 1) / FM_BLOCK);
    k_epilogue_and_flag<<<grid_e, FM_BLOCK>>>(
        ctx->d_tile_f32,
        ctx->d_s_f32,
        ctx->d_zero_mask,
        d_rows,
        row_offset,
        d_cols,
        col_offset,
        m_len,
        b_len,
        metric_code,
        repair_enabled,
        ctx->cancel_thr,
        max_flags,
        ctx->d_tile_f64,
        ctx->d_flag_r,
        ctx->d_flag_c,
        ctx->d_flag_count
    );

    int32_t n_flags = 0;
    if (cudaMemcpy(&n_flags, ctx->d_flag_count, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    if (n_flags > 0) {
        if ((tile_elems >= 16 && (size_t)n_flags * 4 > tile_elems) || (size_t)n_flags > max_flags) {
            return FM_CUDA_ERR_HIGH_REPAIR;
        }
        rc = ensure_raw_f64(ctx, x_raw_f64);
        if (rc != FM_CUDA_OK) return rc;
        k_sparse_f64_repair<<<n_flags, 32>>>(
            ctx->d_x_raw_f64,
            d_rows,
            row_offset,
            d_cols,
            col_offset,
            b_len,
            ctx->d,
            metric_code,
            ctx->d_flag_r,
            ctx->d_flag_c,
            n_flags,
            ctx->d_tile_f64
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return FM_CUDA_ERR_CUDA;
    return FM_CUDA_OK;
}

/* ============================================================================
 * Public C ABI Entrypoints
 * ========================================================================== */

int fm_cuda_device_count(int* out_count, int* out_major, int* out_minor) {
    if (!out_count || !out_major || !out_minor) return FM_CUDA_ERR_INVALID;
    *out_count = 0;
    *out_major = 0;
    *out_minor = 0;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        cudaGetLastError();
        return FM_CUDA_OK;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_OK;
    }
    *out_count = count;
    *out_major = prop.major;
    *out_minor = prop.minor;
    return FM_CUDA_OK;
}

int fm_cuda_ctx_create_with_mode(
    FmCudaCtx** out_ctx,
    size_t n,
    size_t d,
    int metric_code,
    int precision_mode,
    double cancel_thr,
    const float* x_f32,
    const float* s_f32,
    const uint8_t* zero_mask,
    const double* x_raw_f64,
    const double* s_f64,
    int upload_raw_f64
) {
    if (!out_ctx || n == 0 || d == 0) return FM_CUDA_ERR_INVALID;
    *out_ctx = nullptr;

    if (metric_code != FM_METRIC_EUCLIDEAN &&
        metric_code != FM_METRIC_SQEUCLIDEAN &&
        metric_code != FM_METRIC_COSINE) {
        return FM_CUDA_ERR_INVALID;
    }
    if (precision_mode != FM_PREC_F32_CENTERED &&
        precision_mode != FM_PREC_F32_UNCENTERED &&
        precision_mode != FM_PREC_F64) {
        return FM_CUDA_ERR_INVALID;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    if (precision_mode == FM_PREC_F64) {
        if (!x_raw_f64) return FM_CUDA_ERR_INVALID;
        if (n > (SIZE_MAX / sizeof(double)) / d) return FM_CUDA_ERR_OOM;
        size_t need_f64 = n * d * sizeof(double);
        if (need_f64 > (size_t)(free_b * 0.70)) {
            return FM_CUDA_ERR_OOM;
        }
        if (metric_code == FM_METRIC_COSINE) {
            if (!zero_mask) return FM_CUDA_ERR_INVALID;
        } else {
            if (!s_f64) return FM_CUDA_ERR_INVALID;
        }

        FmCudaCtx* ctx = (FmCudaCtx*)calloc(1, sizeof(FmCudaCtx));
        if (!ctx) return FM_CUDA_ERR_OOM;
        ctx->n = n;
        ctx->d = d;
        ctx->metric_code = metric_code;
        ctx->precision_mode = precision_mode;
        ctx->use_f64 = 1;
        ctx->cancel_thr = cancel_thr;

        if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
            free(ctx);
            return FM_CUDA_ERR_CUBLAS;
        }
        if (cublasSetMathMode(ctx->cublas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(ctx->cublas);
            free(ctx);
            return FM_CUDA_ERR_CUBLAS;
        }

        if (cudaMalloc((void**)&ctx->d_x_f64, need_f64) != cudaSuccess ||
            cudaMemcpy(ctx->d_x_f64, x_raw_f64, need_f64, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            fm_cuda_ctx_destroy(ctx);
            return FM_CUDA_ERR_OOM;
        }

        if (metric_code == FM_METRIC_COSINE) {
            if (cudaMalloc((void**)&ctx->d_zero_mask, n * sizeof(uint8_t)) != cudaSuccess ||
                cudaMemcpy(ctx->d_zero_mask, zero_mask, n * sizeof(uint8_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                fm_cuda_ctx_destroy(ctx);
                return FM_CUDA_ERR_OOM;
            }
        } else {
            if (cudaMalloc((void**)&ctx->d_s_f64, n * sizeof(double)) != cudaSuccess ||
                cudaMemcpy(ctx->d_s_f64, s_f64, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                fm_cuda_ctx_destroy(ctx);
                return FM_CUDA_ERR_OOM;
            }
        }

        if (cudaMalloc((void**)&ctx->d_flag_count, sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            fm_cuda_ctx_destroy(ctx);
            return FM_CUDA_ERR_OOM;
        }

        *out_ctx = ctx;
        return FM_CUDA_OK;
    }

    if (!x_f32) return FM_CUDA_ERR_INVALID;
    if (n > (SIZE_MAX / sizeof(float)) / d) return FM_CUDA_ERR_OOM;
    size_t need_f32 = n * d * sizeof(float);
    if (need_f32 > (size_t)(free_b * 0.70)) {
        return FM_CUDA_ERR_OOM;
    }

    FmCudaCtx* ctx = (FmCudaCtx*)calloc(1, sizeof(FmCudaCtx));
    if (!ctx) return FM_CUDA_ERR_OOM;
    ctx->n = n;
    ctx->d = d;
    ctx->metric_code = metric_code;
    ctx->precision_mode = precision_mode;
    ctx->use_f64 = 0;
    ctx->cancel_thr = cancel_thr;

    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        free(ctx);
        return FM_CUDA_ERR_CUBLAS;
    }
    if (cublasSetMathMode(ctx->cublas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(ctx->cublas);
        free(ctx);
        return FM_CUDA_ERR_CUBLAS;
    }

    if (cudaMalloc((void**)&ctx->d_x_f32, need_f32) != cudaSuccess ||
        cudaMemcpy(ctx->d_x_f32, x_f32, need_f32, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        fm_cuda_ctx_destroy(ctx);
        return FM_CUDA_ERR_OOM;
    }

    if (metric_code == FM_METRIC_COSINE) {
        if (!zero_mask) {
            fm_cuda_ctx_destroy(ctx);
            return FM_CUDA_ERR_INVALID;
        }
        if (cudaMalloc((void**)&ctx->d_zero_mask, n * sizeof(uint8_t)) != cudaSuccess ||
            cudaMemcpy(ctx->d_zero_mask, zero_mask, n * sizeof(uint8_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            fm_cuda_ctx_destroy(ctx);
            return FM_CUDA_ERR_OOM;
        }
    } else {
        if (!s_f32) {
            fm_cuda_ctx_destroy(ctx);
            return FM_CUDA_ERR_INVALID;
        }
        if (cudaMalloc((void**)&ctx->d_s_f32, n * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(ctx->d_s_f32, s_f32, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            fm_cuda_ctx_destroy(ctx);
            return FM_CUDA_ERR_OOM;
        }
    }

    if (cudaMalloc((void**)&ctx->d_flag_count, sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        fm_cuda_ctx_destroy(ctx);
        return FM_CUDA_ERR_OOM;
    }

    if (upload_raw_f64 && precision_mode == FM_PREC_F32_CENTERED && x_raw_f64 != nullptr) {
        /* Opportunistic upfront upload only if <= 25% of remaining free VRAM */
        size_t need_f64 = n * d * sizeof(double);
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && need_f64 <= (free_b / 4)) {
            if (cudaMalloc((void**)&ctx->d_x_raw_f64, need_f64) == cudaSuccess) {
                if (cudaMemcpy(ctx->d_x_raw_f64, x_raw_f64, need_f64, cudaMemcpyHostToDevice) == cudaSuccess) {
                    ctx->raw_f64_uploaded = 1;
                } else {
                    cudaFree(ctx->d_x_raw_f64);
                    ctx->d_x_raw_f64 = nullptr;
                }
            } else {
                cudaGetLastError();
            }
        }
    }

    *out_ctx = ctx;
    return FM_CUDA_OK;
}

int fm_cuda_ctx_create(
    FmCudaCtx** out_ctx,
    size_t n,
    size_t d,
    int metric_code,
    double cancel_thr,
    const float* x_f32,
    const float* s_f32,
    const uint8_t* zero_mask,
    const double* x_raw_f64,
    int upload_raw_f64
) {
    return fm_cuda_ctx_create_with_mode(
        out_ctx,
        n,
        d,
        metric_code,
        FM_PREC_F32_CENTERED,
        cancel_thr,
        x_f32,
        s_f32,
        zero_mask,
        x_raw_f64,
        nullptr,
        upload_raw_f64
    );
}

void fm_cuda_ctx_destroy(FmCudaCtx* ctx) {
    if (!ctx) return;
    if (ctx->cublas) cublasDestroy(ctx->cublas);
    if (ctx->d_x_f32) cudaFree(ctx->d_x_f32);
    if (ctx->d_s_f32) cudaFree(ctx->d_s_f32);
    if (ctx->d_x_f64) cudaFree(ctx->d_x_f64);
    if (ctx->d_s_f64) cudaFree(ctx->d_s_f64);
    if (ctx->d_zero_mask) cudaFree(ctx->d_zero_mask);
    if (ctx->d_x_raw_f64) cudaFree(ctx->d_x_raw_f64);
    if (ctx->d_a_f32) cudaFree(ctx->d_a_f32);
    if (ctx->d_b_f32) cudaFree(ctx->d_b_f32);
    if (ctx->d_a_f64) cudaFree(ctx->d_a_f64);
    if (ctx->d_b_f64) cudaFree(ctx->d_b_f64);
    if (ctx->d_tile_f32) cudaFree(ctx->d_tile_f32);
    if (ctx->d_tile_f64) cudaFree(ctx->d_tile_f64);
    if (ctx->d_idx_a) cudaFree(ctx->d_idx_a);
    if (ctx->d_idx_b) cudaFree(ctx->d_idx_b);
    if (ctx->d_flag_r) cudaFree(ctx->d_flag_r);
    if (ctx->d_flag_c) cudaFree(ctx->d_flag_c);
    if (ctx->d_flag_count) cudaFree(ctx->d_flag_count);
    if (ctx->d_n1) cudaFree(ctx->d_n1);
    if (ctx->d_n2) cudaFree(ctx->d_n2);
    if (ctx->d_d1) cudaFree(ctx->d_d1);
    if (ctx->d_d2) cudaFree(ctx->d_d2);
    if (ctx->d_weights) cudaFree(ctx->d_weights);
    if (ctx->d_rem_losses) cudaFree(ctx->d_rem_losses);
    if (ctx->d_deltas) cudaFree(ctx->d_deltas);
    if (ctx->d_dxc) cudaFree(ctx->d_dxc);
    if (ctx->d_ref_d1) cudaFree(ctx->d_ref_d1);
    if (ctx->d_ref_d2) cudaFree(ctx->d_ref_d2);
    if (ctx->d_ref_alpha) cudaFree(ctx->d_ref_alpha);
    if (ctx->d_ref_n1) cudaFree(ctx->d_ref_n1);
    if (ctx->d_sn) cudaFree(ctx->d_sn);
    if (ctx->d_qn) cudaFree(ctx->d_qn);
    if (ctx->d_so) cudaFree(ctx->d_so);
    if (ctx->d_qo) cudaFree(ctx->d_qo);
    if (ctx->d_w_core) cudaFree(ctx->d_w_core);
    if (ctx->d_lam) cudaFree(ctx->d_lam);
    if (ctx->d_out_c) cudaFree(ctx->d_out_c);
    if (ctx->d_prop_off) cudaFree(ctx->d_prop_off);
    if (ctx->d_prop_cols) cudaFree(ctx->d_prop_cols);
    if (ctx->d_prop_tds) cudaFree(ctx->d_prop_tds);
    free(ctx);
}

int fm_cuda_eval_col_f64(
    FmCudaCtx* ctx,
    size_t col,
    const double* x_raw_f64,
    double* d_out
) {
    if (!ctx || col >= ctx->n || !d_out) return FM_CUDA_ERR_INVALID;
    int rc = eval_tile_gpu(
        ctx,
        nullptr,
        0,
        ctx->n,
        nullptr,
        col,
        1,
        ctx->metric_code,
        x_raw_f64
    );
    if (rc != FM_CUDA_OK) return rc;
    if (cudaMemcpy(d_out, ctx->d_tile_f64, ctx->n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    return FM_CUDA_OK;
}

int fm_cuda_eval_submatrix_f64(
    FmCudaCtx* ctx,
    const int32_t* rows,
    size_t m,
    const int32_t* cols,
    size_t b,
    int metric_override,
    const double* x_raw_f64,
    double* out
) {
    if (!ctx || m == 0 || b == 0 || !rows || !cols || !out) return FM_CUDA_ERR_INVALID;
    if (metric_override < -1) return FM_CUDA_ERR_INVALID;
    int eff_metric = (metric_override >= 0) ? metric_override : ctx->metric_code;
    if (eff_metric != FM_METRIC_EUCLIDEAN &&
        eff_metric != FM_METRIC_SQEUCLIDEAN &&
        eff_metric != FM_METRIC_COSINE) {
        return FM_CUDA_ERR_INVALID;
    }
    if (eff_metric != ctx->metric_code) {
        int both_l2 = (eff_metric == FM_METRIC_EUCLIDEAN || eff_metric == FM_METRIC_SQEUCLIDEAN) &&
                      (ctx->metric_code == FM_METRIC_EUCLIDEAN || ctx->metric_code == FM_METRIC_SQEUCLIDEAN);
        if (!both_l2) {
            return FM_CUDA_ERR_INVALID;
        }
    }

    int rc = ensure_buf(&ctx->d_idx_b, &ctx->cap_idx_b, b);
    if (rc != FM_CUDA_OK) return rc;
    if (cudaMemcpy(ctx->d_idx_b, cols, b * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    size_t m_blk = (size_t)16777216 / (b > 0 ? b : 1);
    if (m_blk < 256) m_blk = 256;
    if (m_blk > FM_M_BLK) m_blk = FM_M_BLK;
    if (m_blk > m) m_blk = m;

    rc = ensure_buf(&ctx->d_idx_a, &ctx->cap_idx_a, m_blk);
    if (rc != FM_CUDA_OK) return rc;

    for (size_t r0 = 0; r0 < m; r0 += m_blk) {
        size_t r1 = (r0 + m_blk < m) ? (r0 + m_blk) : m;
        size_t m_len = r1 - r0;
        if (cudaMemcpy(ctx->d_idx_a, rows + r0, m_len * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return FM_CUDA_ERR_CUDA;
        }
        rc = eval_tile_gpu(
            ctx,
            ctx->d_idx_a,
            0,
            m_len,
            ctx->d_idx_b,
            0,
            b,
            eff_metric,
            x_raw_f64
        );
        if (rc != FM_CUDA_OK) return rc;
        if (cudaMemcpy(out + r0 * b, ctx->d_tile_f64, m_len * b * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return FM_CUDA_ERR_CUDA;
        }
    }
    return FM_CUDA_OK;
}

int fm_cuda_nearest_two_f64(
    FmCudaCtx* ctx,
    const int32_t* medoids,
    size_t k,
    const double* x_raw_f64,
    int32_t* out_n1,
    int32_t* out_n2,
    double* out_d1,
    double* out_d2
) {
    if (!ctx || k == 0 || !medoids || !out_n1 || !out_n2 || !out_d1 || !out_d2) {
        return FM_CUDA_ERR_INVALID;
    }
    size_t n = ctx->n;
    int rc;

    rc = ensure_buf(&ctx->d_idx_b, &ctx->cap_idx_b, k);
    if (rc != FM_CUDA_OK) return rc;
    if (cudaMemcpy(ctx->d_idx_b, medoids, k * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    rc = ensure_buf(&ctx->d_n1, &ctx->cap_n1, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_n2, &ctx->cap_n2, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_d1, &ctx->cap_d1, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_d2, &ctx->cap_d2, n);
    if (rc != FM_CUDA_OK) return rc;

    size_t m_blk = (size_t)16777216 / (k > 0 ? k : 1);
    size_t min_blk = (k > 16384) ? 64 : 256;
    if (m_blk < min_blk) m_blk = min_blk;
    if (m_blk > FM_M_BLK) m_blk = FM_M_BLK;
    if (m_blk > n) m_blk = n;

    for (size_t r0 = 0; r0 < n; r0 += m_blk) {
        size_t r1 = (r0 + m_blk < n) ? (r0 + m_blk) : n;
        size_t m_len = r1 - r0;
        rc = eval_tile_gpu(
            ctx,
            nullptr,
            r0,
            m_len,
            ctx->d_idx_b,
            0,
            k,
            ctx->metric_code,
            x_raw_f64
        );
        if (rc != FM_CUDA_OK) return rc;

        size_t threads_needed = m_len * 32;
        int grid = (int)((threads_needed + FM_BLOCK - 1) / FM_BLOCK);
        k_nearest_two_rows<<<grid, FM_BLOCK>>>(
            ctx->d_tile_f64,
            m_len,
            k,
            r0,
            ctx->d_n1,
            ctx->d_n2,
            ctx->d_d1,
            ctx->d_d2
        );
        if (cudaGetLastError() != cudaSuccess) return FM_CUDA_ERR_CUDA;
    }

    if (cudaMemcpy(out_n1, ctx->d_n1, n * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_n2, ctx->d_n2, n * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_d1, ctx->d_d1, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_d2, ctx->d_d2, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    return FM_CUDA_OK;
}

int fm_cuda_batched_swap_delta_matrix_f64(
    FmCudaCtx* ctx,
    const int32_t* batch_cands,
    size_t b,
    size_t k,
    const int32_t* n1,
    const double* d1,
    const double* d2,
    const double* weights,
    const double* removal_losses,
    int direct_hi,
    const double* x_raw_f64,
    double* out_deltas
) {
    if (!ctx || b == 0 || k == 0 || !batch_cands || !n1 || !d1 || !d2 || !weights || !removal_losses || !out_deltas) {
        return FM_CUDA_ERR_INVALID;
    }
    (void)direct_hi;
    size_t n = ctx->n;
    int rc;

    rc = ensure_buf(&ctx->d_idx_b, &ctx->cap_idx_b, b);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_n1, &ctx->cap_n1, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_d1, &ctx->cap_d1, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_d2, &ctx->cap_d2, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_weights, &ctx->cap_weights, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_rem_losses, &ctx->cap_rem, k);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_deltas, &ctx->cap_deltas, b * k);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_dxc, &ctx->cap_dxc, b);
    if (rc != FM_CUDA_OK) return rc;

    if (cudaMemcpy(ctx->d_idx_b, batch_cands, b * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_n1, n1, n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_d1, d1, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_d2, d2, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_weights, weights, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_rem_losses, removal_losses, k * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(ctx->d_deltas, 0, b * k * sizeof(double)) != cudaSuccess ||
        cudaMemset(ctx->d_dxc, 0, b * sizeof(double)) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    size_t m_blk = (size_t)8388608 / (b > 0 ? b : 1);
    if (m_blk < 256) m_blk = 256;
    if (m_blk > FM_M_BLK) m_blk = FM_M_BLK;
    if (m_blk > n) m_blk = n;

    size_t shmem_bytes = (k <= 2048) ? (k * sizeof(double)) : 0;

    for (size_t r0 = 0; r0 < n; r0 += m_blk) {
        size_t r1 = (r0 + m_blk < n) ? (r0 + m_blk) : n;
        size_t m_len = r1 - r0;
        rc = eval_tile_gpu(
            ctx,
            nullptr,
            r0,
            m_len,
            ctx->d_idx_b,
            0,
            b,
            ctx->metric_code,
            x_raw_f64
        );
        if (rc != FM_CUDA_OK) return rc;

        unsigned int gy = (unsigned int)((m_len + FM_BLOCK - 1) / FM_BLOCK);
        if (gy > 8) gy = 8;
        dim3 grid((unsigned int)b, gy, 1);
        k_batched_swap_reduce<<<grid, FM_BLOCK, shmem_bytes>>>(
            ctx->d_tile_f64,
            r0,
            m_len,
            b,
            k,
            ctx->d_n1,
            ctx->d_d1,
            ctx->d_d2,
            ctx->d_weights,
            ctx->d_deltas,
            ctx->d_dxc
        );
        if (cudaGetLastError() != cudaSuccess) return FM_CUDA_ERR_CUDA;
    }

    int grid_f = (int)((b * k + FM_BLOCK - 1) / FM_BLOCK);
    k_finalize_batched_deltas<<<grid_f, FM_BLOCK>>>(
        b,
        k,
        ctx->d_rem_losses,
        ctx->d_dxc,
        ctx->d_deltas
    );
    if (cudaGetLastError() != cudaSuccess) return FM_CUDA_ERR_CUDA;

    if (cudaMemcpy(out_deltas, ctx->d_deltas, b * k * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    return FM_CUDA_OK;
}

int fm_cuda_cv_epoch_accumulate_f64(
    FmCudaCtx* ctx,
    const int32_t* ref_all,
    size_t n_ref,
    const int32_t* act_cands,
    size_t m_act,
    const double* d1,
    const double* d2,
    const double* alpha,
    const int32_t* n1,
    size_t k,
    int use_cv,
    const double* x_raw_f64,
    double* sigma_non,
    double* q_non,
    double* sigma_own,
    double* q_own
) {
    if (!ctx || n_ref == 0 || m_act == 0 || k == 0 || !ref_all || !act_cands ||
        !d1 || !d2 || !alpha || !n1 || !sigma_non || !q_non || !sigma_own || !q_own) {
        return FM_CUDA_ERR_INVALID;
    }
    int rc;

    rc = ensure_buf(&ctx->d_sn, &ctx->cap_sn, m_act);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_qn, &ctx->cap_qn, m_act);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_so, &ctx->cap_so, m_act * k);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_qo, &ctx->cap_qo, m_act * k);
    if (rc != FM_CUDA_OK) return rc;

    rc = ensure_buf(&ctx->d_ref_d1, &ctx->cap_ref_d1, FM_CV_REF_BLK);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_ref_d2, &ctx->cap_ref_d2, FM_CV_REF_BLK);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_ref_alpha, &ctx->cap_ref_alpha, FM_CV_REF_BLK);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_ref_n1, &ctx->cap_ref_n1, FM_CV_REF_BLK);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_idx_b, &ctx->cap_idx_b, FM_CV_REF_BLK);
    if (rc != FM_CUDA_OK) return rc;

    if (cudaMemset(ctx->d_sn, 0, m_act * sizeof(double)) != cudaSuccess ||
        cudaMemset(ctx->d_qn, 0, m_act * sizeof(double)) != cudaSuccess ||
        cudaMemset(ctx->d_so, 0, m_act * k * sizeof(double)) != cudaSuccess ||
        cudaMemset(ctx->d_qo, 0, m_act * k * sizeof(double)) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    double* h_ref_d1 = (double*)malloc(FM_CV_REF_BLK * sizeof(double));
    double* h_ref_d2 = (double*)malloc(FM_CV_REF_BLK * sizeof(double));
    double* h_ref_a = (double*)malloc(FM_CV_REF_BLK * sizeof(double));
    int32_t* h_ref_n1 = (int32_t*)malloc(FM_CV_REF_BLK * sizeof(int32_t));
    if (!h_ref_d1 || !h_ref_d2 || !h_ref_a || !h_ref_n1) {
        free(h_ref_d1); free(h_ref_d2); free(h_ref_a); free(h_ref_n1);
        return FM_CUDA_ERR_OOM;
    }

    size_t c_blk = FM_M_BLK;
    if (c_blk > m_act) c_blk = m_act;
    rc = ensure_buf(&ctx->d_idx_a, &ctx->cap_idx_a, c_blk);
    if (rc != FM_CUDA_OK) {
        free(h_ref_d1); free(h_ref_d2); free(h_ref_a); free(h_ref_n1);
        return rc;
    }

    size_t shmem_bytes = (k <= 2048) ? (2 * k * sizeof(double)) : 0;

    for (size_t r0 = 0; r0 < n_ref; r0 += FM_CV_REF_BLK) {
        size_t r1 = (r0 + FM_CV_REF_BLK < n_ref) ? (r0 + FM_CV_REF_BLK) : n_ref;
        size_t m_ref = r1 - r0;
        for (size_t ri = 0; ri < m_ref; ++ri) {
            int32_t rg = ref_all[r0 + ri];
            h_ref_d1[ri] = d1[rg];
            h_ref_d2[ri] = d2[rg];
            h_ref_a[ri] = alpha[rg];
            h_ref_n1[ri] = n1[rg];
        }
        if (cudaMemcpy(ctx->d_idx_b, ref_all + r0, m_ref * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_ref_d1, h_ref_d1, m_ref * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_ref_d2, h_ref_d2, m_ref * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_ref_alpha, h_ref_a, m_ref * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->d_ref_n1, h_ref_n1, m_ref * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            free(h_ref_d1); free(h_ref_d2); free(h_ref_a); free(h_ref_n1);
            return FM_CUDA_ERR_CUDA;
        }

        for (size_t c0 = 0; c0 < m_act; c0 += c_blk) {
            size_t c1 = (c0 + c_blk < m_act) ? (c0 + c_blk) : m_act;
            size_t c_len = c1 - c0;
            if (cudaMemcpy(ctx->d_idx_a, act_cands + c0, c_len * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                free(h_ref_d1); free(h_ref_d2); free(h_ref_a); free(h_ref_n1);
                return FM_CUDA_ERR_CUDA;
            }
            rc = eval_tile_gpu(
                ctx,
                ctx->d_idx_a,
                0,
                c_len,
                ctx->d_idx_b,
                0,
                m_ref,
                ctx->metric_code,
                x_raw_f64
            );
            if (rc != FM_CUDA_OK) {
                free(h_ref_d1); free(h_ref_d2); free(h_ref_a); free(h_ref_n1);
                return rc;
            }
            k_cv_epoch_reduce<<<(unsigned int)c_len, FM_BLOCK, shmem_bytes>>>(
                ctx->d_tile_f64,
                c0,
                c_len,
                m_ref,
                k,
                ctx->d_ref_d1,
                ctx->d_ref_d2,
                ctx->d_ref_alpha,
                ctx->d_ref_n1,
                use_cv,
                ctx->d_sn,
                ctx->d_qn,
                ctx->d_so,
                ctx->d_qo
            );
            if (cudaGetLastError() != cudaSuccess) {
                free(h_ref_d1); free(h_ref_d2); free(h_ref_a); free(h_ref_n1);
                return FM_CUDA_ERR_CUDA;
            }
        }
    }

    free(h_ref_d1);
    free(h_ref_d2);
    free(h_ref_a);
    free(h_ref_n1);

    double* h_sn = (double*)malloc(m_act * sizeof(double));
    double* h_qn = (double*)malloc(m_act * sizeof(double));
    double* h_so = (double*)malloc(m_act * k * sizeof(double));
    double* h_qo = (double*)malloc(m_act * k * sizeof(double));
    if (!h_sn || !h_qn || !h_so || !h_qo) {
        free(h_sn); free(h_qn); free(h_so); free(h_qo);
        return FM_CUDA_ERR_OOM;
    }

    if (cudaMemcpy(h_sn, ctx->d_sn, m_act * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_qn, ctx->d_qn, m_act * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_so, ctx->d_so, m_act * k * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_qo, ctx->d_qo, m_act * k * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        free(h_sn); free(h_qn); free(h_so); free(h_qo);
        return FM_CUDA_ERR_CUDA;
    }

    for (size_t i = 0; i < m_act; ++i) {
        sigma_non[i] += h_sn[i];
        q_non[i] += h_qn[i];
    }
    for (size_t i = 0; i < m_act * k; ++i) {
        sigma_own[i] += h_so[i];
        q_own[i] += h_qo[i];
    }

    free(h_sn);
    free(h_qn);
    free(h_so);
    free(h_qo);
    return FM_CUDA_OK;
}

int fm_cuda_bipartite_lagrangian_costs_f64(
    FmCudaCtx* ctx,
    const int32_t* w_idx,
    size_t m,
    const double* w_core,
    const double* lam,
    const double* x_raw_f64,
    double* out_c
) {
    if (!ctx || m == 0 || !w_idx || !w_core || !lam || !out_c) return FM_CUDA_ERR_INVALID;
    size_t n = ctx->n;
    int rc;

    rc = ensure_buf(&ctx->d_idx_a, &ctx->cap_idx_a, m);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_w_core, &ctx->cap_w_core, m);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_lam, &ctx->cap_lam, m);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_out_c, &ctx->cap_out_c, n);
    if (rc != FM_CUDA_OK) return rc;

    if (cudaMemcpy(ctx->d_idx_a, w_idx, m * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_w_core, w_core, m * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_lam, lam, m * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    size_t c_blk = (size_t)8388608 / (m > 0 ? m : 1);
    if (c_blk < 256) c_blk = 256;
    if (c_blk > FM_M_BLK) c_blk = FM_M_BLK;
    if (c_blk > n) c_blk = n;

    for (size_t c0 = 0; c0 < n; c0 += c_blk) {
        size_t c1 = (c0 + c_blk < n) ? (c0 + c_blk) : n;
        size_t c_len = c1 - c0;
        rc = eval_tile_gpu(
            ctx,
            ctx->d_idx_a,
            0,
            m,
            nullptr,
            c0,
            c_len,
            ctx->metric_code,
            x_raw_f64
        );
        if (rc != FM_CUDA_OK) return rc;
        int grid = (int)((c_len + FM_BLOCK - 1) / FM_BLOCK);
        k_lagrangian_col_reduce<<<grid, FM_BLOCK>>>(
            ctx->d_tile_f64,
            m,
            c_len,
            c0,
            ctx->d_w_core,
            ctx->d_lam,
            ctx->d_out_c
        );
        if (cudaGetLastError() != cudaSuccess) return FM_CUDA_ERR_CUDA;
    }

    if (cudaMemcpy(out_c, ctx->d_out_c, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    return FM_CUDA_OK;
}

int fm_cuda_eval_union_td_f64(
    FmCudaCtx* ctx,
    const double* weights,
    const int32_t* u_cols,
    size_t u_len,
    const int32_t* prop_offsets,
    const int32_t* prop_local_cols,
    size_t p_len,
    const double* x_raw_f64,
    double* out_tds
) {
    if (!ctx || u_len == 0 || p_len == 0 || !weights || !u_cols || !prop_offsets || !prop_local_cols || !out_tds) {
        return FM_CUDA_ERR_INVALID;
    }
    size_t n = ctx->n;
    size_t total_prop_cols = (size_t)prop_offsets[p_len];
    int rc;

    rc = ensure_buf(&ctx->d_weights, &ctx->cap_weights, n);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_idx_b, &ctx->cap_idx_b, u_len);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_prop_off, &ctx->cap_prop_off, p_len + 1);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_prop_cols, &ctx->cap_prop_cols, total_prop_cols > 0 ? total_prop_cols : 1);
    if (rc != FM_CUDA_OK) return rc;
    rc = ensure_buf(&ctx->d_prop_tds, &ctx->cap_prop_tds, p_len);
    if (rc != FM_CUDA_OK) return rc;

    if (cudaMemcpy(ctx->d_weights, weights, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_idx_b, u_cols, u_len * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ctx->d_prop_off, prop_offsets, (p_len + 1) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        (total_prop_cols > 0 && cudaMemcpy(ctx->d_prop_cols, prop_local_cols, total_prop_cols * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemset(ctx->d_prop_tds, 0, p_len * sizeof(double)) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }

    size_t m_blk = (size_t)8388608 / (u_len > 0 ? u_len : 1);
    if (m_blk < 256) m_blk = 256;
    if (m_blk > FM_M_BLK) m_blk = FM_M_BLK;
    if (m_blk > n) m_blk = n;

    for (size_t r0 = 0; r0 < n; r0 += m_blk) {
        size_t r1 = (r0 + m_blk < n) ? (r0 + m_blk) : n;
        size_t m_len = r1 - r0;
        rc = eval_tile_gpu(
            ctx,
            nullptr,
            r0,
            m_len,
            ctx->d_idx_b,
            0,
            u_len,
            ctx->metric_code,
            x_raw_f64
        );
        if (rc != FM_CUDA_OK) return rc;
        int grid = (int)((m_len + FM_BLOCK - 1) / FM_BLOCK);
        k_eval_union_td<<<grid, FM_BLOCK>>>(
            ctx->d_tile_f64,
            r0,
            m_len,
            u_len,
            ctx->d_weights,
            ctx->d_prop_off,
            ctx->d_prop_cols,
            p_len,
            ctx->d_prop_tds
        );
        if (cudaGetLastError() != cudaSuccess) return FM_CUDA_ERR_CUDA;
    }

    if (cudaMemcpy(out_tds, ctx->d_prop_tds, p_len * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return FM_CUDA_ERR_CUDA;
    }
    return FM_CUDA_OK;
}
