// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

#ifndef FASTMEDOID_CUDA_H
#define FASTMEDOID_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FM_CUDA_OK 0
#define FM_CUDA_ERR_CUDA -1
#define FM_CUDA_ERR_CUBLAS -2
#define FM_CUDA_ERR_OOM -3
#define FM_CUDA_ERR_HIGH_REPAIR -4
#define FM_CUDA_ERR_INVALID -5

/* Metric codes matching MetricKind */
#define FM_METRIC_EUCLIDEAN 0
#define FM_METRIC_SQEUCLIDEAN 1
#define FM_METRIC_COSINE 2

/* Precision modes matching PrecisionMode */
#define FM_PREC_F32_CENTERED 0
#define FM_PREC_F32_UNCENTERED 1
#define FM_PREC_F64 2

typedef struct FmCudaCtx FmCudaCtx;

/* Query device count and compute capability of device 0 (clears CUDA errors on unavailable). */
int fm_cuda_device_count(int* out_count, int* out_major, int* out_minor);

/* Create GPU-resident context (CUBLAS_PEDANTIC_MATH strictly scoped to our handle). */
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
);

/* Create GPU-resident context with explicit precision mode (F32Centered, F32Uncentered, F64). */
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
);

void fm_cuda_ctx_destroy(FmCudaCtx* ctx);

/* Evaluate single column d_out[0..n) = d(o, col) in f64 with Higham sparse f64 repair. */
int fm_cuda_eval_col_f64(
    FmCudaCtx* ctx,
    size_t col,
    const double* x_raw_f64,
    double* d_out
);

/* Evaluate row-major submatrix out[rows.len() x cols.len()] in f64 with Higham repair. */
int fm_cuda_eval_submatrix_f64(
    FmCudaCtx* ctx,
    const int32_t* rows,
    size_t m,
    const int32_t* cols,
    size_t b,
    int metric_override,
    const double* x_raw_f64,
    double* out
);

/* Compute (n1, n2, d1, d2) for all n objects against medoids[0..k) in f64. */
int fm_cuda_nearest_two_f64(
    FmCudaCtx* ctx,
    const int32_t* medoids,
    size_t k,
    const double* x_raw_f64,
    int32_t* out_n1,
    int32_t* out_n2,
    double* out_d1,
    double* out_d2
);

/* Compute [j * k + slot] FastPAM1 swap delta matrix for batch_cands[0..b) in f64. */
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
);

/* Accumulate CV-Bandit++ epoch into host sigma_non, q_non, sigma_own, q_own in f64. */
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
);

/* Compute bipartite Lagrangian column costs c[0..n) in f64. */
int fm_cuda_bipartite_lagrangian_costs_f64(
    FmCudaCtx* ctx,
    const int32_t* w_idx,
    size_t m,
    const double* w_core,
    const double* lam,
    const double* x_raw_f64,
    double* out_c
);

/* Compute exact weighted TD_X over U = union(proposals) on GPU in f64. */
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
);

#ifdef __cplusplus
}
#endif

#endif /* FASTMEDOID_CUDA_H */
