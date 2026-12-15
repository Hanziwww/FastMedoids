// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! PyO3 bindings exposing `fastmedoid._fastmedoid_rs` to Python.

use fastmedoid_core::{
    bandit_pam_owned_with_gpu as core_bandit_pam_owned_with_gpu,
    batched_1medoid_exact as core_batched_1medoid_exact,
    bipartite_pam_owned_with_gpu as core_bipartite_pam_owned_with_gpu,
    build_boosted_sensitivity_coreset_owned_with_gpu as core_build_boosted_sensitivity_coreset_owned_with_gpu,
    build_init_standalone_owned_with_gpu as core_build_init_standalone_owned_with_gpu,
    capabilities as core_capabilities, clara_owned_with_gpu as core_clara_owned_with_gpu,
    clarans_owned_with_gpu as core_clarans_owned_with_gpu,
    coordinate_median_standalone as core_coordinate_median_standalone, core_ping, core_version,
    cv_bandit_swap_owned_with_gpu as core_cv_bandit_swap_owned_with_gpu,
    d1_seeding_standalone_owned_with_gpu,
    dual_bridge_escape_and_bound_owned_with_gpu as core_dual_bridge_escape_and_bound_owned_with_gpu,
    escape_local_traps_owned_with_gpu as core_escape_local_traps_owned_with_gpu,
    high_k_medoids_owned_with_gpu as core_high_k_medoids_owned_with_gpu, init_default_thread_pool,
    lab_init_standalone_owned_with_gpu as core_lab_init_standalone_owned_with_gpu,
    pairwise_distances as core_pairwise_distances,
    regime2_cv_bandit_a3_owned_with_gpu as core_regime2_cv_bandit_a3_owned_with_gpu,
    run_regime2_pipeline_owned_with_gpu as core_run_regime2_pipeline_owned_with_gpu,
    safe_bandit_swap_owned_with_gpu as core_safe_bandit_swap_owned_with_gpu,
    snap_clusters_to_medoids_owned_with_gpu as core_snap_clusters_to_medoids_owned_with_gpu,
    solve_owned_with_gpu, trimed_1medoid as core_trimed_1medoid,
    two_stage_importance_dp_seeding_standalone_owned_with_gpu as core_two_stage_importance_dp_seeding_standalone_owned_with_gpu,
    validate_cuda_availability,
    weiszfeld_geometric_median_standalone as core_weiszfeld_geometric_median_standalone,
    AblationConfig, BanditPamOptions, BipartiteInit, CVBanditOptions, ClaraOptions,
    ClaransOptions, CoreCapabilities, DeviceKind, DiagnosticValue, FastMedoidError, FastRng,
    InitStrategy, MethodKind, MetricKind, OwnedSolveInput, PrecisionMode, RegimeConfig, SolveInput,
    SolveResult,
};
use fastmedoid_cuda::{cuda_available, cuda_compiled, cuda_ping, CudaGpuFactory};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PySequence};

type RustSolveTuple<'py> = (
    Py<PyArray1<i64>>,
    Py<PyArray1<i64>>,
    f64,
    usize,
    u64,
    String,
    bool,
    Py<PyDict>,
);

enum ExtractedData {
    F64 {
        vec: Vec<f64>,
        rows: usize,
        cols: usize,
    },
    F32 {
        vec: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

fn map_core_err(err: FastMedoidError) -> PyErr {
    match err {
        FastMedoidError::UnknownMetric(_) | FastMedoidError::InvalidParameter(_) => {
            PyValueError::new_err(err.to_string())
        }
        FastMedoidError::CudaUnavailable(_) => PyRuntimeError::new_err(err.to_string()),
        FastMedoidError::NotImplemented(_) => PyNotImplementedError::new_err(err.to_string()),
    }
}

fn extract_2d_data(obj: &Bound<'_, PyAny>) -> PyResult<ExtractedData> {
    if let Ok(arr64) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr64.as_array();
        let shape = arr64.shape();
        let rows = shape[0];
        let cols = shape[1];
        let vec = match view.as_slice() {
            Some(sl) if view.is_standard_layout() => sl.to_vec(),
            _ => view.iter().copied().collect(),
        };
        return Ok(ExtractedData::F64 { vec, rows, cols });
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let view = arr32.as_array();
        let shape = arr32.shape();
        let rows = shape[0];
        let cols = shape[1];
        let vec = match view.as_slice() {
            Some(sl) if view.is_standard_layout() => sl.to_vec(),
            _ => view.iter().copied().collect(),
        };
        return Ok(ExtractedData::F32 { vec, rows, cols });
    }
    Err(PyValueError::new_err(
        "data must be a 2D float64 or float32 NumPy array",
    ))
}

fn is_bool_like(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyBool>() {
        return true;
    }
    if let Ok(np_type) = obj.getattr("__class__").and_then(|c| c.getattr("__name__")) {
        if let Ok(tname) = np_type.extract::<String>() {
            if tname == "bool_" || tname == "bool" {
                return true;
            }
        }
    }
    if let Ok(dtype) = obj.getattr("dtype") {
        if let Ok(kind) = dtype.getattr("kind").and_then(|k| k.extract::<String>()) {
            if kind == "b" {
                return true;
            }
        }
    }
    false
}

fn extract_dual_weights(
    sample_weight: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let sw = sample_weight.filter(|obj| !obj.is_none());
    let wt = weights.filter(|obj| !obj.is_none());
    if let (Some(a), Some(b)) = (sw, wt) {
        if !a.is(b) {
            return Err(PyValueError::new_err(
                "Pass only one of 'weights' or 'sample_weight'",
            ));
        }
    }
    let chosen = wt.or(sw);
    let Some(obj) = chosen else {
        return Ok(None);
    };
    if is_bool_like(obj) {
        return Err(PyValueError::new_err(
            "sample_weight must be a 1D numeric array",
        ));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let view = arr64.as_array();
        return Ok(Some(match view.as_slice() {
            Some(sl) => sl.to_vec(),
            None => view.iter().copied().collect(),
        }));
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(Some(arr32.as_array().iter().map(|&v| v as f64).collect()));
    }
    if let Ok(seq) = obj.cast::<PySequence>() {
        if !obj.is_instance_of::<pyo3::types::PyString>()
            && !obj.is_instance_of::<pyo3::types::PyBytes>()
        {
            let mut out = Vec::with_capacity(seq.len().unwrap_or(0));
            for item in seq.try_iter()? {
                let item = item?;
                if is_bool_like(&item) {
                    return Err(PyValueError::new_err(
                        "sample_weight must be a 1D numeric array",
                    ));
                }
                let v = item.extract::<f64>().map_err(|_| {
                    PyValueError::new_err("sample_weight must be a 1D numeric array")
                })?;
                out.push(v);
            }
            return Ok(Some(out));
        }
    }
    Err(PyValueError::new_err(
        "sample_weight must be a 1D float64 or float32 array",
    ))
}

fn extract_non_bool_usize_vec(
    obj: &Bound<'_, PyAny>,
    name: &str,
    allow_empty: bool,
) -> PyResult<Vec<usize>> {
    if is_bool_like(obj)
        || obj.is_instance_of::<pyo3::types::PyString>()
        || obj.is_instance_of::<pyo3::types::PyBytes>()
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D integer array"
        )));
    }
    let out = if let Ok(arr64) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let view = arr64.as_array();
        let mut v = Vec::with_capacity(view.len());
        for &val in view.iter() {
            if val < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain non-negative indices"
                )));
            }
            v.push(val as usize);
        }
        v
    } else if let Ok(arr32) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let view = arr32.as_array();
        let mut v = Vec::with_capacity(view.len());
        for &val in view.iter() {
            if val < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain non-negative indices"
                )));
            }
            v.push(val as usize);
        }
        v
    } else if let Ok(arr_u64) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        let view = arr_u64.as_array();
        let mut v = Vec::with_capacity(view.len());
        for &val in view.iter() {
            let idx = usize::try_from(val).map_err(|_| {
                PyValueError::new_err(format!("{name} value exceeds usize range"))
            })?;
            v.push(idx);
        }
        v
    } else if let Ok(seq) = obj.cast::<PySequence>() {
        let mut v = Vec::with_capacity(seq.len().unwrap_or(0));
        for item in seq.try_iter()? {
            let item = item?;
            if is_bool_like(&item) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a 1D integer array"
                )));
            }
            let val = item.extract::<i64>().map_err(|_| {
                PyValueError::new_err(format!("{name} must be a 1D integer array"))
            })?;
            if val < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must contain non-negative indices"
                )));
            }
            v.push(val as usize);
        }
        v
    } else {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D integer array"
        )));
    };
    if !allow_empty && out.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a non-empty 1D integer array"
        )));
    }
    Ok(out)
}

fn extract_optional_usize_vec(
    obj_opt: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vec<usize>>> {
    let Some(obj) = obj_opt else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    Ok(Some(extract_non_bool_usize_vec(obj, name, true)?))
}

fn extract_medoid_indices(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    extract_non_bool_usize_vec(obj, "medoid_indices", true)
}

fn extract_non_bool_usize_0(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    extract_non_bool_usize(obj, "integer parameter", 0)
}

fn extract_non_bool_usize_1(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    extract_non_bool_usize(obj, "integer parameter", 1)
}

fn extract_non_bool_usize_2(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    extract_non_bool_usize(obj, "integer parameter", 2)
}

fn extract_non_bool_usize_opt1(obj: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if obj.is_none() {
        Ok(None)
    } else {
        Ok(Some(extract_non_bool_usize(obj, "integer parameter", 1)?))
    }
}

fn extract_non_bool_usize_opt0(obj: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if obj.is_none() {
        Ok(None)
    } else {
        Ok(Some(extract_non_bool_usize(obj, "integer parameter", 0)?))
    }
}

fn extract_non_bool_f64_param(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    extract_non_bool_f64(obj, "float parameter")
}

fn extract_non_bool_u64_opt(obj: &Bound<'_, PyAny>) -> PyResult<Option<u64>> {
    if obj.is_none() {
        return Ok(None);
    }
    if is_bool_like(obj) {
        return Err(PyValueError::new_err(
            "seed must be a non-negative integer or None, got bool",
        ));
    }
    let val = obj.extract::<i128>().map_err(|_| {
        PyValueError::new_err("seed must be a non-negative integer or None")
    })?;
    if val < 0 {
        return Err(PyValueError::new_err(format!(
            "seed must be >= 0, got {val}"
        )));
    }
    u64::try_from(val)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("seed value {val} exceeds u64 range")))
}

fn extract_non_bool_usize(obj: &Bound<'_, PyAny>, name: &str, min_val: usize) -> PyResult<usize> {
    if is_bool_like(obj) {
        return Err(PyValueError::new_err(format!(
            "{name} must be an integer >= {min_val}, got bool"
        )));
    }
    let val = obj.extract::<i128>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be an integer >= {min_val}"))
    })?;
    if val < (min_val as i128) {
        return Err(PyValueError::new_err(format!(
            "{name} must be >= {min_val}, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| {
        PyValueError::new_err(format!("{name} value {val} exceeds usize range"))
    })
}

fn extract_non_bool_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if is_bool_like(obj) {
        return Err(PyValueError::new_err(format!(
            "{name} must be a finite float, got bool"
        )));
    }
    obj.extract::<f64>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a finite float")))
}

fn extract_strict_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    if !is_bool_like(obj) {
        return Err(PyValueError::new_err(format!(
            "{name} must be a bool, got {}",
            obj.get_type().name().map(|n| n.to_string()).unwrap_or_else(|_| "unknown".to_string())
        )));
    }
    obj.extract::<bool>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a bool")))
}

fn extract_strict_bool_param(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    extract_strict_bool(obj, "boolean parameter")
}

fn extract_strict_bool_opt_named(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<bool>> {
    if obj.is_none() {
        Ok(None)
    } else {
        Ok(Some(extract_strict_bool(obj, name)?))
    }
}

fn extract_strict_bool_opt(obj: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    extract_strict_bool_opt_named(obj, "is_metric")
}

fn extract_strict_bool_opt_certified(obj: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    extract_strict_bool_opt_named(obj, "certified")
}

fn extract_strict_bool_certified(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    extract_strict_bool(obj, "certified")
}

fn extract_dual_seed(
    rng: Option<&Bound<'_, PyAny>>,
    random_state: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<u64>> {
    let r = rng.filter(|o| !o.is_none());
    let rs = random_state.filter(|o| !o.is_none());
    if let (Some(a), Some(b)) = (r, rs) {
        if !a.is(b) {
            return Err(PyValueError::new_err(
                "Pass only one of 'rng' or 'random_state'",
            ));
        }
    }
    let Some(obj) = r.or(rs) else {
        return Ok(None);
    };
    if let Ok(integers_fn) = obj.getattr("integers") {
        if integers_fn.is_callable() {
            let kwargs = PyDict::new(obj.py());
            kwargs.set_item("dtype", "uint64")?;
            let draw = match obj.call_method("integers", (0u64, u64::MAX), Some(&kwargs)) {
                Ok(v) => v,
                Err(err) if err.is_instance_of::<PyTypeError>(obj.py()) => {
                    obj.call_method1("integers", (0i64, i64::MAX))?
                }
                Err(err) => return Err(err),
            };
            if is_bool_like(&draw) {
                return Err(PyValueError::new_err(
                    "rng.integers must return an integer seed",
                ));
            }
            let val = draw.extract::<i128>().map_err(|_| {
                PyValueError::new_err("rng.integers must return an integer seed")
            })?;
            let seed_u64 = u64::try_from(val).map_err(|_| {
                PyValueError::new_err("rng.integers must return an integer seed")
            })?;
            return Ok(Some(seed_u64));
        }
    }
    extract_non_bool_u64_opt(obj)
}

fn extract_triple_seed(
    seed: Option<&Bound<'_, PyAny>>,
    rng: Option<&Bound<'_, PyAny>>,
    random_state: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<u64>> {
    let s = seed.filter(|o| !o.is_none());
    let r = rng.filter(|o| !o.is_none());
    let rs = random_state.filter(|o| !o.is_none());
    let mut chosen: Option<&Bound<'_, PyAny>> = None;
    for cand in [s, r, rs].into_iter().flatten() {
        if let Some(prev) = chosen {
            if !prev.is(cand) {
                return Err(PyValueError::new_err(
                    "Pass only one of 'seed', 'rng', or 'random_state'",
                ));
            }
        } else {
            chosen = Some(cand);
        }
    }
    extract_dual_seed(chosen, None)
}

fn apply_precision_mode_override(
    abl: &mut AblationConfig,
    abl_obj: Option<&Bound<'_, PyAny>>,
    precision_mode: &str,
) -> PyResult<()> {
    let parsed = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let abl_has_pm = abl_obj
        .filter(|o| !o.is_none())
        .and_then(|o| get_field(o, "precision_mode").ok().flatten())
        .is_some_and(|v| !v.is_none());
    if precision_mode != "auto" || !abl_has_pm {
        abl.precision_mode = parsed;
    }
    Ok(())
}

fn extracted_to_owned_solve_input(
    extracted: ExtractedData,
    metric_kind: MetricKind,
) -> Result<OwnedSolveInput, FastMedoidError> {
    match extracted {
        ExtractedData::F64 { vec, rows, cols } => {
            if metric_kind == MetricKind::Precomputed {
                if rows != cols {
                    return Err(FastMedoidError::InvalidParameter(format!(
                        "Precomputed D must be square 2D, got shape ({rows}, {cols})"
                    )));
                }
                Ok(OwnedSolveInput::PrecomputedF64 {
                    data: vec,
                    n: rows,
                })
            } else {
                Ok(OwnedSolveInput::FeaturesF64 {
                    data: vec,
                    n: rows,
                    d: cols,
                })
            }
        }
        ExtractedData::F32 { vec, rows, cols } => {
            if metric_kind == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed D must be float64".to_string(),
                ));
            }
            Ok(OwnedSolveInput::FeaturesF32 {
                data: vec,
                n: rows,
                d: cols,
            })
        }
    }
}

fn extracted_to_solve_input<'a>(
    extracted: &'a ExtractedData,
    metric_kind: MetricKind,
) -> Result<SolveInput<'a>, FastMedoidError> {
    match extracted {
        ExtractedData::F64 { vec, rows, cols } => {
            if metric_kind == MetricKind::Precomputed {
                if rows != cols {
                    return Err(FastMedoidError::InvalidParameter(format!(
                        "Precomputed D must be square 2D, got shape ({rows}, {cols})"
                    )));
                }
                Ok(SolveInput::PrecomputedF64 {
                    data: vec.as_slice(),
                    n: *rows,
                })
            } else {
                Ok(SolveInput::FeaturesF64 {
                    data: vec.as_slice(),
                    n: *rows,
                    d: *cols,
                })
            }
        }
        ExtractedData::F32 { vec, rows, cols } => {
            if metric_kind == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed D must be float64".to_string(),
                ));
            }
            Ok(SolveInput::FeaturesF32 {
                data: vec.as_slice(),
                n: *rows,
                d: *cols,
            })
        }
    }
}

fn get_field<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        return dict.get_item(name);
    }
    match obj.getattr(name) {
        Ok(v) => Ok(Some(v)),
        Err(_) => Ok(None),
    }
}

fn extract_regime_config(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<RegimeConfig> {
    let mut cfg = RegimeConfig::default();
    let Some(obj) = obj_opt else {
        return Ok(cfg);
    };
    if obj.is_none() {
        return Ok(cfg);
    }

    macro_rules! read_usize {
        ($field:ident) => {
            if let Some(v) = get_field(obj, stringify!($field))? {
                cfg.$field = extract_non_bool_usize(&v, stringify!($field), 0)?;
            }
        };
    }
    macro_rules! read_f64 {
        ($field:ident) => {
            if let Some(v) = get_field(obj, stringify!($field))? {
                cfg.$field = extract_non_bool_f64(&v, stringify!($field))?;
            }
        };
    }
    macro_rules! read_bool {
        ($field:ident) => {
            if let Some(v) = get_field(obj, stringify!($field))? {
                cfg.$field = extract_strict_bool(&v, stringify!($field))?;
            }
        };
    }

    read_usize!(regime1_max_n);
    read_f64!(ram_fraction);
    read_usize!(high_k_threshold);
    read_usize!(coreset_cap);
    read_usize!(batch_size);
    read_f64!(tol);
    read_usize!(max_iter);
    read_usize!(top_r);
    read_usize!(knn_k);
    read_usize!(tie_budget);
    read_usize!(cuda_crossover_ops);
    read_usize!(cuda_resident_ops);
    read_usize!(cpu_tile_rows);
    read_usize!(cpu_tile_cols);
    read_usize!(cuda_tile_rows);
    read_usize!(cuda_tile_cols);
    read_usize!(high_k_min_n);
    read_bool!(use_trishell);
    read_usize!(trishell_min_n);
    read_bool!(use_dual_bridge);
    read_bool!(use_cv_bandit);
    read_f64!(coreset_delta);
    read_usize!(dual_bridge_max_m);
    read_usize!(dual_bridge_max_iter);
    read_usize!(dual_bridge_full_x_max_ops);
    read_usize!(bipartite_full_x_max_ops);
    read_usize!(small_cluster_batch_threshold);
    read_f64!(eb_tol);
    read_f64!(bandit_delta);
    read_usize!(bandit_max_iters);
    read_usize!(bandit_top_q);
    read_usize!(regime1_high_d_threshold);
    read_usize!(regime1_high_d_max_n);
    read_bool!(certified);

    Ok(cfg)
}

fn extract_ablation_config(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<AblationConfig> {
    let mut abl = AblationConfig::default();
    let Some(obj) = obj_opt else {
        return Ok(abl);
    };
    if obj.is_none() {
        return Ok(abl);
    }

    macro_rules! read_bool {
        ($field:ident) => {
            if let Some(v) = get_field(obj, stringify!($field))? {
                abl.$field = extract_strict_bool(&v, stringify!($field))?;
            }
        };
    }

    read_bool!(use_trishell);
    read_bool!(trishell_eager_fallback);
    read_bool!(use_trishell_anchor_net);
    read_bool!(use_p2_cosine_lift);
    read_bool!(use_cv_bandit);
    read_bool!(use_cv_t0_prune);
    read_bool!(use_cv_control_variate);
    read_bool!(use_d2_ht_sampling);
    read_bool!(use_adaptive_continuation);
    read_bool!(use_dual_bridge);
    read_bool!(use_bipartite_pam);
    if let Some(v) = get_field(obj, "use_boosted_seeding")? {
        abl.use_boosted_seeding = extract_strict_bool(&v, "use_boosted_seeding")?;
    } else if let Some(v) = get_field(obj, "use_boosted_coreset")? {
        abl.use_boosted_seeding = extract_strict_bool(&v, "use_boosted_coreset")?;
    }
    read_bool!(use_snapping);
    read_bool!(use_linf_bnb);
    read_bool!(use_high_k_regime);
    read_bool!(use_high_k_knn_swap);
    read_bool!(use_high_k_teleport);
    read_bool!(use_trap_escape);

    if let Some(v) = get_field(obj, "snap_top_r")? {
        abl.snap_top_r = extract_non_bool_usize_opt1(&v)?;
    }
    if let Some(v) = get_field(obj, "precision_mode")? {
        if !v.is_none() {
            let s: String = v.extract()?;
            abl.precision_mode = PrecisionMode::parse(&s).map_err(map_core_err)?;
        }
    }

    Ok(abl)
}

enum ParsedInit {
    Auto,
    Build,
    Lab,
    Random,
    D1,
    Explicit(Vec<usize>),
}

fn extract_init(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<ParsedInit> {
    let Some(obj) = obj_opt else {
        return Ok(ParsedInit::Auto);
    };
    if obj.is_none() {
        return Ok(ParsedInit::Auto);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_lowercase().as_str() {
            "auto" => Ok(ParsedInit::Auto),
            "build" => Ok(ParsedInit::Build),
            "lab" => Ok(ParsedInit::Lab),
            "random" => Ok(ParsedInit::Random),
            "d1" => Ok(ParsedInit::D1),
            other => Err(PyValueError::new_err(format!(
                "Unknown init strategy '{other}'"
            ))),
        };
    }
    extract_non_bool_usize_vec(obj, "init", true).map(ParsedInit::Explicit)
}

fn solve_result_to_tuple<'py>(
    py: Python<'py>,
    res: SolveResult,
) -> PyResult<RustSolveTuple<'py>> {
    let meds = PyArray1::from_vec(py, res.medoid_indices).unbind();
    let labels = PyArray1::from_vec(py, res.labels).unbind();
    let diag = PyDict::new(py);
    for (k, v) in res.diagnostics {
        match v {
            DiagnosticValue::Float(f) => diag.set_item(k, f)?,
            DiagnosticValue::Int(i) => diag.set_item(k, i)?,
            DiagnosticValue::Bool(b) => diag.set_item(k, b)?,
            DiagnosticValue::Str(s) => diag.set_item(k, s)?,
        }
    }
    Ok((
        meds,
        labels,
        res.total_deviation,
        res.n_iter,
        res.n_distance_evals,
        res.regime_used,
        res.converged,
        diag.unbind(),
    ))
}

fn ping_impl() -> &'static str {
    "fastmedoid_rs:ok"
}

fn version_impl() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

fn capability_snapshot() -> (CoreCapabilities, bool, bool) {
    (core_capabilities(), cuda_compiled(), cuda_available())
}

/// Return health-check string `"fastmedoid_rs:ok"`.
#[pyfunction]
fn ping() -> &'static str {
    ping_impl()
}

/// Return the compiled Rust extension package version.
#[pyfunction]
fn version() -> &'static str {
    version_impl()
}

/// Return capability flags for the compiled `_fastmedoid_rs` extension.
#[pyfunction]
fn capabilities(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let (core_caps, cuda_comp, cuda_avail) = capability_snapshot();
    let dict = PyDict::new(py);
    dict.set_item("core", core_caps.core)?;
    dict.set_item("solver", core_caps.solver)?;
    dict.set_item("cuda", cuda_comp && cuda_avail)?;
    dict.set_item("cuda_compiled", cuda_comp)?;
    dict.set_item("avx2", core_caps.avx2)?;
    dict.set_item("fma", core_caps.fma)?;
    dict.set_item("threads", core_caps.threads)?;
    let regimes = PyList::new(py, [0i64, 1i64, 2i64, 3i64])?;
    dict.set_item("regimes", regimes)?;
    Ok(dict.unbind())
}

/// Return structured crate and target metadata for diagnostics.
#[pyfunction]
fn metadata(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("package", "fastmedoid")?;
    dict.set_item("module", "fastmedoid._fastmedoid_rs")?;
    dict.set_item("version", version_impl())?;
    dict.set_item("core_version", core_version())?;
    dict.set_item("core_ping", core_ping())?;
    dict.set_item("cuda_ping", cuda_ping())?;
    dict.set_item("arch", std::env::consts::ARCH)?;
    dict.set_item("os", std::env::consts::OS)?;
    Ok(dict.unbind())
}

/// Unified Rust solver entrypoint releasing the GIL during execution.
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    method = "auto",
    epsilon = 0.05,
    is_metric = None,
    sample_weight = None,
    seed = None,
    config = None,
    ablation = None,
    device = "auto",
    certified = None,
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn solve<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    method: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] epsilon: f64,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_u64_opt)] seed: Option<u64>,
    config: Option<&Bound<'py, PyAny>>,
    ablation: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt_certified)] certified: Option<bool>,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let method_kind = MethodKind::parse(method).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let mut cfg = extract_regime_config(config)?;
    if let Some(cert) = certified {
        cfg.certified = cert;
    }
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, None)?;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let w_slice = weights_cow.as_deref();
            let gpu_factory = CudaGpuFactory;
            solve_owned_with_gpu(
                input,
                k,
                metric_kind,
                method_kind,
                epsilon,
                is_metric,
                w_slice,
                seed,
                &cfg,
                &abl,
                InitStrategy::Auto,
                None,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

#[allow(clippy::too_many_arguments)]
fn run_1d_candidates_bipartite(
    extracted: ExtractedData,
    metric_kind: MetricKind,
    k: usize,
    cands_vec: &[usize],
    weights_cow: Option<&[f64]>,
    parsed_init: &ParsedInit,
    batch_size: usize,
    tol: f64,
    max_iter: usize,
    seed: Option<u64>,
    is_metric: Option<bool>,
    abl: &AblationConfig,
    device_kind: DeviceKind,
) -> Result<SolveResult, FastMedoidError> {
    let n = match &extracted {
        ExtractedData::F64 { rows, .. } | ExtractedData::F32 { rows, .. } => *rows,
    };
    if let ParsedInit::Explicit(v) = parsed_init {
        for &m in v {
            if !cands_vec.contains(&m) {
                return Err(FastMedoidError::InvalidParameter(
                    "Explicit init indices must be in candidates".to_string(),
                ));
            }
        }
    }
    let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
    let clients_vec: Vec<usize> = (0..n).collect();
    let default_w;
    let w_slice = match weights_cow {
        Some(w) => w,
        None => {
            default_w = vec![1.0f64; n];
            &default_w
        }
    };
    let init_b = match parsed_init {
        ParsedInit::Auto | ParsedInit::Lab => BipartiteInit::Lab,
        ParsedInit::Build => BipartiteInit::Build,
        ParsedInit::Random => BipartiteInit::Random,
        ParsedInit::D1 => BipartiteInit::D1,
        ParsedInit::Explicit(v) => BipartiteInit::Explicit(v.as_slice()),
    };
    let mut rng = FastRng::from_optional_seed(seed);
    let gpu_factory = CudaGpuFactory;
    core_bipartite_pam_owned_with_gpu(
        input,
        &clients_vec,
        w_slice,
        k,
        metric_kind,
        Some(cands_vec),
        init_b,
        batch_size,
        tol,
        max_iter,
        is_metric,
        abl,
        &mut rng,
        device_kind,
        Some(&gpu_factory),
    )
}

/// Functional `trishell_fast_pam1` entrypoint supporting explicit `init` and `eager_fallback`.
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    init = None,
    sample_weight = None,
    tol = 1e-9,
    max_iter = 100,
    seed = None,
    is_metric = None,
    eager_fallback = false,
    use_anchor_net = true,
    weights = None,
    random_state = None,
    device = "auto",
    precision_mode = "auto",
    ablation = None,
    candidates = None
))]
#[allow(clippy::too_many_arguments)]
fn trishell_fast_pam1<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    init: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_strict_bool_param)] eager_fallback: bool,
    #[pyo3(from_py_with = extract_strict_bool_param)] use_anchor_net: bool,
    weights: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: &str,
    ablation: Option<&Bound<'py, PyAny>>,
    candidates: Option<&Bound<'py, PyAny>>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, random_state)?;
    let parsed_init = extract_init(init)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;
    let cands_vec = extract_optional_usize_vec(candidates, "candidates")?;

    let mut cfg = RegimeConfig::default();
    cfg.tol = tol;
    cfg.max_iter = max_iter;
    let mut abl = extract_ablation_config(ablation)?;
    apply_precision_mode_override(&mut abl, ablation, precision_mode)?;
    abl.trishell_eager_fallback = eager_fallback;
    abl.use_trishell_anchor_net = use_anchor_net;

    let res = py
        .detach(|| {
            if let Some(ref cands) = cands_vec {
                return run_1d_candidates_bipartite(
                    extracted,
                    metric_kind,
                    k,
                    cands,
                    weights_cow.as_deref(),
                    &parsed_init,
                    64,
                    tol,
                    max_iter,
                    seed_u64,
                    is_metric,
                    &abl,
                    device_kind,
                );
            }
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let init_strat = match &parsed_init {
                ParsedInit::Auto => InitStrategy::Lab,
                ParsedInit::Build => InitStrategy::Build,
                ParsedInit::Lab => InitStrategy::Lab,
                ParsedInit::Random => InitStrategy::Random,
                ParsedInit::D1 => InitStrategy::D1,
                ParsedInit::Explicit(v) => InitStrategy::Explicit(v.as_slice()),
            };
            let gpu_factory = CudaGpuFactory;
            solve_owned_with_gpu(
                input,
                k,
                metric_kind,
                MethodKind::Trishell,
                0.05,
                is_metric,
                weights_cow.as_deref(),
                seed_u64,
                &cfg,
                &abl,
                init_strat,
                Some(eager_fallback),
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}
/// Functional `park_jun` entrypoint.
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    sample_weight = None,
    max_iter = 100,
    is_metric = None,
    weights = None,
    device = "auto",
    precision_mode = "auto",
    random_state = None
))]
#[allow(clippy::too_many_arguments)]
fn park_jun<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    weights: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: &str,
    random_state: Option<&Bound<'py, PyAny>>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let _ = extract_dual_seed(None, random_state)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;

    let mut cfg = RegimeConfig::default();
    cfg.max_iter = max_iter;
    let mut abl = AblationConfig::default();
    abl.precision_mode = p_mode;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let gpu_factory = CudaGpuFactory;
            solve_owned_with_gpu(
                input,
                k,
                metric_kind,
                MethodKind::ParkJun,
                0.05,
                is_metric,
                weights_cow.as_deref(),
                Some(0),
                &cfg,
                &abl,
                InitStrategy::Auto,
                None,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}
/// Functional `d1_seeding` entrypoint.
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    sample_weight = None,
    seed = None,
    delta = 0.05,
    n_trials = None,
    is_metric = None,
    weights = None,
    rng = None,
    device = "auto",
    precision_mode = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn d1_seeding<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    sample_weight: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_opt1)] n_trials: Option<usize>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    weights: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: &str,
) -> PyResult<Py<PyArray1<i64>>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, None)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;

    let centers = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let gpu_factory = CudaGpuFactory;
            d1_seeding_standalone_owned_with_gpu(
                input,
                k,
                metric_kind,
                is_metric,
                weights_cow.as_deref(),
                seed_u64,
                delta,
                n_trials,
                p_mode,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, centers).unbind())
}

/// Functional `trimed_1medoid` entrypoint.
#[pyfunction]
#[pyo3(signature = (
    data,
    metric = "euclidean",
    is_metric = true,
    sample_weight = None,
    weights = None,
    device = "auto"
))]
fn trimed_1medoid<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    metric: &str,
    #[pyo3(from_py_with = extract_strict_bool_param)] is_metric: bool,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    device: &str,
) -> PyResult<(i64, f64)> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;

    let (best_idx, best_cost) = py
        .detach(|| {
            let gpu_factory = CudaGpuFactory;
            validate_cuda_availability(device_kind, Some(&gpu_factory))?;
            match &extracted {
                ExtractedData::F64 { vec, rows, cols } => {
                    if metric_kind == MetricKind::Precomputed && rows != cols {
                        return Err(FastMedoidError::InvalidParameter(format!(
                            "Precomputed D must be square 2D, got shape ({rows}, {cols})"
                        )));
                    }
                    core_trimed_1medoid(
                        Some(vec.as_slice()),
                        None,
                        *rows,
                        *cols,
                        metric_kind,
                        is_metric,
                        weights_cow.as_deref(),
                    )
                }
                ExtractedData::F32 { vec, rows, cols } => core_trimed_1medoid(
                    None,
                    Some(vec.as_slice()),
                    *rows,
                    *cols,
                    metric_kind,
                    is_metric,
                    weights_cow.as_deref(),
                ),
            }
        })
        .map_err(map_core_err)?;

    Ok((best_idx as i64, best_cost))
}

/// Functional `pairwise_distances` entrypoint.
#[pyfunction]
#[pyo3(signature = (
    x_a,
    x_b = None,
    metric = "euclidean",
    precision_mode = "auto",
    device = "auto"
))]
fn pairwise_distances<'py>(
    py: Python<'py>,
    x_a: &Bound<'py, PyAny>,
    x_b: Option<&Bound<'py, PyAny>>,
    metric: &str,
    precision_mode: &str,
    device: &str,
) -> PyResult<Py<PyArray2<f64>>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let ext_a = extract_2d_data(x_a)?;
    let ext_b = match x_b {
        Some(b) if !b.is_none() => Some(extract_2d_data(b)?),
        _ => None,
    };

    let (n_a, n_b, flat) = py
        .detach(|| {
            let gpu_factory = CudaGpuFactory;
            validate_cuda_availability(device_kind, Some(&gpu_factory))?;
            let (xa_f64, n_a, d_a, a_f32): (Vec<f64>, usize, usize, bool) = match ext_a {
                ExtractedData::F64 { vec, rows, cols } => (vec, rows, cols, false),
                ExtractedData::F32 { vec, rows, cols } => (
                    vec.into_iter().map(|v| v as f64).collect(),
                    rows,
                    cols,
                    true,
                ),
            };
            let xb_opt: Option<(Vec<f64>, usize)> = match ext_b {
                Some(ExtractedData::F64 { vec, rows, cols }) => {
                    if cols != d_a {
                        return Err(FastMedoidError::InvalidParameter(format!(
                            "x_b columns ({cols}) must match x_a columns ({d_a})"
                        )));
                    }
                    Some((vec, rows))
                }
                Some(ExtractedData::F32 { vec, rows, cols }) => {
                    if cols != d_a {
                        return Err(FastMedoidError::InvalidParameter(format!(
                            "x_b columns ({cols}) must match x_a columns ({d_a})"
                        )));
                    }
                    Some((vec.into_iter().map(|v| v as f64).collect(), rows))
                }
                None => None,
            };
            let n_b = xb_opt.as_ref().map(|v| v.1).unwrap_or(n_a);
            let res = core_pairwise_distances(
                &xa_f64,
                n_a,
                xb_opt.as_ref().map(|(v, nb)| (v.as_slice(), *nb)),
                d_a,
                metric_kind,
                p_mode,
                a_f32,
            )?;
            Ok((n_a, n_b, res))
        })
        .map_err(map_core_err)?;

    let arr1 = PyArray1::from_vec(py, flat);
    let arr2 = arr1
        .reshape([n_a, n_b])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr2.unbind())
}

#[allow(clippy::too_many_arguments)]
fn bandit_swap_py_impl<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    medoid_indices: &Bound<'py, PyAny>,
    metric: &str,
    delta: f64,
    max_iters: usize,
    tie_budget: usize,
    seed: Option<u64>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    is_metric: Option<bool>,
    tol: f64,
    top_q: usize,
    eb_tol: f64,
    adaptive_continuation: bool,
    ablation: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
    regime_used: &str,
    use_safe_alias: bool,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let meds = extract_medoid_indices(medoid_indices)?;
    if top_q == 0 {
        return Err(PyValueError::new_err("top_q must be >= 1, got 0"));
    }
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let gpu_factory = CudaGpuFactory;

    let opts = CVBanditOptions {
        delta,
        max_iters,
        tie_budget,
        tol,
        top_q,
        eb_tol,
        is_metric,
        adaptive_continuation,
        regime_used: regime_used.to_string(),
    };

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            if use_safe_alias {
                core_safe_bandit_swap_owned_with_gpu(
                    input,
                    &meds,
                    metric_kind,
                    w_vec.as_deref(),
                    seed,
                    &opts,
                    &abl,
                    device_kind,
                    Some(&gpu_factory),
                )
            } else {
                core_cv_bandit_swap_owned_with_gpu(
                    input,
                    &meds,
                    metric_kind,
                    w_vec.as_deref(),
                    seed,
                    &opts,
                    &abl,
                    device_kind,
                    Some(&gpu_factory),
                )
            }
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}
/// Functional `safe_bandit_swap` entrypoint (CV-Bandit++ refiner).
#[pyfunction]
#[pyo3(signature = (
    data,
    medoid_indices,
    metric = "euclidean",
    delta = 1e-3,
    max_iters = 3,
    tie_budget = 500,
    seed = None,
    sample_weight = None,
    weights = None,
    is_metric = None,
    tol = 1e-9,
    top_q = 64,
    eb_tol = 0.0,
    adaptive_continuation = false,
    ablation = None,
    rng = None,
    random_state = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn safe_bandit_swap<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    medoid_indices: &Bound<'py, PyAny>,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iters: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] tie_budget: usize,
    seed: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] top_q: usize,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] eb_tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_param)] adaptive_continuation: bool,
    ablation: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let seed_u64 = extract_triple_seed(seed, rng, random_state)?;
    bandit_swap_py_impl(
        py,
        data,
        medoid_indices,
        metric,
        delta,
        max_iters,
        tie_budget,
        seed_u64,
        sample_weight,
        weights,
        is_metric,
        tol,
        top_q,
        eb_tol,
        adaptive_continuation,
        ablation,
        device,
        precision_mode,
        "regime2_safe_bandit",
        true,
    )
}

/// Functional `cv_bandit_swap` entrypoint (CV-Bandit++ refiner).
#[pyfunction]
#[pyo3(signature = (
    data,
    medoid_indices,
    metric = "euclidean",
    delta = 1e-3,
    max_iters = 3,
    tie_budget = 500,
    seed = None,
    sample_weight = None,
    weights = None,
    is_metric = None,
    tol = 1e-9,
    top_q = 64,
    eb_tol = 0.0,
    adaptive_continuation = false,
    ablation = None,
    rng = None,
    random_state = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn cv_bandit_swap<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    medoid_indices: &Bound<'py, PyAny>,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iters: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] tie_budget: usize,
    seed: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] top_q: usize,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] eb_tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_param)] adaptive_continuation: bool,
    ablation: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let seed_u64 = extract_triple_seed(seed, rng, random_state)?;
    bandit_swap_py_impl(
        py,
        data,
        medoid_indices,
        metric,
        delta,
        max_iters,
        tie_budget,
        seed_u64,
        sample_weight,
        weights,
        is_metric,
        tol,
        top_q,
        eb_tol,
        adaptive_continuation,
        ablation,
        device,
        precision_mode,
        "regime2_cv_bandit",
        false,
    )
}

/// Functional `bandit_pam` entrypoint (Bandit BUILD + SafeBandit++ SWAP).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    sample_weight = None,
    weights = None,
    max_iter = 5,
    seed = None,
    delta = 1e-3,
    batch_size = 100,
    tie_budget = 500,
    tol = 1e-9,
    is_metric = None,
    ablation = None,
    rng = None,
    random_state = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn bandit_pam<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_2)] batch_size: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] tie_budget: usize,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    ablation: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, random_state)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let gpu_factory = CudaGpuFactory;

    let opts = BanditPamOptions {
        delta,
        batch_size,
        max_iter,
        tie_budget,
        tol,
        is_metric,
    };

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_bandit_pam_owned_with_gpu(
                input,
                k,
                metric_kind,
                w_vec.as_deref(),
                seed_u64,
                &opts,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}
/// Functional `clara` entrypoint (subsampled FasterPAM).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    sample_weight = None,
    weights = None,
    n_samples = 5,
    sample_size = None,
    seed = None,
    tol = 1e-9,
    is_metric = None,
    ablation = None,
    rng = None,
    random_state = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn clara<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] n_samples: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_opt1)] sample_size: Option<usize>,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    ablation: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, random_state)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let gpu_factory = CudaGpuFactory;

    let opts = ClaraOptions {
        n_samples,
        sample_size,
        tol,
        max_iter: 100,
        batch_size: 64,
        is_metric,
    };

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_clara_owned_with_gpu(
                input,
                k,
                metric_kind,
                w_vec.as_deref(),
                seed_u64,
                &opts,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}
/// Functional `clarans` entrypoint (randomized k-medoids local search).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    sample_weight = None,
    weights = None,
    num_local = 2,
    max_neighbor = None,
    seed = None,
    tol = 1e-9,
    is_metric = None,
    ablation = None,
    rng = None,
    random_state = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn clarans<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] num_local: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_opt1)] max_neighbor: Option<usize>,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    ablation: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, random_state)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let gpu_factory = CudaGpuFactory;

    let opts = ClaransOptions {
        num_local,
        max_neighbor,
        tol,
        is_metric,
    };

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_clarans_owned_with_gpu(
                input,
                k,
                metric_kind,
                w_vec.as_deref(),
                seed_u64,
                &opts,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

enum ParsedBipartiteInit {
    PamW,
    Lab,
    Build,
    D1,
    Random,
    Explicit(Vec<usize>),
}

fn extract_bipartite_init(obj_opt: Option<&Bound<'_, PyAny>>) -> PyResult<ParsedBipartiteInit> {
    let Some(obj) = obj_opt else {
        return Ok(ParsedBipartiteInit::PamW);
    };
    if obj.is_none() {
        return Ok(ParsedBipartiteInit::PamW);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_lowercase().as_str() {
            "pam_w" => Ok(ParsedBipartiteInit::PamW),
            "lab" => Ok(ParsedBipartiteInit::Lab),
            "build" => Ok(ParsedBipartiteInit::Build),
            "d1" => Ok(ParsedBipartiteInit::D1),
            "random" => Ok(ParsedBipartiteInit::Random),
            other => Err(PyValueError::new_err(format!(
                "Unknown init strategy '{other}'; expected 'pam_w', 'lab', 'build', 'd1', 'random', or array"
            ))),
        };
    }
    let vec = extract_non_bool_usize_vec(obj, "init", false)?;
    Ok(ParsedBipartiteInit::Explicit(vec))
}

/// Functional `build_boosted_sensitivity_coreset` entrypoint (Stage A, Theorem 6).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    epsilon = 0.05,
    sample_weight = None,
    weights = None,
    delta = 0.05,
    n_trials = None,
    coreset_cap = 10_000,
    seed = None,
    is_metric = None,
    precision_mode = "auto",
    rng = None,
    device = "auto",
    certified = false
))]
#[allow(clippy::too_many_arguments)]
fn build_boosted_sensitivity_coreset<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] epsilon: f64,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_opt1)] n_trials: Option<usize>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] coreset_cap: usize,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    precision_mode: &str,
    rng: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_certified)] certified: bool,
) -> PyResult<Py<PyDict>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, None)?;
    let extracted = extract_2d_data(data)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let mut rng_gen = FastRng::from_optional_seed(seed_u64);
            core_build_boosted_sensitivity_coreset_owned_with_gpu(
                input,
                k,
                metric_kind,
                epsilon,
                delta,
                n_trials,
                coreset_cap,
                is_metric,
                w_vec.as_deref(),
                p_mode,
                certified,
                &mut rng_gen,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    let dict = PyDict::new(py);
    let idx_arr = PyArray1::from_vec(py, res.indices.into_iter().map(|v| v as i64).collect());
    let w_arr = PyArray1::from_vec(py, res.weights);
    let rw_arr = PyArray1::from_vec(py, res.raw_weights);
    let sc_arr = PyArray1::from_vec(py, res.seed_centers.into_iter().map(|v| v as i64).collect());
    dict.set_item("indices", idx_arr)?;
    dict.set_item("weights", w_arr)?;
    dict.set_item("raw_weights", rw_arr)?;
    dict.set_item("r_w", res.r_w)?;
    dict.set_item("epsilon", res.epsilon)?;
    dict.set_item("epsilon_eff", res.epsilon_eff)?;
    dict.set_item("delta", res.delta)?;
    dict.set_item("p_exponent", res.p_exponent)?;
    dict.set_item("n_trials", res.n_trials)?;
    dict.set_item("alpha", res.alpha)?;
    dict.set_item("total_sensitivity", res.total_sensitivity)?;
    dict.set_item("seed_centers", sc_arr)?;
    dict.set_item("seed_cost", res.seed_cost)?;
    dict.set_item("is_exact", res.is_exact)?;
    dict.set_item("is_certified_coreset", res.is_certified_coreset)?;
    dict.set_item("m_bernstein", res.m_bernstein)?;
    dict.set_item("n_distance_evals", res.n_distance_evals)?;
    Ok(dict.unbind())
}

/// Functional `bipartite_pam` entrypoint (Stage B1).
#[pyfunction]
#[pyo3(signature = (
    data,
    clients,
    client_weights,
    k,
    metric = "euclidean",
    candidates = None,
    init = None,
    batch_size = 64,
    tol = 1e-9,
    max_iter = 100,
    seed = None,
    is_metric = None,
    ablation = None,
    random_state = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn bipartite_pam<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    clients: &Bound<'py, PyAny>,
    client_weights: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    candidates: Option<&Bound<'py, PyAny>>,
    init: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] batch_size: usize,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] max_iter: usize,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    ablation: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, random_state)?;
    let clients_vec = extract_non_bool_usize_vec(clients, "clients", false)?;
    let cw_vec = extract_dual_weights(Some(client_weights), None)?
        .ok_or_else(|| PyValueError::new_err("client_weights must be provided"))?;
    let cands_vec = extract_optional_usize_vec(candidates, "candidates")?;
    let parsed_init = extract_bipartite_init(init)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let mut rng = FastRng::from_optional_seed(seed_u64);
            let init_strat = match &parsed_init {
                ParsedBipartiteInit::PamW => BipartiteInit::PamW,
                ParsedBipartiteInit::Lab => BipartiteInit::Lab,
                ParsedBipartiteInit::Build => BipartiteInit::Build,
                ParsedBipartiteInit::D1 => BipartiteInit::D1,
                ParsedBipartiteInit::Random => BipartiteInit::Random,
                ParsedBipartiteInit::Explicit(v) => BipartiteInit::Explicit(v.as_slice()),
            };
            core_bipartite_pam_owned_with_gpu(
                input,
                &clients_vec,
                &cw_vec,
                k,
                metric_kind,
                cands_vec.as_deref(),
                init_strat,
                batch_size,
                tol,
                max_iter,
                is_metric,
                &abl,
                &mut rng,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `dual_bridge_escape_and_bound` entrypoint (Stage B2, Theorems 7 & 12).
#[pyfunction]
#[pyo3(signature = (
    data,
    coreset_indices,
    coreset_weights,
    full_weights,
    medoids_init,
    metric = "euclidean",
    r_w = 1.0,
    epsilon_eff = 0.05,
    delta = 0.05,
    max_iter = 60,
    upgrade_to_full_x = true,
    is_metric = None,
    tol = 1e-9,
    is_certified_coreset = false,
    precision_mode = "auto",
    device = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn dual_bridge_escape_and_bound<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    coreset_indices: &Bound<'py, PyAny>,
    coreset_weights: &Bound<'py, PyAny>,
    full_weights: &Bound<'py, PyAny>,
    medoids_init: &Bound<'py, PyAny>,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] r_w: f64,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] epsilon_eff: f64,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] max_iter: usize,
    #[pyo3(from_py_with = extract_strict_bool_param)] upgrade_to_full_x: bool,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_param)] is_certified_coreset: bool,
    precision_mode: &str,
    device: &str,
) -> PyResult<Py<PyDict>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let w_idx = extract_non_bool_usize_vec(coreset_indices, "coreset_indices", false)?;
    let w_core = extract_dual_weights(Some(coreset_weights), None)?
        .ok_or_else(|| PyValueError::new_err("coreset_weights must be provided"))?;
    let w_full = extract_dual_weights(Some(full_weights), None)?
        .ok_or_else(|| PyValueError::new_err("full_weights must be provided"))?;
    let meds_init = extract_non_bool_usize_vec(medoids_init, "medoids_init", false)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_dual_bridge_escape_and_bound_owned_with_gpu(
                input,
                &w_idx,
                &w_core,
                &w_full,
                &meds_init,
                metric_kind,
                r_w,
                epsilon_eff,
                delta,
                max_iter,
                upgrade_to_full_x,
                is_metric,
                tol,
                is_certified_coreset,
                p_mode,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    let dict = PyDict::new(py);
    let meds_arr = PyArray1::from_vec(py, res.medoid_indices.into_iter().map(|v| v as i64).collect());
    dict.set_item("medoid_indices", meds_arr)?;
    dict.set_item("total_deviation", res.total_deviation)?;
    dict.set_item("dual_lower_bound", res.dual_lower_bound)?;
    dict.set_item("duality_gap", res.duality_gap)?;
    dict.set_item("effective_epsilon", res.effective_epsilon)?;
    dict.set_item("rescaling_factor_rw", res.rescaling_factor_rw)?;
    dict.set_item("certificate_delta", res.certificate_delta)?;
    dict.set_item("certificate_pool", res.certificate_pool)?;
    dict.set_item("escaped", res.escaped)?;
    dict.set_item("L_W", res.l_w)?;
    dict.set_item("L_X", res.l_x)?;
    dict.set_item("n_distance_evals", res.n_distance_evals)?;
    Ok(dict.unbind())
}

/// Functional `snap_clusters_to_medoids` entrypoint (Stage C).
#[pyfunction]
#[pyo3(signature = (
    data,
    labels,
    current_medoids,
    metric = "euclidean",
    top_r = 8,
    sample_weight = None,
    weights = None,
    is_metric = None,
    seed = None,
    use_linf_bnb = true,
    rng = None,
    device = "auto",
    precision_mode = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn snap_clusters_to_medoids<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    labels: &Bound<'py, PyAny>,
    current_medoids: &Bound<'py, PyAny>,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] top_r: usize,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_param)] use_linf_bnb: bool,
    rng: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: &str,
) -> PyResult<Py<PyArray1<i64>>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, None)?;
    let lbls = extract_non_bool_usize_vec(labels, "labels", false)?;
    let meds = extract_non_bool_usize_vec(current_medoids, "current_medoids", false)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let out = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let mut rng_gen = FastRng::from_optional_seed(seed_u64);
            core_snap_clusters_to_medoids_owned_with_gpu(
                input,
                &lbls,
                &meds,
                metric_kind,
                top_r,
                w_vec.as_deref(),
                is_metric,
                use_linf_bnb,
                p_mode,
                &mut rng_gen,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, out).unbind())
}

/// Functional `batched_1medoid_exact` entrypoint (CSR-packed clusters, strict A1).
#[pyfunction]
#[pyo3(signature = (
    data,
    offsets,
    ordered_idx,
    metric = "euclidean",
    is_metric = true,
    sample_weight = None,
    weights = None,
    max_cluster_size = 512,
    fallback_trimed = false,
    use_linf_bnb = true,
    device = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn batched_1medoid_exact<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
    ordered_idx: &Bound<'py, PyAny>,
    metric: &str,
    #[pyo3(from_py_with = extract_strict_bool_param)] is_metric: bool,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] max_cluster_size: usize,
    #[pyo3(from_py_with = extract_strict_bool_param)] fallback_trimed: bool,
    #[pyo3(from_py_with = extract_strict_bool_param)] use_linf_bnb: bool,
    device: &str,
) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<f64>>, Py<PyArray1<bool>>)> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let off_vec = extract_non_bool_usize_vec(offsets, "offsets", false)?;
    let ord_vec = extract_non_bool_usize_vec(ordered_idx, "ordered_idx", true)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let (meds, costs, handled) = py
        .detach(|| {
            validate_cuda_availability(device_kind, Some(&gpu_factory))?;
            let input = extracted_to_solve_input(&extracted, metric_kind)?;
            core_batched_1medoid_exact(
                input,
                &off_vec,
                &ord_vec,
                metric_kind,
                is_metric,
                w_vec.as_deref(),
                max_cluster_size,
                fallback_trimed,
                use_linf_bnb,
            )
        })
        .map_err(map_core_err)?;

    Ok((
        PyArray1::from_vec(py, meds).unbind(),
        PyArray1::from_vec(py, costs).unbind(),
        PyArray1::from_vec(py, handled).unbind(),
    ))
}

/// Functional `dual_bridge_regime2` entrypoint (full Regime 2 pipeline).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    epsilon = 0.05,
    is_metric = None,
    sample_weight = None,
    weights = None,
    seed = None,
    config = None,
    ablation = None,
    device = "auto",
    certified = None,
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn dual_bridge_regime2<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] epsilon: f64,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
    ablation: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt_certified)] certified: Option<bool>,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, None)?;
    let mut cfg = extract_regime_config(config)?;
    if let Some(c) = certified {
        cfg.certified = c;
    }
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_run_regime2_pipeline_owned_with_gpu(
                input,
                k,
                metric_kind,
                epsilon,
                is_metric,
                w_vec.as_deref(),
                seed_u64,
                &cfg,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `regime2_cv_bandit_a3` entrypoint (strict A3 Regime 2 path).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    is_metric = None,
    sample_weight = None,
    weights = None,
    seed = None,
    config = None,
    ablation = None,
    device = "auto",
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn regime2_cv_bandit_a3<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    config: Option<&Bound<'py, PyAny>>,
    ablation: Option<&Bound<'py, PyAny>>,
    device: &str,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, None)?;
    let cfg = extract_regime_config(config)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_regime2_cv_bandit_a3_owned_with_gpu(
                input,
                k,
                metric_kind,
                is_metric,
                w_vec.as_deref(),
                seed_u64,
                &cfg,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `high_k_medoids` entrypoint (Pillar 4 SplitMerge-HighK).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    knn_k = 32,
    rng = None,
    weights = None,
    sample_weight = None,
    is_metric = None,
    device = "auto",
    tol = 1e-9,
    top_r = 8,
    max_iter = 5,
    random_state = None,
    small_cluster_batch_threshold = 512,
    ablation = None,
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn high_k_medoids<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] knn_k: usize,
    rng: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    device: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] top_r: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] max_iter: usize,
    random_state: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] small_cluster_batch_threshold: usize,
    ablation: Option<&Bound<'py, PyAny>>,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let seed = extract_dual_seed(rng, random_state)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_high_k_medoids_owned_with_gpu(
                input,
                k,
                metric_kind,
                knn_k,
                w_vec.as_deref(),
                is_metric,
                tol,
                top_r,
                max_iter,
                small_cluster_batch_threshold,
                seed,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `escape_local_traps` entrypoint (Theorem 15.1 localized 2-medoid trap escape).
#[pyfunction]
#[pyo3(signature = (
    data,
    medoid_indices,
    metric = "euclidean",
    weights = None,
    sample_weight = None,
    is_metric = None,
    tol = 1e-9,
    max_escapes = None,
    random_state = None,
    device = "auto",
    allow_1swap_split = true,
    ablation = None,
    rng = None,
    precision_mode = None
))]
#[allow(clippy::too_many_arguments)]
fn escape_local_traps<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    medoid_indices: &Bound<'py, PyAny>,
    metric: &str,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_opt0)] max_escapes: Option<usize>,
    random_state: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_param)] allow_1swap_split: bool,
    ablation: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    precision_mode: Option<&str>,
) -> PyResult<RustSolveTuple<'py>> {
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let seed = extract_dual_seed(rng, random_state)?;
    let meds = extract_medoid_indices(medoid_indices)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let mut abl = extract_ablation_config(ablation)?;
    if let Some(pm) = precision_mode {
        abl.precision_mode = PrecisionMode::parse(pm).map_err(map_core_err)?;
    }
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_escape_local_traps_owned_with_gpu(
                input,
                &meds,
                metric_kind,
                w_vec.as_deref(),
                is_metric,
                tol,
                max_escapes,
                allow_1swap_split,
                seed,
                &abl,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `classic_pam` entrypoint (exact BUILD + Classic PAM).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    init = None,
    weights = None,
    sample_weight = None,
    tol = 1e-9,
    max_iter = 100,
    random_state = None,
    seed = None,
    device = "auto",
    is_metric = None,
    precision_mode = "auto",
    ablation = None
))]
#[allow(clippy::too_many_arguments)]
fn classic_pam<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    init: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    random_state: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    precision_mode: &str,
    ablation: Option<&Bound<'py, PyAny>>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, random_state)?;
    let parsed_init = extract_init(init)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;

    let mut cfg = RegimeConfig::default();
    cfg.tol = tol;
    cfg.max_iter = max_iter;
    let mut abl = extract_ablation_config(ablation)?;
    apply_precision_mode_override(&mut abl, ablation, precision_mode)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let init_strat = match &parsed_init {
                ParsedInit::Auto => InitStrategy::Build,
                ParsedInit::Build => InitStrategy::Build,
                ParsedInit::Lab => InitStrategy::Lab,
                ParsedInit::Random => InitStrategy::Random,
                ParsedInit::D1 => InitStrategy::D1,
                ParsedInit::Explicit(v) => InitStrategy::Explicit(v.as_slice()),
            };
            solve_owned_with_gpu(
                input,
                k,
                metric_kind,
                MethodKind::ClassicPam,
                0.05,
                is_metric,
                weights_cow.as_deref(),
                seed_u64,
                &cfg,
                &abl,
                init_strat,
                None,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `fast_pam1` entrypoint (exact FastPAM1, optional TriShell & 1D candidates).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    init = None,
    weights = None,
    sample_weight = None,
    tol = 1e-9,
    max_iter = 100,
    random_state = None,
    seed = None,
    device = "auto",
    is_metric = None,
    use_trishell = true,
    eager_fallback = false,
    candidates = None,
    precision_mode = "auto",
    ablation = None
))]
#[allow(clippy::too_many_arguments)]
fn fast_pam1<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    init: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    random_state: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_strict_bool_param)] use_trishell: bool,
    #[pyo3(from_py_with = extract_strict_bool_param)] eager_fallback: bool,
    candidates: Option<&Bound<'py, PyAny>>,
    precision_mode: &str,
    ablation: Option<&Bound<'py, PyAny>>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, random_state)?;
    let parsed_init = extract_init(init)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;
    let cands_vec = extract_optional_usize_vec(candidates, "candidates")?;

    let mut cfg = RegimeConfig::default();
    cfg.tol = tol;
    cfg.max_iter = max_iter;
    let mut abl = extract_ablation_config(ablation)?;
    apply_precision_mode_override(&mut abl, ablation, precision_mode)?;
    abl.use_trishell &= use_trishell;
    abl.trishell_eager_fallback = eager_fallback;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            if let Some(ref cands) = cands_vec {
                return run_1d_candidates_bipartite(
                    extracted,
                    metric_kind,
                    k,
                    cands,
                    weights_cow.as_deref(),
                    &parsed_init,
                    64,
                    tol,
                    max_iter,
                    seed_u64,
                    is_metric,
                    &abl,
                    device_kind,
                );
            }
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let init_strat = match &parsed_init {
                ParsedInit::Auto => InitStrategy::Lab,
                ParsedInit::Build => InitStrategy::Build,
                ParsedInit::Lab => InitStrategy::Lab,
                ParsedInit::Random => InitStrategy::Random,
                ParsedInit::D1 => InitStrategy::D1,
                ParsedInit::Explicit(v) => InitStrategy::Explicit(v.as_slice()),
            };
            solve_owned_with_gpu(
                input,
                k,
                metric_kind,
                MethodKind::FastPam1,
                0.05,
                is_metric,
                weights_cow.as_deref(),
                seed_u64,
                &cfg,
                &abl,
                init_strat,
                Some(eager_fallback),
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `batched_faster_pam` entrypoint (exact Batched FasterPAM).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    init = None,
    weights = None,
    sample_weight = None,
    batch_size = 64,
    tol = 1e-9,
    max_iter = 100,
    random_state = None,
    seed = None,
    device = "auto",
    is_metric = None,
    candidates = None,
    precision_mode = "auto",
    ablation = None
))]
#[allow(clippy::too_many_arguments)]
fn batched_faster_pam<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    init: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] batch_size: usize,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    random_state: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    candidates: Option<&Bound<'py, PyAny>>,
    precision_mode: &str,
    ablation: Option<&Bound<'py, PyAny>>,
) -> PyResult<RustSolveTuple<'py>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, random_state)?;
    let parsed_init = extract_init(init)?;
    let extracted = extract_2d_data(data)?;
    let weights_cow = extract_dual_weights(sample_weight, weights)?;
    let cands_vec = extract_optional_usize_vec(candidates, "candidates")?;

    let mut cfg = RegimeConfig::default();
    cfg.batch_size = batch_size;
    cfg.tol = tol;
    cfg.max_iter = max_iter;
    let mut abl = extract_ablation_config(ablation)?;
    apply_precision_mode_override(&mut abl, ablation, precision_mode)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            if let Some(ref cands) = cands_vec {
                return run_1d_candidates_bipartite(
                    extracted,
                    metric_kind,
                    k,
                    cands,
                    weights_cow.as_deref(),
                    &parsed_init,
                    batch_size,
                    tol,
                    max_iter,
                    seed_u64,
                    is_metric,
                    &abl,
                    device_kind,
                );
            }
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let init_strat = match &parsed_init {
                ParsedInit::Auto => InitStrategy::Lab,
                ParsedInit::Build => InitStrategy::Build,
                ParsedInit::Lab => InitStrategy::Lab,
                ParsedInit::Random => InitStrategy::Random,
                ParsedInit::D1 => InitStrategy::D1,
                ParsedInit::Explicit(v) => InitStrategy::Explicit(v.as_slice()),
            };
            solve_owned_with_gpu(
                input,
                k,
                metric_kind,
                MethodKind::BatchedFasterPam,
                0.05,
                is_metric,
                weights_cow.as_deref(),
                seed_u64,
                &cfg,
                &abl,
                init_strat,
                None,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    solve_result_to_tuple(py, res)
}

/// Functional `faster_pam` entrypoint (alias delegating to `batched_faster_pam`).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    init = None,
    weights = None,
    sample_weight = None,
    batch_size = 64,
    tol = 1e-9,
    max_iter = 100,
    random_state = None,
    seed = None,
    device = "auto",
    is_metric = None,
    candidates = None,
    precision_mode = "auto",
    ablation = None
))]
#[allow(clippy::too_many_arguments)]
fn faster_pam<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    init: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] batch_size: usize,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_0)] max_iter: usize,
    random_state: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    candidates: Option<&Bound<'py, PyAny>>,
    precision_mode: &str,
    ablation: Option<&Bound<'py, PyAny>>,
) -> PyResult<RustSolveTuple<'py>> {
    batched_faster_pam(
        py,
        data,
        k,
        metric,
        init,
        weights,
        sample_weight,
        batch_size,
        tol,
        max_iter,
        random_state,
        seed,
        device,
        is_metric,
        candidates,
        precision_mode,
        ablation,
    )
}

/// Functional `build_init` standalone entrypoint (PAM BUILD initialization).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    weights = None,
    sample_weight = None,
    device = "auto",
    is_metric = None,
    precision_mode = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn build_init<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    precision_mode: &str,
) -> PyResult<Py<PyArray1<i64>>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let meds = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_build_init_standalone_owned_with_gpu(
                input,
                k,
                metric_kind,
                w_vec.as_deref(),
                is_metric,
                p_mode,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, meds).unbind())
}

/// Functional `lab_init` standalone entrypoint (Linear Approximative BUILD initialization).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "precomputed",
    weights = None,
    sample_weight = None,
    random_state = None,
    seed = None,
    device = "auto",
    is_metric = None,
    precision_mode = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn lab_init<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    random_state: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    precision_mode: &str,
) -> PyResult<Py<PyArray1<i64>>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, None, random_state)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let meds = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_lab_init_standalone_owned_with_gpu(
                input,
                k,
                metric_kind,
                w_vec.as_deref(),
                seed_u64,
                is_metric,
                p_mode,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, meds).unbind())
}

/// Functional `build_sensitivity_coreset` entrypoint returning `(indices, weights)`.
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    epsilon = 0.05,
    rng = None,
    seed = None,
    weights = None,
    sample_weight = None,
    device = "auto",
    delta = 0.05,
    is_metric = None,
    coreset_cap = 10_000,
    n_trials = None,
    precision_mode = "auto",
    certified = false
))]
#[allow(clippy::too_many_arguments)]
fn build_sensitivity_coreset<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] epsilon: f64,
    rng: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    device: &str,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] coreset_cap: usize,
    #[pyo3(from_py_with = extract_non_bool_usize_opt1)] n_trials: Option<usize>,
    precision_mode: &str,
    #[pyo3(from_py_with = extract_strict_bool_certified)] certified: bool,
) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<f64>>)> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, None)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let res = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            let mut rng_gen = FastRng::from_optional_seed(seed_u64);
            core_build_boosted_sensitivity_coreset_owned_with_gpu(
                input,
                k,
                metric_kind,
                epsilon,
                delta,
                n_trials,
                coreset_cap,
                is_metric,
                w_vec.as_deref(),
                p_mode,
                certified,
                &mut rng_gen,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    let idx_arr = PyArray1::from_vec(py, res.indices.into_iter().map(|v| v as i64).collect());
    let w_arr = PyArray1::from_vec(py, res.weights);
    Ok((idx_arr.unbind(), w_arr.unbind()))
}

/// Functional `coordinate_median` entrypoint (weighted coordinate-wise median).
#[pyfunction]
#[pyo3(signature = (
    data,
    weights = None,
    sample_weight = None
))]
fn coordinate_median<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;

    let out = py
        .detach(|| {
            let input = extracted_to_solve_input(&extracted, MetricKind::Euclidean)?;
            core_coordinate_median_standalone(input, w_vec.as_deref())
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, out).unbind())
}

/// Functional `weiszfeld_geometric_median` entrypoint (Weiszfeld geometric median).
#[pyfunction]
#[pyo3(signature = (
    data,
    weights = None,
    tol = 1e-7,
    max_iter = 100,
    sample_weight = None
))]
fn weiszfeld_geometric_median<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] tol: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] max_iter: usize,
    sample_weight: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;

    let out = py
        .detach(|| {
            let input = extracted_to_solve_input(&extracted, MetricKind::Euclidean)?;
            core_weiszfeld_geometric_median_standalone(input, w_vec.as_deref(), tol, max_iter)
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, out).unbind())
}

/// Functional `two_stage_importance_dp_seeding` entrypoint (Theorem 11 seeding).
#[pyfunction]
#[pyo3(signature = (
    data,
    k,
    metric = "euclidean",
    weights = None,
    sample_weight = None,
    rng = None,
    seed = None,
    is_metric = None,
    delta = 0.05,
    eps_0 = 0.1,
    n_sub = None,
    device = "auto",
    precision_mode = "auto"
))]
#[allow(clippy::too_many_arguments)]
fn two_stage_importance_dp_seeding<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_non_bool_usize_1)] k: usize,
    metric: &str,
    weights: Option<&Bound<'py, PyAny>>,
    sample_weight: Option<&Bound<'py, PyAny>>,
    rng: Option<&Bound<'py, PyAny>>,
    seed: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_opt)] is_metric: Option<bool>,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] delta: f64,
    #[pyo3(from_py_with = extract_non_bool_f64_param)] eps_0: f64,
    #[pyo3(from_py_with = extract_non_bool_usize_opt1)] n_sub: Option<usize>,
    device: &str,
    precision_mode: &str,
) -> PyResult<Py<PyArray1<i64>>> {
    let metric_kind = MetricKind::parse(metric).map_err(map_core_err)?;
    let device_kind = DeviceKind::parse(device).map_err(map_core_err)?;
    let p_mode = PrecisionMode::parse(precision_mode).map_err(map_core_err)?;
    let seed_u64 = extract_triple_seed(seed, rng, None)?;
    let w_vec = extract_dual_weights(sample_weight, weights)?;
    let extracted = extract_2d_data(data)?;
    let gpu_factory = CudaGpuFactory;

    let meds = py
        .detach(|| {
            let input = extracted_to_owned_solve_input(extracted, metric_kind)?;
            core_two_stage_importance_dp_seeding_standalone_owned_with_gpu(
                input,
                k,
                metric_kind,
                is_metric,
                w_vec.as_deref(),
                seed_u64,
                delta,
                eps_0,
                n_sub,
                p_mode,
                device_kind,
                Some(&gpu_factory),
            )
        })
        .map_err(map_core_err)?;

    Ok(PyArray1::from_vec(py, meds).unbind())
}

/// Native Rust extension module `fastmedoid._fastmedoid_rs`.
#[pymodule]
fn _fastmedoid_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    init_default_thread_pool();
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(metadata, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(classic_pam, m)?)?;
    m.add_function(wrap_pyfunction!(fast_pam1, m)?)?;
    m.add_function(wrap_pyfunction!(batched_faster_pam, m)?)?;
    m.add_function(wrap_pyfunction!(faster_pam, m)?)?;
    m.add_function(wrap_pyfunction!(trishell_fast_pam1, m)?)?;
    m.add_function(wrap_pyfunction!(park_jun, m)?)?;
    m.add_function(wrap_pyfunction!(build_init, m)?)?;
    m.add_function(wrap_pyfunction!(lab_init, m)?)?;
    m.add_function(wrap_pyfunction!(d1_seeding, m)?)?;
    m.add_function(wrap_pyfunction!(two_stage_importance_dp_seeding, m)?)?;
    m.add_function(wrap_pyfunction!(trimed_1medoid, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_distances, m)?)?;
    m.add_function(wrap_pyfunction!(safe_bandit_swap, m)?)?;
    m.add_function(wrap_pyfunction!(cv_bandit_swap, m)?)?;
    m.add_function(wrap_pyfunction!(bandit_pam, m)?)?;
    m.add_function(wrap_pyfunction!(clara, m)?)?;
    m.add_function(wrap_pyfunction!(clarans, m)?)?;
    m.add_function(wrap_pyfunction!(build_sensitivity_coreset, m)?)?;
    m.add_function(wrap_pyfunction!(build_boosted_sensitivity_coreset, m)?)?;
    m.add_function(wrap_pyfunction!(bipartite_pam, m)?)?;
    m.add_function(wrap_pyfunction!(dual_bridge_escape_and_bound, m)?)?;
    m.add_function(wrap_pyfunction!(snap_clusters_to_medoids, m)?)?;
    m.add_function(wrap_pyfunction!(coordinate_median, m)?)?;
    m.add_function(wrap_pyfunction!(weiszfeld_geometric_median, m)?)?;
    m.add_function(wrap_pyfunction!(batched_1medoid_exact, m)?)?;
    m.add_function(wrap_pyfunction!(dual_bridge_regime2, m)?)?;
    m.add_function(wrap_pyfunction!(regime2_cv_bandit_a3, m)?)?;
    m.add_function(wrap_pyfunction!(high_k_medoids, m)?)?;
    m.add_function(wrap_pyfunction!(escape_local_traps, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_bridge_metadata_matches_core_and_cuda() {
        assert_eq!(ping_impl(), "fastmedoid_rs:ok");
        assert_eq!(version_impl(), core_version());
        let (core_caps, cuda_comp, cuda_avail) = capability_snapshot();
        assert!(core_caps.core);
        assert!(core_caps.solver);
        assert_eq!(cuda_comp, cfg!(feature = "cuda"));
        assert_eq!(cuda_avail, cuda_available());
        assert!(core_caps.threads >= 1);
    }
}
