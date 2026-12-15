// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<(PathBuf, PathBuf)> {
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let root = PathBuf::from(&cuda_path);
        let nvcc = root.join("bin").join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
        if nvcc.is_file() {
            return Some((nvcc, root));
        }
    }
    if let Ok(path_env) = env::var("PATH") {
        for dir in env::split_paths(&path_env) {
            let nvcc = dir.join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
            if nvcc.is_file() {
                if let Some(root) = dir.parent() {
                    return Some((nvcc, root.to_path_buf()));
                }
            }
        }
    }
    None
}

fn find_msvc_bin_dir() -> Option<PathBuf> {
    if let Ok(path_env) = env::var("PATH") {
        for dir in env::split_paths(&path_env) {
            if dir.join("cl.exe").is_file() {
                return Some(dir);
            }
        }
    }
    let pf86 = env::var("ProgramFiles(x86)").ok()?;
    let vswhere = PathBuf::from(pf86)
        .join("Microsoft Visual Studio")
        .join("Installer")
        .join("vswhere.exe");
    if !vswhere.is_file() {
        return None;
    }
    let out = Command::new(vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let install_path = String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string();
    if install_path.is_empty() {
        return None;
    }
    let msvc_root = Path::new(&install_path).join("VC").join("Tools").join("MSVC");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(msvc_root)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    for ver_dir in versions.into_iter().rev() {
        let host_x64 = ver_dir.join("bin").join("Hostx64").join("x64");
        if host_x64.join("cl.exe").is_file() {
            return Some(host_x64);
        }
    }
    None
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cuda_dir = manifest_dir.join("..").join("..").join("cuda");
    let cu_file = cuda_dir.join("fastmedoid_kernels.cu");
    let h_file = cuda_dir.join("fastmedoid_cuda.h");

    println!("cargo:rerun-if-changed={}", cu_file.display());
    println!("cargo:rerun-if-changed={}", h_file.display());
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let (nvcc, cuda_root) = find_nvcc().expect(
        "CUDA feature enabled, but nvcc was not found via CUDA_PATH or PATH",
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib_out = out_dir.join(if cfg!(windows) {
        "fastmedoid_kernels.lib"
    } else {
        "libfastmedoid_kernels.a"
    });

    let mut cmd = Command::new(&nvcc);
    cmd.arg("-arch=sm_89")
        .arg("-O3")
        .arg("-I")
        .arg(&cuda_dir);

    if cfg!(windows) {
        let msvc_bin = find_msvc_bin_dir().expect(
            "CUDA feature enabled on Windows, but cl.exe (VS BuildTools x64) was not found",
        );
        cmd.arg("-allow-unsupported-compiler")
            .arg("-ccbin")
            .arg(&msvc_bin)
            .arg("-Xcompiler")
            .arg("/MD")
            .arg("-lib");
    } else {
        cmd.arg("-Xcompiler").arg("-fPIC").arg("-lib");
    }

    cmd.arg(&cu_file).arg("-o").arg(&lib_out);

    let status = cmd.status().expect("Failed to execute nvcc");
    assert!(
        status.success(),
        "nvcc compilation of '{}' failed with status {}",
        cu_file.display(),
        status
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if cfg!(windows) {
        let cuda_lib = cuda_root.join("lib").join("x64");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-lib=static=fastmedoid_kernels");
        println!("cargo:rustc-link-lib=cudart_static");
        println!("cargo:rustc-link-lib=cublas");
    } else {
        let cuda_lib = cuda_root.join("lib64");
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-lib=static=fastmedoid_kernels");
        println!("cargo:rustc-link-lib=cudart_static");
        println!("cargo:rustc-link-lib=cublas");
    }
}
