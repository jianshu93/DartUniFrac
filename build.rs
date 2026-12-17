//! Compile native AMD code objects only for the optional ROCm backend.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_ROCM").is_none() {
        return;
    }
    assert!(
        env::var_os("CARGO_FEATURE_CUDA").is_none() && env::var_os("CARGO_FEATURE_METAL").is_none(),
        "Build rocm, cuda and metal in separate Cargo invocations"
    );
    for var in ["ROCM_PATH", "HIPCC", "HIP_PLATFORM", "DARTUNIFRAC_GPU_ARCH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let rocm = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let hipcc = env::var_os("HIPCC").map(PathBuf::from).unwrap_or_else(|| {
        let bundled = rocm.join("bin/hipcc");
        if bundled.is_file() {
            bundled
        } else {
            "hipcc".into()
        }
    });
    let arch = env::var("DARTUNIFRAC_GPU_ARCH").unwrap_or_else(|_| "gfx942".into());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in ["hamming", "striped"] {
        let src = format!("src/kernels/{name}.hip");
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new(&hipcc)
            .env("HIP_PLATFORM", "amd")
            .args([
                "--genco",
                "-O3",
                &format!("--offload-arch={arch}"),
                &src,
                "-o",
            ])
            .arg(out.join(format!("{name}.hsaco")))
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "Cannot run {} ({e}). Load ROCm or set ROCM_PATH or HIPCC.",
                    hipcc.display()
                )
            });
        assert!(
            status.success(),
            "HIP compilation failed for {src} ({arch})"
        );
    }
    println!("cargo:rustc-env=DARTUNIFRAC_GPU_ARCH={arch}");
    for lib in ["lib", "lib64"] {
        println!(
            "cargo:rustc-link-search=native={}",
            rocm.join(lib).display()
        );
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
