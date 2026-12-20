use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compiler = env::var_os("GLSLANG_VALIDATOR").unwrap_or_else(|| "glslangValidator".into());
    let mut native_f16 = [false, false];
    for (name, compiled) in ["mma_f16.comp", "mma16_f16.comp"]
        .into_iter()
        .zip(native_f16.iter_mut())
    {
        // Never let a failed or skipped compilation reuse a previous build's SPV.
        let dest = out.join(name).with_extension("spv");
        let _ = fs::remove_file(&dest);
        let path = PathBuf::from("shaders").join(name);
        let result = Command::new(&compiler)
            .args(["-V", "--target-env", "vulkan1.2", "-o"])
            .arg(&dest)
            .arg(&path)
            .status();
        let produced = matches!(&result, Ok(status) if status.success())
            && fs::metadata(&dest).is_ok_and(|meta| meta.len() > 0);
        if produced {
            *compiled = true;
        } else {
            let _ = fs::remove_file(&dest);
            println!(
                "cargo:warning=native FP16 cooperative kernel {name} unavailable with this GLSL compiler; no FP16 SPV will be included"
            );
        }
    }
    let dot2 = out.join("gemm_f16_dot2.spv");
    let _ = fs::remove_file(&dot2);
    let dot2_result = Command::new(&compiler)
        .args(["-V", "--target-env", "vulkan1.2", "-o"])
        .arg(&dot2)
        .arg(PathBuf::from("shaders").join("gemm_f16_dot2.comp"))
        .status();
    if !matches!(&dot2_result, Ok(status) if status.success())
        || !fs::metadata(&dot2).is_ok_and(|meta| meta.len() > 0)
    {
        let _ = fs::remove_file(&dot2);
        fs::write(&dot2, []).unwrap();
        println!(
            "cargo:warning=gemm_f16_dot2.comp unavailable with this GLSL compiler; writing empty SPV"
        );
    }
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|p| p.to_str()) != Some("comp") {
            continue;
        }
        let dest = out.join(path.file_name().unwrap()).with_extension("spv");
        let mma = path.ends_with("vae_linear.comp")
            || path.ends_with("vae7.comp")
            || path.ends_with("mma.comp")
            || path.ends_with("mma16.comp")
            || path.ends_with("mma_f16.comp")
            || path.ends_with("mma16_f16.comp")
            || path.ends_with("pack_kv.comp")
            || path.ends_with("short.comp")
            || path.ends_with("short_split.comp")
            || path.ends_with("mlp_gate.comp")
            || path.ends_with("mlp_down.comp")
            || path.ends_with("mlp_cta.comp")
            || path.ends_with("attn_proj.comp")
            || path.ends_with("attention_mma.comp");
        if path.ends_with("mma_f16.comp")
            || path.ends_with("mma16_f16.comp")
            || path.ends_with("gemm_f16_dot2.comp")
        {
            continue;
        }
        let api = if mma { "vulkan1.2" } else { "vulkan1.1" };
        if path.ends_with("adaln.comp") {
            let status = Command::new(&compiler)
                .args(["-V", "--target-env", api, "-DPACK_ADALN=1", "-o"])
                .arg(out.join("adaln_pack.spv"))
                .arg(&path)
                .status()
                .expect("unable to compile packed AdaLN");
            assert!(status.success(), "packed AdaLN compilation failed");
        }
        let status = Command::new(&compiler)
            .args(["-V", "--target-env", api, "-o"])
            .arg(&dest)
            .arg(&path)
            .status()
            .expect("Vulkan build needs glslangValidator (or set GLSLANG_VALIDATOR to its path)");
        let optional_f16 = path.ends_with("gemm_f16.comp") || path.ends_with("gemv_f16.comp");
        if (mma || optional_f16) && !status.success() {
            println!("cargo:warning=optional Vulkan kernel {} unavailable with this GLSL compiler, writing empty SPV", path.display());
            fs::write(&dest, []).unwrap();
            continue;
        }
        assert!(
            status.success(),
            "GLSL compilation failed: {}",
            path.display()
        );
    }
    // The Rust side learns availability from this generated file. The empty
    // fallback is an explicit unavailable marker, never an executable SPIR-V.
    let spv = |ok: bool, name: &str| {
        if ok {
            format!("include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}\"))")
        } else {
            "&[]".to_string()
        }
    };
    fs::write(
        out.join("native_f16.rs"),
        format!(
            "pub(super) const F16_SHADER: &[u8] = {};\npub(super) const F16_SHORT_SHADER: &[u8] = {};\n",
            spv(native_f16[0], "mma_f16.spv"),
            spv(native_f16[1], "mma16_f16.spv"),
        ),
    )
    .unwrap();
}
