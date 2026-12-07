//! Build script: compiles GLSL 4.60 `GL_EXT_ray_query` shaders to SPIR-V (`glslc`) and
//! compiles the self-contained C11 Vulkan 1.4 RT-Core backend (`src/vk_rt_core.c`).

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/rt_point_in_tet.comp");
    println!("cargo:rerun-if-changed=shaders/rt_interface_probe.comp");
    println!("cargo:rerun-if-changed=src/vk_rt_core.c");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));

    // 1. Compile GLSL ray_query compute shaders to SPIR-V 1.5 (Vulkan 1.2+)
    for name in ["rt_point_in_tet", "rt_interface_probe"] {
        let src = format!("shaders/{name}.comp");
        let spv = out_dir.join(format!("{name}.spv"));
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.2", "-O", &src, "-o"])
            .arg(&spv)
            .status()
            .expect("glslc must be installed to compile Vulkan RT shaders");
        assert!(status.success(), "glslc failed compiling {src}");
    }

    // 2. Compile C11 Vulkan 1.4 RT-Core static helper library
    let obj = out_dir.join("vk_rt_core.o");
    let lib = out_dir.join("libvk_rt_core.a");
    let cc_status = Command::new("gcc")
        .args(["-O3", "-std=c11", "-Wall", "-Wextra", "-c", "src/vk_rt_core.c", "-o"])
        .arg(&obj)
        .status()
        .expect("gcc must be installed to compile vk_rt_core.c");
    assert!(cc_status.success(), "gcc failed compiling src/vk_rt_core.c");

    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("ar must be installed");
    assert!(ar_status.success(), "ar failed archiving libvk_rt_core.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=vk_rt_core");
    println!("cargo:rustc-link-lib=dylib=vulkan");
}
