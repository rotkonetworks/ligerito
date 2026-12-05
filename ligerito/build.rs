// Build script for ligerito
// Prints warnings about performance optimizations during build

fn main() {
    // Check if SIMD instructions are enabled
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let has_pclmulqdq = std::env::var("CARGO_CFG_TARGET_FEATURE")
        .map(|features| features.split(',').any(|f| f == "pclmulqdq"))
        .unwrap_or(false);

    let has_std = std::env::var_os("CARGO_FEATURE_STD").is_some();
    let has_hw_accel = std::env::var_os("CARGO_FEATURE_HARDWARE_ACCEL").is_some();

    // Check if we're in release mode
    let profile = std::env::var("PROFILE").unwrap_or_default();
    let is_release = profile == "release";

    // With `std` + `hardware-accel`, runtime SIMD dispatch automatically activates
    // AVX-512 / AVX2 / PCLMULQDQ / NEON+PMULL without RUSTFLAGS. Only warn if
    // building without runtime dispatch (no_std without pclmulqdq, or hardware-accel disabled).
    if target_arch == "x86_64" && !has_pclmulqdq && !(has_std && has_hw_accel) && is_release {
        println!("cargo:warning=");
        println!(
            "cargo:warning=╔═══════════════════════════════════════════════════════════════════╗"
        );
        println!(
            "cargo:warning=║  PERFORMANCE WARNING: SIMD instructions not enabled!             ║"
        );
        println!(
            "cargo:warning=║                                                                   ║"
        );
        println!(
            "cargo:warning=║  This build will be 5-6x slower than optimized builds.           ║"
        );
        println!(
            "cargo:warning=║                                                                   ║"
        );
        println!(
            "cargo:warning=║  For optimal performance, rebuild with:                          ║"
        );
        println!(
            "cargo:warning=║    RUSTFLAGS=\"-C target-cpu=native\" cargo install ligerito      ║"
        );
        println!(
            "cargo:warning=║                                                                   ║"
        );
        println!(
            "cargo:warning=║  Or install from source:                                         ║"
        );
        println!(
            "cargo:warning=║    git clone https://github.com/rotkonetworks/ligerito            ║"
        );
        println!(
            "cargo:warning=║    cd ligerito                                                    ║"
        );
        println!(
            "cargo:warning=║    cargo install --path ligerito                                  ║"
        );
        println!(
            "cargo:warning=╚═══════════════════════════════════════════════════════════════════╝"
        );
        println!("cargo:warning=");
    }

    // Also warn if not release build
    if !is_release {
        println!("cargo:warning=DEBUG BUILD: Performance will be very slow. Use --release flag.");
    }
}
