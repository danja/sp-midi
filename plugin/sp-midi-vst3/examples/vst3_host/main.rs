//! The test host in `host.rs`, which loads the module with dlopen and so only
//! runs on Linux. `cargo test` builds examples on every platform.

#[cfg(target_os = "linux")]
mod host;

#[cfg(target_os = "linux")]
fn main() {
    host::main();
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("vst3_host only runs on Linux");
}
