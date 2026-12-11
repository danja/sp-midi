//! Where a candle core trains and evaluates: the CPU, or an NVIDIA card.
//!
//! The choice isn't recorded with the model. Checkpoints hold the same weights
//! either way, so a run can start on one device and resume on the other.
//! Generation always runs on the CPU (`lstm_cpu`, `transformer_cpu`).

use clap::ValueEnum;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum DeviceChoice {
    #[default]
    Cpu,
    /// The first NVIDIA card. Needs a build with the `cuda` cargo feature.
    Cuda,
}

#[cfg(feature = "candle")]
impl DeviceChoice {
    pub fn open(self) -> anyhow::Result<candle_core::Device> {
        match self {
            Self::Cpu => Ok(candle_core::Device::Cpu),
            #[cfg(feature = "cuda")]
            Self::Cuda => {
                use anyhow::Context;
                candle_core::Device::new_cuda(0)
                    .context("opening the NVIDIA card (does `nvidia-smi` list it?)")
            }
            #[cfg(not(feature = "cuda"))]
            Self::Cuda => anyhow::bail!(
                "this build has no GPU support; rebuild with `cargo build --release --features cuda`"
            ),
        }
    }
}

#[cfg(all(test, feature = "candle"))]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_cpu() {
        assert!(DeviceChoice::default().open().unwrap().is_cpu());
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn asking_for_a_gpu_without_support_is_an_error() {
        let error = DeviceChoice::Cuda.open().unwrap_err().to_string();
        assert!(error.contains("--features cuda"), "{error}");
    }
}
