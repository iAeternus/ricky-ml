use ml_core::{Backend, Device, LinearAlgebraBackend};

#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn device(&self) -> Device {
        Device::Cpu
    }

    fn name(&self) -> &'static str {
        "nalgebra-cpu"
    }
}

impl LinearAlgebraBackend for CpuBackend {
    fn solve_least_squares<T: ml_core::Scalar>(
        &self,
        design: &ml_core::Matrix<T>,
        targets: &[T],
        relative_tolerance: f64,
    ) -> ml_core::Result<Vec<T>> {
        todo!()
    }
}
