use ml_core::{Backend, Device, LinearAlgebraBackend, MlError, RealFieldScalar, Scalar, utils};
use nalgebra::{DMatrix, DVector, RealField};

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

impl<T> LinearAlgebraBackend<T> for CpuBackend
where
    T: RealFieldScalar + RealField,
{
    fn solve_least_squares(
        &self,
        design: &ml_core::Matrix<T>,
        targets: &[T],
        relative_tolerance: T,
    ) -> ml_core::Result<Vec<T>> {
        solve_least_squares_svd(design, targets, relative_tolerance)
    }
}

fn solve_least_squares_svd<T>(
    design: &ml_core::Matrix<T>,
    targets: &[T],
    relative_tolerance: T,
) -> ml_core::Result<Vec<T>>
where
    T: Scalar + RealField,
{
    utils::validate_dim_match(
        design.rows(),
        "design num_samples",
        targets.len(),
        "targets num_samples",
    )?;
    design.validate_non_empty()?;
    if !<T as Scalar>::is_finite(&relative_tolerance) || relative_tolerance <= <T as Scalar>::zero()
    {
        return Err(MlError::InvalidInput(
            "relative_tolerance must be positive".into(),
        ));
    }

    let a = DMatrix::from_row_slice(design.rows(), design.cols(), design.as_slice());
    let b = DVector::from_column_slice(targets);
    let svd = a.svd(true, true);
    let largest_singular_value = svd.singular_values.iter().copied().fold(
        <T as Scalar>::zero(),
        |a, b| {
            if a > b { a } else { b }
        },
    );
    let cutoff = relative_tolerance * largest_singular_value;
    let solution = svd
        .solve(&b, cutoff)
        .map_err(|e| MlError::Backend(format!("SVD least-squares solve failed: {e}")))?;
    let result: Vec<T> = solution.iter().copied().collect();
    utils::validate_scalar_slice(&result)?;
    Ok(result)
}
