use ml_core::{Backend, Device, LinearAlgebraBackend, Matrix, MlError, RealFieldScalar, Scalar, utils};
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
    fn solve_least_squares(&self, design: &Matrix<T>, targets: &[T], relative_tolerance: T) -> ml_core::Result<Vec<T>> {
        solve_least_squares_svd(design, targets, relative_tolerance)
    }

    fn matmul(&self, a: &Matrix<T>, b: &Matrix<T>) -> ml_core::Result<Matrix<T>> {
        if a.cols() != b.rows() {
            return Err(MlError::Shape(format!("matrix multiply: {}x{} and {}x{}", a.rows(), a.cols(), b.rows(), b.cols())));
        }
        let lhs = DMatrix::from_row_slice(a.rows(), a.cols(), a.as_slice());
        let rhs = DMatrix::from_row_slice(b.rows(), b.cols(), b.as_slice());
        let product = lhs * rhs;
        // nalgebra 为列主序存储，需按行主序收集以匹配 `Matrix`
        let mut data = Vec::with_capacity(a.rows() * b.cols());
        for i in 0..a.rows() {
            for j in 0..b.cols() {
                data.push(product[(i, j)]);
            }
        }
        Matrix::new(a.rows(), b.cols(), data)
    }

    fn matvec(&self, a: &Matrix<T>, v: &[T]) -> ml_core::Result<Vec<T>> {
        if a.cols() != v.len() {
            return Err(MlError::Shape(format!("matvec: {}x{} matrix and vector of length {}", a.rows(), a.cols(), v.len())));
        }
        let lhs = DMatrix::from_row_slice(a.rows(), a.cols(), a.as_slice());
        let rhs = DVector::from_column_slice(v);
        let product = lhs * rhs;
        Ok(product.iter().copied().collect())
    }
}

fn solve_least_squares_svd<T>(design: &ml_core::Matrix<T>, targets: &[T], relative_tolerance: T) -> ml_core::Result<Vec<T>>
where
    T: Scalar + RealField,
{
    utils::validate_dim_match(design.rows(), "design num_samples", targets.len(), "targets num_samples")?;
    design.validate_non_empty()?;
    if !<T as Scalar>::is_finite(&relative_tolerance) || relative_tolerance <= <T as Scalar>::zero() {
        return Err(MlError::InvalidInput("relative_tolerance must be positive".into()));
    }

    let a = DMatrix::from_row_slice(design.rows(), design.cols(), design.as_slice());
    let b = DVector::from_column_slice(targets);
    let svd = a.svd(true, true);
    let largest_singular_value = svd
        .singular_values
        .iter()
        .copied()
        .fold(<T as Scalar>::zero(), |a, b| if a > b { a } else { b });
    let cutoff = relative_tolerance * largest_singular_value;
    let solution = svd
        .solve(&b, cutoff)
        .map_err(|e| MlError::Backend(format!("SVD least-squares solve failed: {e}")))?;
    let result: Vec<T> = solution.iter().copied().collect();
    utils::validate_slice_finite(&result)?;
    Ok(result)
}
