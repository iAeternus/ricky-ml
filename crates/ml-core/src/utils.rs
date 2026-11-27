use crate::{MlError, Result, Scalar};

/// 校验标量数组
pub fn validate_slice_finite<T: Scalar>(arr: &[T]) -> Result<()> {
    if arr.iter().any(|s| !s.is_finite()) {
        return Err(MlError::Numerical("scalar slice must be finite".into()));
    }
    Ok(())
}

/// 校验标量数值有限
pub fn validate_finite<T: Scalar>(value: T, name: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(MlError::Numerical(format!("{} is non-finite", name)));
    }
    Ok(())
}

/// 校验维度匹配
pub fn validate_dim_match(
    dim1: usize,
    dim1_name: &str,
    dim2: usize,
    dim2_name: &str,
) -> Result<()> {
    if dim1 != dim2 {
        return Err(MlError::Shape(format!(
            "{} and {} mismatch",
            dim1_name, dim2_name
        )));
    }
    Ok(())
}
