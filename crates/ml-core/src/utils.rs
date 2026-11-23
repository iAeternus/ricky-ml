use crate::{MlError, Result, Scalar};

/// 校验标量数组
pub fn validate_scalar_slice<T: Scalar>(arr: &[T]) -> Result<()> {
    if arr.iter().any(|s| !s.is_finite()) {
        return Err(MlError::InvalidInput("scalar slice must be finite".into()));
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
