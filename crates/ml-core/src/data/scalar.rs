use std::{
    fmt::Debug,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// 数学标量
pub trait Scalar: Debug + Clone + Copy + PartialEq {
    /// 加法单位元
    fn zero() -> Self;

    /// 乘法单位元
    fn one() -> Self;

    /// 检查数值是否有限
    fn is_finite(&self) -> bool;
}

/// 实数域标量
///
/// 用于需要实数域运算和有序比较的算法
pub trait RealFieldScalar:
    Scalar
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
}

/// 整数
macro_rules! impl_scalar_int {
    ($($t:ty),* $(,)?) => {$(
        impl Scalar for $t {
            fn zero() -> Self { 0 }
            fn one() -> Self { 1 }
            #[inline]
            fn is_finite(&self) -> bool { true }
        }
    )*};
}

/// 浮点数
macro_rules! impl_scalar_float {
    ($($t:ty),* $(,)?) => {$(
        impl Scalar for $t {
            fn zero() -> Self { 0.0 }
            fn one() -> Self { 1.0 }
            #[inline]
            fn is_finite(&self) -> bool {
                <$t>::is_finite(*self)
            }
        }
    )*};
}

impl_scalar_int!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
impl_scalar_float!(f32, f64);

impl RealFieldScalar for f32 {}
impl RealFieldScalar for f64 {}

#[cfg(test)]
mod tests {
    use super::Scalar;

    #[test]
    fn test_scalar_is_finite() {
        // Integer values are always finite.
        assert!(0_i32.is_finite());
        assert!(i64::MAX.is_finite());

        // f32
        assert!(1.0_f32.is_finite());
        assert!((-1.0_f32).is_finite());
        assert!(!f32::NAN.is_finite());
        assert!(!f32::INFINITY.is_finite());
        assert!(!f32::NEG_INFINITY.is_finite());

        // f64
        assert!(1.0_f64.is_finite());
        assert!((-1.0_f64).is_finite());
        assert!(!f64::NAN.is_finite());
        assert!(!f64::INFINITY.is_finite());
        assert!(!f64::NEG_INFINITY.is_finite());
    }
}
