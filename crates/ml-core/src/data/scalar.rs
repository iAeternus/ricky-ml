use std::fmt::Debug;

mod sealed {
    pub trait Sealed {}
}

/// 标量
pub trait Scalar: sealed::Sealed + Clone + Copy + Debug {
    fn zero() -> Self;
    fn one() -> Self;

    /// 整数永远视为 finite；浮点需要检查 NaN/±Inf
    fn is_finite(&self) -> bool;
}

/// 整数
macro_rules! impl_scalar_int {
    ($($t:ty),* $(,)?) => {$(
        impl sealed::Sealed for $t {}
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
        impl sealed::Sealed for $t {}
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
