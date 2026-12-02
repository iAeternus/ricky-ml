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
/// 用于需要实数域运算和有序比较的算法。
/// 提供常用数学函数，使矩阵运算与激活函数可以泛型化。
pub trait RealFieldScalar:
    Scalar + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    /// 平方根
    fn sqrt(self) -> Self;

    /// 绝对值
    fn abs(self) -> Self;

    /// 自然指数
    fn exp(self) -> Self;

    /// 自然对数
    fn ln(self) -> Self;

    /// 双曲正切
    fn tanh(self) -> Self;

    /// ln(1 + x)，小数值下比 `ln(1 + x)` 更精确
    fn ln_1p(self) -> Self;

    /// 整数次幂
    fn powi(self, n: i32) -> Self;

    /// sqrt(a² + b²)，避免中间溢出
    fn hypot(self, other: Self) -> Self;

    /// 从 f64 转换（可能损失精度）
    fn from_f64(value: f64) -> Self;

    /// 转换为 f64
    fn to_f64(self) -> f64;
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

impl_scalar_int!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
impl_scalar_float!(f32, f64);

macro_rules! impl_real_field_scalar {
    ($($t:ty),* $(,)?) => {$(
        impl RealFieldScalar for $t {
            #[inline]
            fn sqrt(self) -> Self { <$t>::sqrt(self) }
            #[inline]
            fn abs(self) -> Self { <$t>::abs(self) }
            #[inline]
            fn exp(self) -> Self { <$t>::exp(self) }
            #[inline]
            fn ln(self) -> Self { <$t>::ln(self) }
            #[inline]
            fn tanh(self) -> Self { <$t>::tanh(self) }
            #[inline]
            fn ln_1p(self) -> Self { <$t>::ln_1p(self) }
            #[inline]
            fn powi(self, n: i32) -> Self { <$t>::powi(self, n) }
            #[inline]
            fn hypot(self, other: Self) -> Self { <$t>::hypot(self, other) }
            #[inline]
            fn from_f64(value: f64) -> Self { value as $t }
            #[inline]
            fn to_f64(self) -> f64 { self as f64 }
        }
    )*};
}

impl_real_field_scalar!(f32, f64);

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
