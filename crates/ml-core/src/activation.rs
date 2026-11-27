/// 数值稳定的 Sigmoid 函数
///
/// 将实数映射到 (0, 1)
///
/// 根据输入符号选择等价计算形式，避免指数溢出
#[inline]
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let exp = (-z).exp();
        1.0 / (1.0 + exp)
    } else {
        let exp = z.exp();
        exp / (1.0 + exp)
    }
}

/// 数值稳定的 Softplus 函数
///
/// 计算 ln(1 + exp(z))
///
/// 根据输入符号选择等价计算形式，避免指数溢出
/// 使用 ln_1p 提高小数值下的计算精度
#[inline]
pub fn softplus(z: f64) -> f64 {
    if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use super::{sigmoid, softplus};

    fn assert_approx(actual: f64, expected: f64) {
        const TOL: f64 = 1e-8;
        assert!(
            (actual - expected).abs() < TOL,
            "expected {expected}, got {actual}",
        );
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-12);
        assert!(sigmoid(1000.0).is_finite());
        assert!(sigmoid(-1000.0).is_finite());
    }

    #[test]
    fn test_softplus() {
        assert!((softplus(0.0) - 2.0_f64.ln()).abs() < 1e-12);
        assert!(softplus(1000.0).is_finite());
        assert!(softplus(-1000.0).is_finite());
    }

    #[test]
    fn test_sigmoid_basic_values() {
        assert_approx(sigmoid(0.0), 0.5);
        assert!(sigmoid(1.0) > 0.5);
        assert!(sigmoid(-1.0) < 0.5);
    }

    #[test]
    fn test_sigmoid_is_stable_at_extremes() {
        assert!(sigmoid(1000.0).is_finite());
        assert!(sigmoid(-1000.0).is_finite());

        assert_approx(sigmoid(1000.0), 1.0);
        assert_approx(sigmoid(-1000.0), 0.0);
    }

    #[test]
    fn test_softplus_basic_values() {
        assert_approx(softplus(0.0), 2.0_f64.ln());

        assert!(softplus(1.0) > 1.0);
        assert!(softplus(-1.0) > 0.0);
    }

    #[test]
    fn test_softplus_is_stable_at_extremes() {
        assert!(softplus(1000.0).is_finite());
        assert!(softplus(-1000.0).is_finite());

        assert_approx(softplus(1000.0), 1000.0);
        assert_approx(softplus(-1000.0), 0.0);
    }
}
