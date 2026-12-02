use crate::RealFieldScalar;

/// 数值稳定的 Sigmoid 函数
///
/// 将实数映射到 (0, 1)
///
/// 根据输入符号选择等价计算形式，避免指数溢出
#[inline]
pub fn sigmoid<T: RealFieldScalar>(z: T) -> T {
    if z >= T::zero() {
        let exp = (-z).exp();
        T::one() / (T::one() + exp)
    } else {
        let exp = z.exp();
        exp / (T::one() + exp)
    }
}

/// 数值稳定的 Softplus 函数
///
/// 计算 ln(1 + exp(z))
///
/// 根据输入符号选择等价计算形式，避免指数溢出
/// 使用 ln_1p 提高小数值下的计算精度
#[inline]
pub fn softplus<T: RealFieldScalar>(z: T) -> T {
    if z > T::zero() { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() }
}

/// ReLU 函数
#[inline]
pub fn relu<T: RealFieldScalar>(z: T) -> T {
    if z > T::zero() { z } else { T::zero() }
}

/// ReLU 导数
#[inline]
pub fn relu_prime<T: RealFieldScalar>(z: T) -> T {
    if z > T::zero() { T::one() } else { T::zero() }
}

/// tanh 函数
#[inline]
pub fn tanh<T: RealFieldScalar>(z: T) -> T {
    z.tanh()
}

/// Sigmoid 导数
#[inline]
pub fn sigmoid_prime<T: RealFieldScalar>(z: T) -> T {
    let s = sigmoid(z);
    s * (T::one() - s)
}

/// Softplus 导数（即 Sigmoid）
#[inline]
pub fn softplus_prime<T: RealFieldScalar>(z: T) -> T {
    sigmoid(z)
}

/// 数值稳定的 softmax（按最大值平移），空输入返回空向量
pub fn softmax<T: RealFieldScalar>(values: &[T]) -> Vec<T> {
    if values.is_empty() {
        return Vec::new();
    }
    let mut max = values[0];
    for &value in &values[1..] {
        if value > max {
            max = value;
        }
    }
    let exps: Vec<T> = values.iter().map(|&value| (value - max).exp()).collect();
    let sum = exps.iter().copied().fold(T::zero(), |a, b| a + b);
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_approx(actual: f64, expected: f64) {
        const TOL: f64 = 1e-8;
        assert!((actual - expected).abs() < TOL, "expected {expected}, got {actual}",);
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0_f64) - 0.5).abs() < 1e-12);
        assert!(sigmoid(1000.0_f64).is_finite());
        assert!(sigmoid(-1000.0_f64).is_finite());
    }

    #[test]
    fn test_softplus() {
        assert!((softplus(0.0_f64) - 2.0_f64.ln()).abs() < 1e-12);
        assert!(softplus(1000.0_f64).is_finite());
        assert!(softplus(-1000.0_f64).is_finite());
    }

    #[test]
    fn test_sigmoid_basic_values() {
        assert_approx(sigmoid(0.0_f64), 0.5);
        assert!(sigmoid(1.0_f64) > 0.5);
        assert!(sigmoid(-1.0_f64) < 0.5);
    }

    #[test]
    fn test_sigmoid_is_stable_at_extremes() {
        assert!(sigmoid(1000.0_f64).is_finite());
        assert!(sigmoid(-1000.0_f64).is_finite());

        assert_approx(sigmoid(1000.0_f64), 1.0);
        assert_approx(sigmoid(-1000.0_f64), 0.0);
    }

    #[test]
    fn test_softplus_basic_values() {
        assert_approx(softplus(0.0_f64), 2.0_f64.ln());

        assert!(softplus(1.0_f64) > 1.0);
        assert!(softplus(-1.0_f64) > 0.0);
    }

    #[test]
    fn test_softplus_is_stable_at_extremes() {
        assert!(softplus(1000.0_f64).is_finite());
        assert!(softplus(-1000.0_f64).is_finite());

        assert_approx(softplus(1000.0_f64), 1000.0);
        assert_approx(softplus(-1000.0_f64), 0.0);
    }

    #[test]
    fn test_relu_and_prime() {
        assert_eq!(relu(2.0_f64), 2.0);
        assert_eq!(relu(-2.0_f64), 0.0);
        assert_eq!(relu_prime(2.0_f64), 1.0);
        assert_eq!(relu_prime(-2.0_f64), 0.0);
    }

    #[test]
    fn test_tanh() {
        assert!((tanh(0.0_f64) - 0.0).abs() < 1e-12);
        assert!(tanh(1000.0_f64) <= 1.0 && tanh(1000.0_f64) > 0.99);
    }

    #[test]
    fn test_sigmoid_prime() {
        let s = sigmoid(0.0_f64);
        assert!((sigmoid_prime(0.0_f64) - s * (1.0 - s)).abs() < 1e-12);
        assert!(sigmoid_prime(1000.0_f64) < 1e-12);
    }

    #[test]
    fn test_softmax() {
        let values = [1.0_f64, 2.0, 3.0];
        let probs = softmax(&values);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(probs[2] > probs[1] && probs[1] > probs[0]);

        // 大数值下稳定
        let large = softmax(&[1000.0_f64, 1001.0, 1002.0]);
        assert!(large.iter().all(|p| p.is_finite()));
        assert!((large.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        assert!(softmax::<f64>(&[]).is_empty());
    }
}
