use ml_core::{LinearAlgebraBackend, Matrix, MlError, Predictor, Result, utils};

use crate::LinearRegression;

#[derive(Debug, Clone)]
pub struct PolynomialFeatures {
    degree: usize,
    n_features: Option<usize>,
    exponents: Vec<Vec<u32>>,
}

impl PolynomialFeatures {
    pub fn new(degree: usize) -> Result<Self> {
        if degree == 0 {
            return Err(MlError::InvalidInput(
                "polynomial degree must be >= 1".into(),
            ));
        }
        Ok(Self {
            degree,
            n_features: None,
            exponents: Vec::new(),
        })
    }

    pub fn fit(&mut self, x: &Matrix<f64>) -> Result<()> {
        fn dfs(n: usize, remaining: usize, pos: usize, curr: &mut [u32], out: &mut Vec<Vec<u32>>) {
            if pos + 1 == n {
                curr[pos] = remaining as u32;
                out.push(curr.to_vec());
                return;
            }
            for value in 0..=remaining {
                curr[pos] = value as u32;
                dfs(n, remaining - value, pos + 1, curr, out);
            }
        }

        x.validate_non_empty()?;
        self.exponents.clear();

        for total_degree in 1..=self.degree {
            let mut curr = vec![0u32; x.cols()];
            dfs(x.cols(), total_degree, 0, &mut curr, &mut self.exponents);
        }

        self.n_features = Some(x.cols());

        Ok(())
    }

    pub fn transform(&self, x: &Matrix<f64>) -> Result<Matrix<f64>> {
        let n_features = self.n_features.ok_or(MlError::NotFitted)?;
        utils::validate_dim_match(x.cols(), "input n_features", n_features, "n_features")?;
        let mut out = Matrix::zeros(x.rows(), self.exponents.len());
        for i in 0..x.rows() {
            for (j, powers) in self.exponents.iter().enumerate() {
                let mut value = 1.0;
                for k in 0..n_features {
                    value *= x[(i, k)].powi(powers[k] as i32);
                }
                out[(i, j)] = value;
            }
        }
        utils::validate_slice_finite(out.as_slice())?;
        Ok(out)
    }

    pub fn fit_transform(&mut self, x: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.fit(x)?;
        self.transform(x)
    }

    pub fn output_features(&self) -> usize {
        self.exponents.len()
    }
}

#[derive(Debug, Clone)]
pub struct PolynomialRegression {
    features: PolynomialFeatures,
    linear: LinearRegression,
}

impl PolynomialRegression {
    pub fn new(degree: usize) -> Result<Self> {
        Ok(Self {
            features: PolynomialFeatures::new(degree)?,
            linear: LinearRegression::default(),
        })
    }

    pub fn fit<B>(&mut self, x: &Matrix<f64>, y: &[f64], backend: &B) -> Result<()>
    where
        B: LinearAlgebraBackend<f64>,
    {
        // 在临时对象上完成特征变换
        let mut features = self.features.clone();
        let mapped = features.fit_transform(x)?;

        // 在临时模型上完成线性回归
        let mut linear = self.linear.clone();
        linear.fit(&mapped, y, backend)?;

        // 拟合操作要么完整成功，要么完全不改变原模型
        self.features = features;
        self.linear = linear;

        Ok(())
    }

    pub fn predict_one(&self, x: &[f64]) -> Result<f64> {
        let matrix = ml_core::Matrix::new(1, x.len(), x.to_vec())?;
        let mapped = self.features.transform(&matrix)?;
        self.linear.predict_one(mapped.row(0)?)
    }
}

impl Predictor<f64> for PolynomialRegression {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix<f64>) -> Result<Self::Output> {
        let mapped = self.features.transform(x)?;
        self.linear.predict(&mapped)
    }
}

#[cfg(test)]
mod tests {
    use super::{PolynomialFeatures, PolynomialRegression};
    use ml_backend::CpuBackend;
    use ml_core::{Matrix, MlError, Predictor, Result};

    fn assert_approx(actual: f64, expected: f64) {
        const TOL: f64 = 1e-8;
        assert!(
            (actual - expected).abs() < TOL,
            "expected {expected}, got {actual}, tolerance = {TOL}"
        );
    }

    /// 一维二次函数：
    /// y = 1 + 2x + 3x²
    fn quadratic_dataset() -> Result<(Matrix<f64>, Vec<f64>)> {
        let x = Matrix::new(5, 1, vec![-2.0, -1.0, 0.0, 1.0, 2.0])?;
        let y = vec![9.0, 2.0, 1.0, 6.0, 17.0];
        Ok((x, y))
    }

    #[test]
    fn test_new_rejects_zero_degree() {
        assert!(matches!(
            PolynomialFeatures::new(0),
            Err(MlError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_transform_before_fit() -> Result<()> {
        let features = PolynomialFeatures::new(2)?;
        let x = Matrix::new(1, 2, vec![1.0, 2.0])?;
        assert!(matches!(features.transform(&x), Err(MlError::NotFitted)));
        Ok(())
    }

    #[test]
    fn test_fit_generates_expected_feature_count() -> Result<()> {
        let x = Matrix::new(1, 2, vec![2.0, 3.0])?;
        let mut features = PolynomialFeatures::new(2)?;

        features.fit(&x)?;

        // q = C(p + d, d) - 1
        //   = C(2 + 2, 2) - 1
        //   = 5
        assert_eq!(features.output_features(), 5);
        Ok(())
    }

    #[test]
    fn test_transform_generates_expected_values() -> Result<()> {
        let x = Matrix::new(1, 2, vec![2.0, 3.0])?;
        let mut features = PolynomialFeatures::new(2)?;
        let transformed = features.fit_transform(&x)?;
        assert_eq!(transformed.shape(), (1, 5));

        // 当前 DFS 的指数枚举顺序：
        // x2, x1, x2², x1x2, x1²
        // x1 = 2, x2 = 3
        // => 3, 2, 9, 6, 4
        let expected = [3.0, 2.0, 9.0, 6.0, 4.0];
        let actual = transformed.row(0)?;
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_approx(*a, *e);
        }

        Ok(())
    }

    #[test]
    fn test_degree_three_feature_count() -> Result<()> {
        let x = Matrix::new(1, 2, vec![1.0, 2.0])?;
        let mut features = PolynomialFeatures::new(3)?;

        features.fit(&x)?;

        // q = C(2 + 3, 3) - 1 = 9
        assert_eq!(features.output_features(), 9);
        Ok(())
    }

    #[test]
    fn test_transform_rejects_feature_dimension_mismatch() -> Result<()> {
        let train_x = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
        let test_x = Matrix::new(1, 3, vec![1.0, 2.0, 3.0])?;
        let mut features = PolynomialFeatures::new(2)?;

        features.fit(&train_x)?;

        assert!(matches!(
            features.transform(&test_x),
            Err(MlError::Shape(_))
        ));
        Ok(())
    }

    #[test]
    fn test_transform_detects_overflow() -> Result<()> {
        let x = Matrix::new(1, 1, vec![1e200])?;
        let mut features = PolynomialFeatures::new(2)?;

        features.fit(&x)?;

        // (1e200)² = 1e400，超出 f64 的有限范围
        assert!(matches!(features.transform(&x), Err(MlError::Numerical(_))));
        Ok(())
    }

    #[test]
    fn test_predict_before_fit() -> Result<()> {
        let model = PolynomialRegression::new(2)?;
        assert!(matches!(model.predict_one(&[1.0]), Err(MlError::NotFitted)));

        let x = Matrix::new(1, 1, vec![1.0])?;
        assert!(matches!(model.predict(&x), Err(MlError::NotFitted)));

        Ok(())
    }

    #[test]
    fn test_polynomial_regression_quadratic() -> Result<()> {
        let backend = CpuBackend;
        let (x, y) = quadratic_dataset()?;
        let mut model = PolynomialRegression::new(2)?;

        model.fit(&x, &y, &backend)?;

        // 批量预测
        let predictions = model.predict(&x)?;
        assert_eq!(predictions.len(), y.len());
        for (actual, predicted) in y.iter().zip(&predictions) {
            assert_approx(*predicted, *actual);
        }

        // 单样本预测
        // y = 1 + 2*3 + 3*3² = 34
        let prediction = model.predict_one(&[3.0])?;
        assert_approx(prediction, 34.0);

        // 训练集 MSE
        let mse = y
            .iter()
            .zip(&predictions)
            .map(|(actual, predicted)| (actual - predicted).powi(2))
            .sum::<f64>()
            / y.len() as f64;
        assert!(mse < 1e-12);

        Ok(())
    }

    #[test]
    fn test_predict_rejects_feature_dimension_mismatch() -> Result<()> {
        let backend = CpuBackend;
        let (x, y) = quadratic_dataset()?;
        let mut model = PolynomialRegression::new(2)?;

        model.fit(&x, &y, &backend)?;

        assert!(matches!(
            model.predict_one(&[1.0, 2.0]),
            Err(MlError::Shape(_))
        ));
        let bad_x = Matrix::new(1, 2, vec![1.0, 2.0])?;
        assert!(matches!(model.predict(&bad_x), Err(MlError::Shape(_))));

        Ok(())
    }

    #[test]
    fn test_failed_refit_preserves_previous_model() -> Result<()> {
        let backend = CpuBackend;
        let (x, y) = quadratic_dataset()?;
        let mut model = PolynomialRegression::new(2)?;

        // 第一次拟合成功
        model.fit(&x, &y, &backend)?;
        let prediction_before = model.predict_one(&[3.0])?;

        // 第二次拟合使用两个特征，但目标数量不匹配
        let invalid_x = Matrix::new(5, 2, vec![1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0])?;
        let invalid_y = vec![1.0, 2.0, 3.0];

        assert!(matches!(
            model.fit(&invalid_x, &invalid_y, &backend),
            Err(MlError::Shape(_))
        ));

        // 失败后旧模型仍然可以正常预测
        let prediction_after = model.predict_one(&[3.0])?;

        assert_approx(prediction_before, 34.0);
        assert_approx(prediction_after, prediction_before);

        Ok(())
    }
}
