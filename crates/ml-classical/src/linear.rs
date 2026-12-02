use ml_core::{LinearAlgebraBackend, Matrix, MlError, Predictor, Result, utils};

const RANK_TOL: f64 = 1e-12;

/// 线性回归
#[derive(Debug, Clone, Default)]
pub struct LinearRegression {
    params: Option<Params>,
}

#[derive(Debug, Clone)]
struct Params {
    coef: Vec<f64>,
    bias: f64,
}

/// 线性回归配置
#[derive(Debug, Clone, Copy)]
pub struct LinearConfig {
    /// L2 正则化强度（Ridge），不对偏置正则化
    pub l2: f64,
}

impl Default for LinearConfig {
    fn default() -> Self {
        Self { l2: 0.0 }
    }
}

impl LinearConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.l2.is_finite() || self.l2 < 0.0 {
            return Err(MlError::InvalidInput("invalid linear regression configuration".into()));
        }
        Ok(())
    }
}

impl LinearRegression {
    /// 拟合模型
    pub fn fit<B>(&mut self, x: &Matrix<f64>, y: &[f64], backend: &B) -> Result<()>
    where
        B: LinearAlgebraBackend<f64>,
    {
        self.fit_with_config(x, y, LinearConfig::default(), backend)
    }

    /// 带配置拟合（支持 Ridge 正则化）
    pub fn fit_with_config<B>(&mut self, x: &Matrix<f64>, y: &[f64], config: LinearConfig, backend: &B) -> Result<()>
    where
        B: LinearAlgebraBackend<f64>,
    {
        x.validate_non_empty()?;
        utils::validate_dim_match(x.rows(), "num_samples", y.len(), "num_targets")?;
        utils::validate_slice_finite(x.as_slice())?;
        utils::validate_slice_finite(y)?;
        config.validate()?;

        let (n, p) = x.shape();
        let cols = p
            .checked_add(1)
            .ok_or_else(|| MlError::Shape("design matrix size overflow".into()))?;

        // 构造增广设计矩阵，第一列为截距项
        let design = Matrix::from_fn(n, cols, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] })?;

        // Ridge：追加 sqrt(l2) * D 行，D 不对偏置（第 0 列）正则化
        let (augmented, targets) = if config.l2 > 0.0 {
            let mut aug = Matrix::zeros(n + p, cols);
            for i in 0..n {
                for j in 0..cols {
                    aug[(i, j)] = design[(i, j)];
                }
            }
            let scale = config.l2.sqrt();
            for j in 1..cols {
                aug[(n + j - 1, j)] = scale;
            }
            let mut target = y.to_vec();
            target.resize(n + p, 0.0);
            (aug, target)
        } else {
            (design, y.to_vec())
        };

        let sol = backend.solve_least_squares(&augmented, &targets, RANK_TOL)?;
        if sol.len() != cols {
            return Err(MlError::Backend(format!("least-squares solution has {} coefficients, expected {cols}", sol.len())));
        }

        // 更新模型参数
        self.params = Some(Params { coef: sol[1..].to_vec(), bias: sol[0] });

        Ok(())
    }

    /// 返回模型的特征系数
    pub fn coefficients(&self) -> Option<&[f64]> {
        self.params.as_ref().map(|p| p.coef.as_slice())
    }

    /// 返回模型截距
    pub fn intercept(&self) -> Option<f64> {
        self.params.as_ref().map(|p| p.bias)
    }

    /// 检查模型是否已经拟合
    pub fn is_fitted(&self) -> bool {
        self.params.is_some()
    }

    /// 单样本预测
    pub fn predict_one(&self, x: &[f64]) -> Result<f64> {
        let p = self.params.as_ref().ok_or(MlError::NotFitted)?;
        Self::predict_row(p, x)
    }

    fn predict_row(p: &Params, x: &[f64]) -> Result<f64> {
        utils::validate_dim_match(x.len(), "num_targets", p.coef.len(), "num_features")?;
        utils::validate_slice_finite(x)?;
        Self::predict_row_unchecked(p, x)
    }

    /// 单样本预测，调用者需保证维度匹配与输入有限
    fn predict_row_unchecked(p: &Params, x: &[f64]) -> Result<f64> {
        let y_hat = p.bias + x.iter().zip(&p.coef).map(|(xi, wi)| xi * wi).sum::<f64>();
        if !y_hat.is_finite() {
            return Err(MlError::InvalidInput("linear regression prediction is non-finite".into()));
        }

        Ok(y_hat)
    }
}

impl Predictor<f64> for LinearRegression {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix<f64>) -> Result<Self::Output> {
        let p = self.params.as_ref().ok_or(MlError::NotFitted)?;
        utils::validate_dim_match(x.cols(), "input_features", p.coef.len(), "num_features")?;
        utils::validate_slice_finite(x.as_slice())?;
        (0..x.rows())
            .map(|i| Self::predict_row_unchecked(p, x.row_unchecked(i)))
            .collect()
    }

    fn is_fitted(&self) -> bool {
        self.params.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_backend::CpuBackend;

    fn assert_approx(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-8, "expected {expected}, got {actual}");
    }

    #[test]
    fn test_linear_regression() -> Result<()> {
        let backend = CpuBackend;
        let mut model = LinearRegression::default();

        // y = 3 + 2*x1 - 4*x2
        let x = Matrix::new(5, 2, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0])?;
        let y = vec![3.0, 5.0, -1.0, 1.0, 3.0];

        // 1. 初始状态
        assert!(!model.is_fitted());
        assert!(model.coefficients().is_none());
        assert!(model.intercept().is_none());
        assert!(matches!(model.predict_one(&[1.0, 2.0]), Err(MlError::NotFitted)));

        // 2. 拟合模型
        model.fit(&x, &y, &backend)?;
        assert!(model.is_fitted());
        let coef = model.coefficients().unwrap();
        assert_eq!(coef.len(), 2);
        assert_approx(coef[0], 2.0);
        assert_approx(coef[1], -4.0);
        assert_approx(model.intercept().unwrap(), 3.0);

        // 3. 单样本预测
        assert_approx(model.predict_one(&[0.0, 0.0])?, 3.0);
        assert_approx(model.predict_one(&[1.0, 0.0])?, 5.0);
        assert_approx(model.predict_one(&[0.0, 1.0])?, -1.0);

        // 4. 批量预测
        let pred = model.predict(&x)?;
        assert_eq!(pred.len(), y.len());
        for (actual, expected) in pred.iter().zip(&y) {
            assert_approx(*actual, *expected);
        }

        // 5. 输入维度错误
        assert!(matches!(model.predict_one(&[1.0]), Err(MlError::Shape(_))));
        let bad_x = Matrix::new(2, 1, vec![1.0, 2.0])?;
        assert!(matches!(model.predict(&bad_x), Err(MlError::Shape(_))));

        // 6. 非有限输入
        assert!(matches!(model.predict_one(&[f64::NAN, 1.0]), Err(MlError::Numerical(_))));

        // 7. 目标数量不匹配
        assert!(matches!(model.fit(&x, &[1.0, 2.0], &backend), Err(MlError::Shape(_))));

        // 8. 非有限目标值
        assert!(matches!(model.fit(&x, &[3.0, f64::NAN, -1.0, 1.0, 3.0], &backend), Err(MlError::Numerical(_))));

        // 9. 拟合失败不影响原模型
        assert!(model.is_fitted());
        assert_approx(model.intercept().unwrap(), 3.0);
        assert_approx(model.predict_one(&[1.0, 0.0])?, 5.0);

        // 10. Clone
        let cloned = model.clone();
        assert!(cloned.is_fitted());
        assert_eq!(cloned.coefficients(), model.coefficients());
        assert_eq!(cloned.intercept(), model.intercept());

        Ok(())
    }

    #[test]
    fn test_fit_rejects_non_finite_features() -> Result<()> {
        let backend = CpuBackend;
        let mut x = Matrix::new(2, 1, vec![1.0, 2.0])?;
        x[(0, 0)] = f64::NAN;
        let mut model = LinearRegression::default();
        assert!(matches!(model.fit(&x, &[1.0, 2.0], &backend), Err(MlError::Numerical(_))));
        Ok(())
    }

    #[test]
    fn test_ridge_zero_l2_matches_ordinary_least_squares() -> Result<()> {
        let backend = CpuBackend;
        let x = Matrix::new(5, 2, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0])?;
        let y = vec![3.0, 5.0, -1.0, 1.0, 3.0];

        let mut plain = LinearRegression::default();
        plain.fit(&x, &y, &backend)?;

        let mut ridge = LinearRegression::default();
        ridge.fit_with_config(&x, &y, LinearConfig { l2: 0.0 }, &backend)?;

        assert_eq!(plain.coefficients(), ridge.coefficients());
        assert_eq!(plain.intercept(), ridge.intercept());
        Ok(())
    }

    #[test]
    fn test_ridge_handles_collinear_features() -> Result<()> {
        let backend = CpuBackend;
        // 两个完全共线的特征
        let x = Matrix::new(4, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0])?;
        let y = vec![1.0, 2.0, 3.0, 4.0];

        let mut model = LinearRegression::default();
        model.fit_with_config(&x, &y, LinearConfig { l2: 1.0 }, &backend)?;
        assert!(model.coefficients().unwrap().iter().all(|c| c.is_finite()));
        assert!(model.predict(&x)?.iter().all(|p| p.is_finite()));
        Ok(())
    }

    #[test]
    fn test_fit_with_config_rejects_invalid_l2() {
        let backend = CpuBackend;
        let x = Matrix::<f64>::zeros(2, 1);
        let mut model = LinearRegression::default();
        assert!(
            model
                .fit_with_config(&x, &[0.0, 1.0], LinearConfig { l2: -1.0 }, &backend)
                .is_err()
        );
    }
}
