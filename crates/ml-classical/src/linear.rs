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

impl LinearRegression {
    /// 拟合模型
    pub fn fit<B: LinearAlgebraBackend>(
        &mut self,
        x: &Matrix<f64>,
        y: &[f64],
        backend: &B,
    ) -> Result<()> {
        Self::validate_input(x, y)?;

        let (n, p) = x.shape();
        let cols = p
            .checked_add(1)
            .ok_or_else(|| MlError::Shape("design matrix size overflow".into()))?;

        // 构造增广设计矩阵，第一列为截距项
        let mut a = Matrix::ones(n, cols);
        for i in 0..n {
            for j in 0..p {
                a[(i, j + 1)] = x[(i, j)];
            }
        }

        let sol = backend.solve_least_squares(&a, y, RANK_TOL)?;

        // 更新模型参数
        self.params = Some(Params {
            coef: sol[1..].to_vec(),
            bias: sol[0],
        });

        Ok(())
    }

    fn validate_input(x: &Matrix<f64>, y: &[f64]) -> Result<()> {
        x.validate_non_empty()?;
        utils::validate_dim_match(x.rows(), "num_samples", y.len(), "num_targets")?;
        utils::validate_scalar_slice(y)?;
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
        utils::validate_scalar_slice(x)?;

        let y_hat = p.bias + x.iter().zip(&p.coef).map(|(xi, wi)| xi * wi).sum::<f64>();
        if !y_hat.is_finite() {
            return Err(MlError::InvalidInput(
                "linear regression prediction is non-finite".into(),
            ));
        }

        Ok(y_hat)
    }
}

impl Predictor<f64> for LinearRegression {
    type Output = Vec<f64>;

    fn predict(&self, x: &Matrix<f64>) -> Result<Self::Output> {
        let p = self.params.as_ref().ok_or(MlError::NotFitted)?;
        utils::validate_dim_match(x.cols(), "input_features", p.coef.len(), "num_features")?;
        (0..x.rows())
            .map(|i| Self::predict_row(p, x.row(i)?))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_backend::CpuBackend;

    fn assert_approx(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-8,
            "expected {expected}, got {actual}"
        );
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
        assert!(matches!(
            model.predict_one(&[1.0, 2.0]),
            Err(MlError::NotFitted)
        ));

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
        assert!(matches!(
            model.predict_one(&[f64::NAN, 1.0]),
            Err(MlError::InvalidInput(_))
        ));

        // 7. 目标数量不匹配
        assert!(matches!(
            model.fit(&x, &[1.0, 2.0], &backend),
            Err(MlError::Shape(_))
        ));

        // 8. 非有限目标值
        assert!(matches!(
            model.fit(&x, &[3.0, f64::NAN, -1.0, 1.0, 3.0], &backend),
            Err(MlError::InvalidInput(_))
        ));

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
}
