use ml_core::{Matrix, MlError, Predictor, Result, TrainingReport, sigmoid, softplus, utils};

#[derive(Debug, Clone, Copy)]
pub struct LogisticConfig {
    /// 最大训练轮数
    pub epochs: usize,

    /// 梯度下降学习率
    pub learning_rate: f64,

    /// L2 正则化强度
    /// 不对偏置进行正则化
    pub l2: f64,

    /// 梯度 L2 范数收敛阈值
    /// 当完整参数梯度的 L2 范数不大于该值时停止训练
    pub tolerance: f64,
}

impl LogisticConfig {
    pub fn validate(&self) -> Result<()> {
        if self.epochs == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.l2.is_finite()
            || self.l2 < 0.0
            || !self.tolerance.is_finite()
            || self.tolerance < 0.0
        {
            return Err(MlError::InvalidInput(
                "invalid logistic training configuration".into(),
            ));
        }
        Ok(())
    }
}

impl Default for LogisticConfig {
    fn default() -> Self {
        Self {
            epochs: 1000,
            learning_rate: 0.1,
            l2: 0.0,
            tolerance: 1e-8,
        }
    }
}

/// 二分类逻辑回归
#[derive(Debug, Clone, Default)]
pub struct LogisticRegression {
    weights: Vec<f64>,
    bias: f64,
    fitted: bool,
}

impl LogisticRegression {
    /// 使用全批量梯度下降拟合逻辑回归模型
    ///
    /// # Arguments
    /// - `x`：训练特征矩阵
    /// - `y`：目标标签，取值范围为 [0, 1]
    /// - `config`：训练配置
    ///
    /// # Returns
    /// 返回训练轮数、损失历史和收敛状态
    ///
    /// # Errors
    /// 输入维度不匹配、数据非法、参数更新溢出或数值计算异常时返回错误
    pub fn fit(
        &mut self,
        x: &Matrix<f64>,
        y: &[f64],
        config: LogisticConfig,
    ) -> Result<TrainingReport> {
        x.validate_non_empty()?;
        utils::validate_dim_match(x.rows(), "num_samples", y.len(), "num_targets")?;
        utils::validate_slice_finite(x.as_slice())?;
        if y.iter().any(|&value| !(0.0..=1.0).contains(&value)) {
            return Err(MlError::InvalidInput(
                "logistic targets must be in [0,1]".into(),
            ));
        }
        config.validate()?;

        let mut weights = vec![0.0; x.cols()];
        let mut bias = 0.0;

        let mut losses = Vec::with_capacity(config.epochs);
        let mut converged = false;

        // 全批量梯度下降
        for _epoch in 0..config.epochs {
            let (loss, grad_w, grad_b) = loss_and_gradients(x, y, &weights, bias, config.l2)?;

            losses.push(loss);

            let grad_norm = gradient_norm(&grad_w, grad_b)?;
            if grad_norm <= config.tolerance {
                converged = true;
                break;
            }

            // 计算新权重
            let mut next_weights = Vec::with_capacity(weights.len());
            for (&weight, &gradient) in weights.iter().zip(&grad_w) {
                let updated = weight - config.learning_rate * gradient;
                utils::validate_finite(updated, "logistic weight update")?;
                next_weights.push(updated);
            }

            // 计算新偏置
            let next_bias = bias - config.learning_rate * grad_b;
            utils::validate_finite(next_bias, "logistic bias update")?;

            // 更新
            weights = next_weights;
            bias = next_bias;
        }

        // 检查最后一次参数更新后的梯度
        if !converged {
            let (_, final_grad_w, final_grad_b) =
                loss_and_gradients(x, y, &weights, bias, config.l2)?;
            let final_grad_norm = gradient_norm(&final_grad_w, final_grad_b)?;
            converged = final_grad_norm <= config.tolerance;
        }

        self.weights = weights;
        self.bias = bias;
        self.fitted = true;

        Ok(TrainingReport {
            epochs: losses.len(),
            losses,
            converged,
        })
    }

    /// 预测单个样本属于正类别的概率
    ///
    /// # Arguments
    /// - `x`：输入特征
    ///
    /// # Returns
    /// 返回正类别的预测概率
    ///
    /// # Errors
    /// 模型未拟合、特征维度不匹配或数值计算异常时返回错误
    pub fn predict_proba_one(&self, x: &[f64]) -> Result<f64> {
        if !self.fitted {
            return Err(MlError::NotFitted);
        }
        utils::validate_dim_match(
            x.len(),
            "input_features",
            self.weights.len(),
            "num_features",
        )?;
        utils::validate_slice_finite(x)?;

        self.predict_proba_one_unchecked(x)
    }

    fn predict_proba_one_unchecked(&self, x: &[f64]) -> Result<f64> {
        // 计算线性输出
        let z = x
            .iter()
            .zip(&self.weights)
            .map(|(&feature, &weight)| feature * weight)
            .sum::<f64>()
            + self.bias;
        utils::validate_finite(z, "logistic prediction")?;

        // 转换为正类别概率
        let probability = sigmoid(z);
        utils::validate_finite(probability, "logistic probability")?;

        Ok(probability)
    }

    /// 批量预测正类别概率
    ///
    /// # Arguments
    /// - `x`：输入特征矩阵
    ///
    /// # Returns
    /// 返回每个样本属于正类别的预测概率
    ///
    /// # Errors
    /// 模型未拟合、特征维度不匹配或输入数据非法时返回错误
    pub fn predict_proba(&self, x: &Matrix<f64>) -> Result<Vec<f64>> {
        if !self.fitted {
            return Err(MlError::NotFitted);
        }
        utils::validate_dim_match(
            x.cols(),
            "input_features",
            self.weights.len(),
            "num_features",
        )?;
        utils::validate_slice_finite(x.as_slice())?;

        (0..x.rows())
            .map(|i| self.predict_proba_one_unchecked(x.row(i)?))
            .collect()
    }

    /// 根据指定阈值将预测概率转换为二分类标签
    ///
    /// 概率大于或等于阈值时预测为 1，否则预测为 0
    ///
    /// # Arguments
    /// - `x`：输入特征矩阵
    /// - `threshold`：分类阈值，取值范围为 [0, 1]
    ///
    /// # Returns
    /// 返回每个样本的预测类别
    ///
    /// # Errors
    /// 阈值非法或概率预测失败时返回错误
    pub fn predict_labels(&self, x: &Matrix<f64>, threshold: f64) -> Result<Vec<usize>> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(MlError::InvalidInput("threshold must be in [0,1]".into()));
        }

        Ok(self
            .predict_proba(x)?
            .into_iter()
            .map(|p| usize::from(p >= threshold))
            .collect())
    }

    /// 权重系数
    pub fn coefficients(&self) -> &[f64] {
        &self.weights
    }

    /// 偏置
    pub fn intercept(&self) -> f64 {
        self.bias
    }

    /// 是否成功拟合
    pub fn is_fitted(&self) -> bool {
        self.fitted
    }
}

impl Predictor<f64> for LogisticRegression {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix<f64>) -> Result<Self::Output> {
        self.predict_labels(x, 0.5)
    }
}

/// 计算平均二元交叉熵损失及其梯度
///
/// 优化目标: J(w, b) = BCE(w, b) + (l2 / 2) * ||w||²
///
/// 梯度
/// grad_w = X^T * (p - y) / n + l2 * w
/// grad_b = sum(p - y) / n
///
/// 不对偏置进行正则化
fn loss_and_gradients(
    x: &Matrix<f64>,
    y: &[f64],
    weights: &[f64],
    bias: f64,
    l2: f64,
) -> Result<(f64, Vec<f64>, f64)> {
    let n = x.rows() as f64;
    let inv_n = 1.0 / n;

    let mut loss = 0.0;
    let mut grad_w = vec![0.0; x.cols()];
    let mut grad_b = 0.0;

    // 累积平均损失和梯度
    for i in 0..x.rows() {
        let row = x.row(i)?;

        // 计算线性输出
        let z = row
            .iter()
            .zip(weights)
            .map(|(&feature, &weight)| feature * weight)
            .sum::<f64>()
            + bias;

        utils::validate_finite(z, "logistic linear prediction")?;

        let probability = sigmoid(z); // 计算正类别概率
        let sample_loss = softplus(z) - y[i] * z; // 计算数值稳定的二元交叉熵
        utils::validate_finite(probability, "logistic probability")?;
        utils::validate_finite(sample_loss, "sample loss")?;

        loss += sample_loss * inv_n;

        // 损失对线性输出的梯度
        let error = probability - y[i];
        let scaled_error = error * inv_n;

        // 累积偏置梯度
        grad_b += scaled_error;

        // 累积权重梯度
        for (j, &feature) in row.iter().enumerate() {
            grad_w[j] += scaled_error * feature;
        }
    }

    // L2 正则化
    if l2 > 0.0 {
        let squared_norm = weights.iter().map(|w| w * w).sum::<f64>();
        let penalty = 0.5 * l2 * squared_norm;
        utils::validate_finite(squared_norm, "logistic L2 regularization")?;
        utils::validate_finite(penalty, "logistic L2 regularization")?;

        loss += penalty;

        // 将正则化梯度加到权重梯度中
        for (gradient, &weight) in grad_w.iter_mut().zip(weights) {
            *gradient += l2 * weight;
        }
    }

    utils::validate_finite(loss, "logistic loss")?;
    utils::validate_finite(grad_b, "gradient")?;
    utils::validate_slice_finite(&grad_w)?;

    Ok((loss, grad_w, grad_b))
}

/// 计算完整参数梯度的 L2 范数
///
/// 使用 hypot 降低平方运算引起的中间溢出风险
fn gradient_norm(grad_w: &[f64], grad_b: f64) -> Result<f64> {
    let norm = grad_w
        .iter()
        .fold(grad_b.abs(), |acc, &gradient| acc.hypot(gradient));
    utils::validate_finite(norm, "logistic gradient norm")?;
    Ok(norm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::Matrix;

    // 构造一维线性可分数据集
    fn separable_dataset() -> Result<(Matrix<f64>, Vec<f64>)> {
        let x = Matrix::from_rows(&[&vec![-2.0], &vec![-1.0], &vec![1.0], &vec![2.0]])?;
        let y = vec![0.0, 0.0, 1.0, 1.0];
        Ok((x, y))
    }

    #[test]
    fn test_learns_separable_points() -> Result<()> {
        let (x, y) = separable_dataset()?;
        let mut model = LogisticRegression::default();

        let report = model.fit(
            &x,
            &y,
            LogisticConfig {
                epochs: 2000,
                learning_rate: 0.2,
                l2: 0.01,
                tolerance: 1e-8,
            },
        )?;

        assert!(model.is_fitted());
        assert!(!report.losses.is_empty());
        assert!(report.losses.iter().all(|loss| loss.is_finite()));
        assert_eq!(model.predict(&x)?, vec![0, 0, 1, 1],);

        Ok(())
    }

    #[test]
    fn test_predict_probabilities_are_valid() -> Result<()> {
        let (x, y) = separable_dataset()?;
        let mut model = LogisticRegression::default();

        model.fit(&x, &y, LogisticConfig::default())?;

        let probabilities = model.predict_proba(&x)?;
        assert_eq!(probabilities.len(), y.len());
        for probability in probabilities {
            assert!(probability.is_finite());
            assert!((0.0..=1.0).contains(&probability));
        }

        Ok(())
    }

    #[test]
    fn test_predict_with_custom_threshold() -> Result<()> {
        let (x, y) = separable_dataset()?;
        let mut model = LogisticRegression::default();

        model.fit(&x, &y, LogisticConfig::default())?;

        let predictions = model.predict_labels(&x, 0.5)?;
        assert_eq!(predictions, vec![0, 0, 1, 1]);

        Ok(())
    }

    #[test]
    fn test_predict_before_fit() -> Result<()> {
        let model = LogisticRegression::default();
        assert!(!model.is_fitted());
        assert!(matches!(
            model.predict_proba_one(&[1.0]),
            Err(MlError::NotFitted)
        ));
        assert!(matches!(
            model.predict_proba(&Matrix::new(1, 1, vec![1.0])?),
            Err(MlError::NotFitted)
        ));

        Ok(())
    }

    #[test]
    fn test_rejects_non_finite_features() -> Result<()> {
        let mut x = Matrix::new(2, 1, vec![1.0, 2.0])?;
        x[(0, 0)] = f64::NAN;
        let y = vec![0.0, 1.0];
        let mut model = LogisticRegression::default();

        assert!(matches!(
            model.fit(&x, &y, LogisticConfig::default()),
            Err(MlError::Numerical(_))
        ));

        Ok(())
    }

    #[test]
    fn test_rejects_invalid_targets() -> Result<()> {
        let x = Matrix::new(2, 1, vec![1.0, 2.0])?;
        let y = vec![0.0, 1.5];
        let mut model = LogisticRegression::default();

        assert!(matches!(
            model.fit(&x, &y, LogisticConfig::default()),
            Err(MlError::InvalidInput(_))
        ));

        Ok(())
    }

    #[test]
    fn test_rejects_target_dimension_mismatch() -> Result<()> {
        let x = Matrix::new(2, 1, vec![1.0, 2.0])?;
        let y = vec![0.0];
        let mut model = LogisticRegression::default();

        assert!(matches!(
            model.fit(&x, &y, LogisticConfig::default()),
            Err(MlError::Shape(_))
        ));

        Ok(())
    }

    #[test]
    fn test_rejects_invalid_threshold() -> Result<()> {
        let (x, y) = separable_dataset()?;
        let mut model = LogisticRegression::default();

        model.fit(&x, &y, LogisticConfig::default())?;

        assert!(matches!(
            model.predict_labels(&x, f64::NAN),
            Err(MlError::InvalidInput(_))
        ));
        assert!(matches!(
            model.predict_labels(&x, 1.5),
            Err(MlError::InvalidInput(_))
        ));

        Ok(())
    }

    #[test]
    fn test_predict_rejects_non_finite_input() -> Result<()> {
        let (x, y) = separable_dataset()?;
        let mut model = LogisticRegression::default();

        model.fit(&x, &y, LogisticConfig::default())?;

        assert!(matches!(
            model.predict_proba_one(&[f64::NAN]),
            Err(MlError::Numerical(_))
        ));

        Ok(())
    }

    #[test]
    fn test_failed_refit_preserves_previous_model() -> Result<()> {
        let (x, y) = separable_dataset()?;
        let mut model = LogisticRegression::default();
        model.fit(&x, &y, LogisticConfig::default())?;

        let predictions_before = model.predict_proba(&x)?;
        let invalid_y = vec![0.0, 1.5, 0.0, 1.0];
        assert!(matches!(
            model.fit(&x, &invalid_y, LogisticConfig::default()),
            Err(MlError::InvalidInput(_))
        ));

        let predictions_after = model.predict_proba(&x)?;
        assert_eq!(predictions_before, predictions_after);
        assert!(model.is_fitted());

        Ok(())
    }
}
