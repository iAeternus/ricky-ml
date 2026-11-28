use ml_core::{Matrix, MlError, Predictor, Result, utils};

/// 分类特征允许的浮点表示误差
const CATEGORY_TOLERANCE: f64 = 1e-9;

/// 离散分类朴素贝叶斯
#[derive(Debug, Clone)]
pub struct CategoricalNb {
    n_classes: usize,
    categories_per_feature: Vec<usize>,

    /// 条件概率平滑系数
    alpha: f64,

    /// 类别先验平滑系数
    class_prior_alpha: f64,

    /// 类别先验对数概率 [class]
    class_log_prior: Vec<f64>,

    /// 条件概率对数值 [feature][class][category]
    feature_log_prob: Vec<Vec<Vec<f64>>>,

    fitted: bool,
}

impl CategoricalNb {
    /// 创建分类朴素贝叶斯模型，类别先验默认使用最大似然估计
    pub fn new(categories_per_feature: Vec<usize>, n_classes: usize, alpha: f64) -> Result<Self> {
        Self::with_prior_smoothing(categories_per_feature, n_classes, alpha, 0.0)
    }

    /// 创建带有类别先验平滑的模型
    pub fn with_prior_smoothing(
        categories_per_feature: Vec<usize>,
        n_classes: usize,
        alpha: f64,
        class_prior_alpha: f64,
    ) -> Result<Self> {
        if categories_per_feature.is_empty()
            || categories_per_feature.iter().any(|&k| k == 0)
            || n_classes < 2
        {
            return Err(MlError::InvalidInput(
                "need positive category counts and at least two classes".into(),
            ));
        }

        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(MlError::InvalidInput(
                "alpha must be finite and positive".into(),
            ));
        }

        if !class_prior_alpha.is_finite() || class_prior_alpha < 0.0 {
            return Err(MlError::InvalidInput(
                "class_prior_alpha must be finite and non-negative".into(),
            ));
        }

        Ok(Self {
            n_classes,
            categories_per_feature,
            alpha,
            class_prior_alpha,
            class_log_prior: Vec::new(),
            feature_log_prob: Vec::new(),
            fitted: false,
        })
    }

    pub fn fit(&mut self, x: &Matrix<f64>, y: &[usize]) -> Result<()> {
        x.validate_non_empty()?;

        let n_samples = x.rows();
        let n_features = x.cols();

        utils::validate_dim_match(n_samples, "input n_samples", y.len(), "target n_samples")?;
        utils::validate_dim_match(
            n_features,
            "input n_features",
            self.categories_per_feature.len(),
            "n_features",
        )?;

        if y.iter().any(|&c| c >= self.n_classes) {
            return Err(MlError::InvalidInput("class ID out of range".into()));
        }

        // 统计每个类别的样本数量
        let mut class_count = vec![0usize; self.n_classes];
        // 条件频数 [feature][class][category]
        let mut counts: Vec<Vec<Vec<usize>>> = self
            .categories_per_feature
            .iter()
            .map(|&k| vec![vec![0usize; k]; self.n_classes])
            .collect();
        for i in 0..n_samples {
            let class_id = y[i];
            class_count[class_id] += 1;
            for j in 0..n_features {
                let category = Self::encode_category(x[(i, j)], j, self.categories_per_feature[j])?;
                counts[j][class_id][category] += 1;
            }
        }

        // 计算类别先验概率
        let total = n_samples as f64;
        let prior_denominator = total + self.class_prior_alpha * self.n_classes as f64;
        if !prior_denominator.is_finite() || prior_denominator <= 0.0 {
            return Err(MlError::Numerical("invalid class prior denominator".into()));
        }
        let log_prior_denominator = prior_denominator.ln();
        let mut class_log_prior = vec![f64::NEG_INFINITY; self.n_classes];
        for c in 0..self.n_classes {
            let numerator = class_count[c] as f64 + self.class_prior_alpha;
            utils::validate_finite(numerator, "class prior numerator")?;
            class_log_prior[c] = if numerator == 0.0 {
                f64::NEG_INFINITY
            } else {
                numerator.ln() - log_prior_denominator
            };
        }

        // 计算条件概率的对数值
        let mut feature_log_prob: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_features);
        for j in 0..n_features {
            let n_categories = self.categories_per_feature[j];
            let mut by_class = Vec::with_capacity(self.n_classes);
            for c in 0..self.n_classes {
                // 分母为该类别在当前特征上的总计数加平滑项
                let denominator = class_count[c] as f64 + self.alpha * n_categories as f64;
                if !denominator.is_finite() || denominator <= 0.0 {
                    return Err(MlError::Numerical(
                        "invalid conditional probability denominator".into(),
                    ));
                }
                let log_denominator = denominator.ln();
                let mut category_probs = Vec::with_capacity(n_categories);
                for k in 0..n_categories {
                    let numerator = counts[j][c][k] as f64 + self.alpha;
                    if !numerator.is_finite() || numerator <= 0.0 {
                        return Err(MlError::Numerical(
                            "invalid conditional probability numerator".into(),
                        ));
                    }
                    category_probs.push(numerator.ln() - log_denominator);
                }
                by_class.push(category_probs);
            }
            feature_log_prob.push(by_class);
        }

        self.class_log_prior = class_log_prior;
        self.feature_log_prob = feature_log_prob;
        self.fitted = true;

        Ok(())
    }

    /// 将输入值转换为合法的离散类别索引
    fn encode_category(value: f64, feature: usize, n_categories: usize) -> Result<usize> {
        utils::validate_finite(value, &format!("feature {}", feature))?;

        let rounded = value.round();
        if (value - rounded).abs() > CATEGORY_TOLERANCE
            || rounded < 0.0
            || rounded >= n_categories as f64
        {
            return Err(MlError::InvalidInput(format!(
                "feature {feature} value {value} is not a valid category"
            )));
        }
        Ok(rounded as usize)
    }

    /// 预测单个样本的类别对数后验概率
    pub fn predict_log_proba_one(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.ensure_fitted()?;

        let encoded = self.encode_sample(x)?;
        let scores = self.log_joint_scores(&encoded);
        if scores.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
            return Err(MlError::Numerical("invalid class posterior score".into()));
        }

        let normalizer = Self::log_sum_exp(&scores);
        utils::validate_finite(normalizer, "class posterior probabilities")?;

        Ok(scores.iter().map(|score| score - normalizer).collect())
    }

    /// 预测单个样本的类别后验概率
    pub fn predict_proba_one(&self, x: &[f64]) -> Result<Vec<f64>> {
        Ok(self
            .predict_log_proba_one(x)?
            .into_iter()
            .map(f64::exp)
            .collect())
    }

    /// 预测单个样本的类别
    pub fn predict_one(&self, x: &[f64]) -> Result<usize> {
        self.ensure_fitted()?;

        let encoded = self.encode_sample(x)?;
        let scores = self.log_joint_scores(&encoded);
        utils::validate_slice_finite(&scores)?;

        let mut best_class = 0;
        let mut best_score = scores[0];
        for c in 1..self.n_classes {
            if scores[c] > best_score {
                best_score = scores[c];
                best_class = c;
            }
        }

        Ok(best_class)
    }

    /// 批量预测类别对数后验概率
    pub fn predict_log_proba(&self, x: &Matrix<f64>) -> Result<Vec<Vec<f64>>> {
        self.ensure_fitted()?;
        utils::validate_dim_match(
            x.cols(),
            "input n_features",
            self.categories_per_feature.len(),
            "n_features",
        )?;

        (0..x.rows())
            .map(|i| self.predict_log_proba_one(x.row(i)?))
            .collect()
    }

    /// 批量预测类别后验概率
    pub fn predict_proba(&self, x: &Matrix<f64>) -> Result<Vec<Vec<f64>>> {
        self.ensure_fitted()?;
        utils::validate_dim_match(
            x.cols(),
            "input n_features",
            self.categories_per_feature.len(),
            "n_features",
        )?;

        (0..x.rows())
            .map(|i| self.predict_proba_one(x.row(i)?))
            .collect()
    }

    /// 检查模型是否已经完成训练
    fn ensure_fitted(&self) -> Result<()> {
        if !self.fitted {
            return Err(MlError::NotFitted);
        }
        Ok(())
    }

    /// 检查并编码一条样本
    fn encode_sample(&self, x: &[f64]) -> Result<Vec<usize>> {
        utils::validate_dim_match(
            x.len(),
            "input n_features",
            self.categories_per_feature.len(),
            "n_features",
        )?;
        x.iter()
            .enumerate()
            .map(|(j, &value)| Self::encode_category(value, j, self.categories_per_feature[j]))
            .collect()
    }

    /// 计算一条样本在各类别下的对数联合概率
    fn log_joint_scores(&self, encoded: &[usize]) -> Vec<f64> {
        let mut scores = self.class_log_prior.clone();
        for c in 0..self.n_classes {
            for (j, &category) in encoded.iter().enumerate() {
                scores[c] += self.feature_log_prob[j][c][category];
            }
        }
        scores
    }

    /// 计算 Log-Sum-Exp，通过减去最大值避免指数运算溢出
    fn log_sum_exp(values: &[f64]) -> f64 {
        let max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max_value == f64::NEG_INFINITY || max_value == f64::INFINITY {
            return max_value;
        }

        max_value
            + values
                .iter()
                .map(|value| (value - max_value).exp())
                .sum::<f64>()
                .ln()
    }

    /// 返回类别数量
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// 返回特征数量
    pub fn n_features(&self) -> usize {
        self.categories_per_feature.len()
    }

    /// 返回每个特征的类别数量
    pub fn categories_per_feature(&self) -> &[usize] {
        &self.categories_per_feature
    }
}

impl Predictor<f64> for CategoricalNb {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix<f64>) -> Result<Self::Output> {
        self.ensure_fitted()?;
        utils::validate_dim_match(
            x.cols(),
            "input n_features",
            self.categories_per_feature.len(),
            "n_features",
        )?;

        (0..x.rows())
            .into_iter()
            .map(|i| self.predict_one(x.row(i)?))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::Matrix;

    fn toy_dataset() -> (Matrix<f64>, Vec<usize>) {
        let x = Matrix::from_rows(&[&vec![0., 0.], &vec![0., 1.], &vec![2., 2.], &vec![2., 1.]])
            .unwrap();
        let y = vec![0, 0, 1, 1];
        (x, y)
    }

    #[test]
    fn laplace_smoothing_handles_unseen_categories() {
        let (x, y) = toy_dataset();
        let mut nb = CategoricalNb::new(vec![3, 3], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        // 查询类别 1 在训练集中没有出现过
        let probabilities = nb.predict_proba_one(&[1.0, 2.0]).unwrap();
        assert_eq!(probabilities.len(), 2);
        assert!(
            probabilities
                .iter()
                .all(|p| { p.is_finite() && *p >= 0.0 && *p <= 1.0 })
        );
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn conditional_probabilities_are_normalized() {
        let (x, y) = toy_dataset();
        let mut nb = CategoricalNb::new(vec![3, 3], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        for j in 0..nb.n_features() {
            for c in 0..nb.n_classes() {
                let sum = nb.feature_log_prob[j][c]
                    .iter()
                    .map(|log_p| log_p.exp())
                    .sum::<f64>();
                assert!((sum - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn posterior_probabilities_are_normalized() {
        let (x, y) = toy_dataset();
        let mut nb = CategoricalNb::new(vec![3, 3], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        let log_prob = nb.predict_log_proba_one(&[0.0, 1.0]).unwrap();
        let sum = log_prob.iter().map(|v| v.exp()).sum::<f64>();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn class_prior_smoothing_is_independent() {
        let x = Matrix::from_rows(&[&vec![0.], &vec![0.], &vec![1.]]).unwrap();
        let y = vec![0, 0, 0];
        let mut nb = CategoricalNb::with_prior_smoothing(vec![2], 2, 1.0, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        let probabilities = nb.predict_proba_one(&[0.0]).unwrap();
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(probabilities[1] > 0.0);
    }

    #[test]
    fn absent_class_has_zero_prior_without_prior_smoothing() {
        let x = Matrix::from_rows(&[&vec![0.], &vec![0.]]).unwrap();
        let y = vec![0, 0];
        let mut nb = CategoricalNb::new(vec![2], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        let probabilities = nb.predict_proba_one(&[0.0]).unwrap();
        assert!((probabilities[0] - 1.0).abs() < 1e-12);
        assert_eq!(probabilities[1], 0.0);
    }

    #[test]
    fn invalid_categories_are_rejected() {
        let mut nb = CategoricalNb::new(vec![3], 2, 1.0).unwrap();
        let invalid_x = Matrix::from_rows(&[&vec![0.5], &vec![1.0]]).unwrap();

        assert!(nb.fit(&invalid_x, &[0, 1]).is_err());

        let valid_x = Matrix::from_rows(&[&vec![0.], &vec![1.]]).unwrap();

        nb.fit(&valid_x, &[0, 1]).unwrap();

        assert!(nb.predict_one(&[3.0]).is_err());
        assert!(nb.predict_one(&[f64::NAN]).is_err());
        assert!(nb.predict_one(&[f64::INFINITY]).is_err());
    }

    #[test]
    fn failed_refit_preserves_previous_model() {
        let (x, y) = toy_dataset();
        let mut nb = CategoricalNb::new(vec![3, 3], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        let before = nb.predict_proba_one(&[0.0, 0.0]).unwrap();
        let mut invalid_x = x.clone();
        invalid_x[(0, 0)] = 9.0;
        assert!(nb.fit(&invalid_x, &y).is_err());

        let after = nb.predict_proba_one(&[0.0, 0.0]).unwrap();
        assert_eq!(before, after);
    }

    #[test]
    fn batch_prediction_matches_single_prediction() {
        let (x, y) = toy_dataset();
        let mut nb = CategoricalNb::new(vec![3, 3], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        let batch = nb.predict(&x).unwrap();
        for i in 0..x.rows() {
            assert_eq!(batch[i], nb.predict_one(x.row(i).unwrap()).unwrap(),);
        }
    }

    #[test]
    fn batch_probability_shape_is_correct() {
        let (x, y) = toy_dataset();
        let mut nb = CategoricalNb::new(vec![3, 3], 2, 1.0).unwrap();

        nb.fit(&x, &y).unwrap();

        let probabilities = nb.predict_proba(&x).unwrap();
        assert_eq!(probabilities.len(), x.rows());
        for row in probabilities {
            assert_eq!(row.len(), 2);
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
}
