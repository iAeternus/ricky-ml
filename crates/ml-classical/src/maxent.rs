use ml_core::{Matrix, MlError, Predictor, Result, TrainingReport, utils};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClassId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FeatureIndex(pub usize);

#[derive(Debug, Clone, Copy)]
pub struct FeatureFn {
    pub input_feature: Option<FeatureIndex>,
    pub class_id: ClassId,
}

impl FeatureFn {
    pub fn evaluate(&self, x: &[f64], class_id: ClassId) -> Result<f64> {
        if class_id != self.class_id {
            return Ok(0.0);
        }
        match self.input_feature {
            Some(j) => x
                .get(j.0)
                .copied()
                .ok_or_else(|| MlError::Shape("feature function index out of range".into())),
            None => Ok(1.0),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxEntConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub l2: f64,
    pub tolerance: f64,
}

impl MaxEntConfig {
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
                "invalid MaxEnt training configuration".into(),
            ));
        }
        Ok(())
    }
}

impl Default for MaxEntConfig {
    fn default() -> Self {
        Self {
            epochs: 1000,
            learning_rate: 0.1,
            l2: 1e-4,
            tolerance: 1e-8,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MaxEnt {
    weights: Vec<Vec<f64>>, // [class][feature + bias]
    n_classes: usize,
    n_features: usize,
    functions: Vec<FeatureFn>,
    fitted: bool,
}

impl MaxEnt {
    pub fn fit(
        &mut self,
        x: &Matrix<f64>,
        y: &[usize],
        n_classes: usize,
        config: MaxEntConfig,
    ) -> Result<TrainingReport> {
        x.validate_non_empty()?;
        utils::validate_dim_match(x.rows(), "n_samples", y.len(), "n_labels")?;
        if n_classes < 2 || y.iter().any(|&c| c >= n_classes) {
            return Err(MlError::InvalidInput(
                "invalid MaxEnt class count or label".into(),
            ));
        }
        config.validate()?;

        self.n_classes = n_classes;
        self.n_features = x.cols();
        self.weights = vec![vec![0.0; x.cols() + 1]; n_classes];
        self.functions.clear();
        for c in 0..n_classes {
            for j in 0..x.cols() {
                self.functions.push(FeatureFn {
                    input_feature: Some(FeatureIndex(j)),
                    class_id: ClassId(c),
                });
            }
            self.functions.push(FeatureFn {
                input_feature: None,
                class_id: ClassId(c),
            });
        }

        let mut losses = Vec::with_capacity(config.epochs);
        let mut converged = false;
        for _ in 0..config.epochs {
            let mut grad = vec![vec![0.0; x.cols() + 1]; n_classes];
            let mut loss = 0.0;
            for i in 0..x.rows() {
                let row = x.row(i)?;
                let probs = self.probabilities_for_row(row)?;
                loss -= probs[y[i]].max(1e-300).ln();
                for c in 0..n_classes {
                    let error = (if c == y[i] { 1.0 } else { 0.0 }) - probs[c];
                    let base = c * (x.cols() + 1);
                    for j in 0..x.cols() {
                        let feature_value = self.functions[base + j].evaluate(row, ClassId(c))?;
                        grad[c][j] += error * feature_value;
                    }
                    let bias_value = self.functions[base + x.cols()].evaluate(row, ClassId(c))?;
                    grad[c][x.cols()] += error * bias_value;
                }
            }
            let n = x.rows() as f64;
            loss /= n;

            for c in 0..n_classes {
                for j in 0..x.cols() {
                    loss += 0.5 * config.l2 * self.weights[c][j].powi(2);
                    grad[c][j] = grad[c][j] / n - config.l2 * self.weights[c][j];
                    self.weights[c][j] += config.learning_rate * grad[c][j];
                }
                self.weights[c][x.cols()] += config.learning_rate * grad[c][x.cols()] / n;
            }
            utils::validate_finite(loss, "MaxEnt loss")?;

            losses.push(loss);
            if losses.len() > 1 && (losses[losses.len() - 2] - loss).abs() < config.tolerance {
                converged = true;
                break;
            }
        }

        self.fitted = true;
        Ok(TrainingReport {
            epochs: losses.len(),
            losses,
            converged,
        })
    }

    fn probabilities_for_row(&self, row: &[f64]) -> Result<Vec<f64>> {
        if !self.fitted && self.weights.is_empty() {
            return Err(MlError::NotFitted);
        }
        utils::validate_dim_match(row.len(), "input n_features", self.n_features, "n_features")?;

        let mut logits = vec![0.0; self.n_classes];
        for c in 0..self.n_classes {
            let base = c * (self.n_features + 1);
            for j in 0..self.n_features {
                let feature_value = self.functions[base + j].evaluate(row, ClassId(c))?;
                logits[c] += self.weights[c][j] * feature_value;
            }
            let bias_value = self.functions[base + self.n_features].evaluate(row, ClassId(c))?;
            logits[c] += self.weights[c][self.n_features] * bias_value;
        }
        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probs: Vec<f64> = logits.iter().map(|z| (z - max_logit).exp()).collect();
        let total = probs.iter().sum::<f64>();
        for p in &mut probs {
            *p /= total;
        }
        Ok(probs)
    }

    pub fn predict_proba(&self, x: &Matrix<f64>) -> Result<Vec<Vec<f64>>> {
        if !self.fitted {
            return Err(MlError::NotFitted);
        }
        (0..x.rows())
            .map(|i| self.probabilities_for_row(x.row(i)?))
            .collect()
    }

    pub fn feature_functions(&self) -> &[FeatureFn] {
        &self.functions
    }
}

impl Predictor<f64> for MaxEnt {
    type Output = Vec<usize>;

    fn predict(&self, x: &Matrix<f64>) -> Result<Self::Output> {
        self.predict_proba(x)?
            .into_iter()
            .map(|p| {
                p.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .ok_or_else(|| MlError::Numerical("empty probability vector".into()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-10;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= EPS,
            "expected {expected:.12}, got {actual:.12}"
        );
    }

    fn tiny_three_class_data() -> (Matrix<f64>, Vec<usize>) {
        let x = Matrix::from_rows(&[
            &vec![-2.0, 0.0],
            &vec![-1.0, 0.0],
            &vec![2.0, 0.0],
            &vec![1.0, 0.0],
            &vec![0.0, 2.0],
            &vec![0.0, 1.0],
        ])
        .unwrap();
        let y = vec![0, 0, 1, 1, 2, 2];
        (x, y)
    }

    #[test]
    fn feature_fn_evaluates_input_feature_for_its_class() {
        let feature = FeatureFn {
            input_feature: Some(FeatureIndex(1)),
            class_id: ClassId(2),
        };

        assert_close(feature.evaluate(&[3.0, -4.5], ClassId(2)).unwrap(), -4.5);
        assert_close(feature.evaluate(&[3.0, -4.5], ClassId(1)).unwrap(), 0.0);
    }

    #[test]
    fn feature_fn_evaluates_bias_as_one_for_its_class() {
        let bias = FeatureFn {
            input_feature: None,
            class_id: ClassId(1),
        };

        assert_close(bias.evaluate(&[10.0, 20.0], ClassId(1)).unwrap(), 1.0);
        assert_close(bias.evaluate(&[10.0, 20.0], ClassId(0)).unwrap(), 0.0);
    }

    #[test]
    fn feature_fn_rejects_out_of_range_input_feature() {
        let feature = FeatureFn {
            input_feature: Some(FeatureIndex(2)),
            class_id: ClassId(0),
        };

        let error = feature.evaluate(&[1.0, 2.0], ClassId(0)).unwrap_err();
        assert!(matches!(error, MlError::Shape(_)));
    }

    #[test]
    fn feature_fn_returns_zero_before_accessing_non_matching_feature() {
        // 虽然特征索引越界，但当前候选类别与特征函数绑定的类别不匹配
        // 由于类别指示函数的值为 0，因此无需访问输入特征，直接返回 0
        let feature = FeatureFn {
            input_feature: Some(FeatureIndex(99)),
            class_id: ClassId(1),
        };

        assert_close(feature.evaluate(&[1.0], ClassId(0)).unwrap(), 0.0);
    }

    #[test]
    fn maxent_config_default_is_valid() {
        assert!(MaxEntConfig::default().validate().is_ok());
    }

    #[test]
    fn maxent_config_rejects_invalid_values() {
        let invalid_configs = [
            MaxEntConfig {
                epochs: 0,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                learning_rate: 0.0,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                learning_rate: -0.1,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                learning_rate: f64::NAN,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                learning_rate: f64::INFINITY,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                l2: -1.0,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                l2: f64::NAN,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                l2: f64::INFINITY,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                tolerance: -1.0,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                tolerance: f64::NAN,
                ..MaxEntConfig::default()
            },
            MaxEntConfig {
                tolerance: f64::INFINITY,
                ..MaxEntConfig::default()
            },
        ];

        for config in invalid_configs {
            assert!(matches!(config.validate(), Err(MlError::InvalidInput(_))));
        }
    }

    #[test]
    fn prediction_is_rejected_before_fit() {
        let x = Matrix::from_rows(&[&vec![1.0, 2.0]]).unwrap();
        let model = MaxEnt::default();

        assert!(matches!(model.predict_proba(&x), Err(MlError::NotFitted)));
        assert!(matches!(model.predict(&x), Err(MlError::NotFitted)));
    }

    #[test]
    fn fit_rejects_sample_label_mismatch() {
        let x = Matrix::from_rows(&[&vec![1.0], &vec![2.0]]).unwrap();
        let mut model = MaxEnt::default();

        let error = model.fit(&x, &[0], 2, MaxEntConfig::default()).unwrap_err();
        assert!(matches!(error, MlError::Shape(_)));
    }

    #[test]
    fn fit_rejects_invalid_class_count_and_labels() {
        let x = Matrix::from_rows(&[&vec![1.0], &vec![2.0]]).unwrap();
        let mut model = MaxEnt::default();

        assert!(matches!(
            model.fit(&x, &[0, 0], 1, MaxEntConfig::default()),
            Err(MlError::InvalidInput(_))
        ));
        assert!(matches!(
            model.fit(&x, &[0, 2], 2, MaxEntConfig::default()),
            Err(MlError::InvalidInput(_))
        ));
    }

    #[test]
    fn fit_rejects_invalid_config() {
        let x = Matrix::from_rows(&[&vec![1.0], &vec![2.0]]).unwrap();
        let mut model = MaxEnt::default();
        let config = MaxEntConfig {
            learning_rate: f64::NAN,
            ..MaxEntConfig::default()
        };

        assert!(matches!(
            model.fit(&x, &[0, 1], 2, config),
            Err(MlError::InvalidInput(_))
        ));
    }

    #[test]
    fn feature_functions_are_created_in_class_major_order() {
        let x = Matrix::from_rows(&[&vec![1.0, 2.0], &vec![3.0, 4.0]]).unwrap();
        let mut model = MaxEnt::default();
        model
            .fit(
                &x,
                &[0, 1],
                3,
                MaxEntConfig {
                    epochs: 1,
                    learning_rate: 0.1,
                    l2: 0.0,
                    tolerance: 0.0,
                },
            )
            .unwrap();

        let functions = model.feature_functions();
        assert_eq!(functions.len(), 3 * (2 + 1));

        for class in 0..3 {
            let base = class * 3;
            assert_eq!(functions[base].class_id, ClassId(class));
            assert_eq!(functions[base].input_feature, Some(FeatureIndex(0)));
            assert_eq!(functions[base + 1].class_id, ClassId(class));
            assert_eq!(functions[base + 1].input_feature, Some(FeatureIndex(1)));
            assert_eq!(functions[base + 2].class_id, ClassId(class));
            assert_eq!(functions[base + 2].input_feature, None);
        }
    }

    #[test]
    fn one_batch_update_matches_the_analytical_gradient() {
        // 参数初始化为零时，所有类别的初始预测概率均为 1/C
        // 设 x1=(1,0), y1=0，x2=(0,1), y2=1，类别数 C=3
        // 学习率 η=0.1，L2 正则化系数 λ=0
        // 根据 (真实标签 One-hot 向量 - 预测概率向量) * 输入特征
        // 可以直接计算出单次梯度上升更新后的理论权重
        let x = Matrix::from_rows(&[&vec![1.0, 0.0], &vec![0.0, 1.0]]).unwrap();
        let y = vec![0, 1];
        let mut model = MaxEnt::default();

        model
            .fit(
                &x,
                &y,
                3,
                MaxEntConfig {
                    epochs: 1,
                    learning_rate: 0.1,
                    l2: 0.0,
                    tolerance: 0.0,
                },
            )
            .unwrap();

        let expected = [
            [1.0 / 30.0, -1.0 / 60.0, 1.0 / 60.0],
            [-1.0 / 60.0, 1.0 / 30.0, 1.0 / 60.0],
            [-1.0 / 60.0, -1.0 / 60.0, -1.0 / 30.0],
        ];

        for class in 0..3 {
            for parameter in 0..3 {
                assert_close(model.weights[class][parameter], expected[class][parameter]);
            }
        }
    }

    #[test]
    fn softmax_probabilities_are_finite_and_normalized_for_large_logits() {
        let mut functions = Vec::new();
        for class in 0..3 {
            functions.push(FeatureFn {
                input_feature: Some(FeatureIndex(0)),
                class_id: ClassId(class),
            });
            functions.push(FeatureFn {
                input_feature: None,
                class_id: ClassId(class),
            });
        }

        let model = MaxEnt {
            weights: vec![vec![1000.0, 0.0], vec![0.0, 0.0], vec![-1000.0, 0.0]],
            n_classes: 3,
            n_features: 1,
            functions,
            fitted: true,
        };

        let probabilities = model.probabilities_for_row(&[1.0]).unwrap();
        assert!(probabilities.iter().all(|p| p.is_finite()));
        assert!(probabilities.iter().all(|p| (0.0..=1.0).contains(p)));
        assert_close(probabilities.iter().sum(), 1.0);
        assert!(probabilities[0] > 1.0 - EPS);
    }

    #[test]
    fn predict_proba_rejects_a_different_feature_dimension() {
        let train_x = Matrix::from_rows(&[&vec![-1.0, 0.0], &vec![1.0, 0.0]]).unwrap();
        let mut model = MaxEnt::default();
        model
            .fit(
                &train_x,
                &[0, 1],
                2,
                MaxEntConfig {
                    epochs: 2,
                    ..MaxEntConfig::default()
                },
            )
            .unwrap();

        let wrong_width = Matrix::from_rows(&[&vec![1.0, 2.0, 3.0]]).unwrap();
        assert!(matches!(
            model.predict_proba(&wrong_width),
            Err(MlError::Shape(_))
        ));
    }

    #[test]
    fn multiclass_maxent_learns_simple_clusters_and_normalizes_probabilities() {
        let (x, y) = tiny_three_class_data();
        let mut model = MaxEnt::default();
        let report = model
            .fit(
                &x,
                &y,
                3,
                MaxEntConfig {
                    epochs: 1500,
                    learning_rate: 0.15,
                    l2: 1e-4,
                    tolerance: 1e-10,
                },
            )
            .unwrap();

        assert_eq!(model.predict(&x).unwrap(), y);
        assert!(!model.feature_functions().is_empty());
        assert!(!report.losses.is_empty());
        assert!(report.losses.iter().all(|loss| loss.is_finite()));
        assert!(report.losses.last().unwrap() < report.losses.first().unwrap());

        for probabilities in model.predict_proba(&x).unwrap() {
            assert!(probabilities.iter().all(|p| p.is_finite()));
            assert!(probabilities.iter().all(|p| (0.0..=1.0).contains(p)));
            assert_close(probabilities.iter().sum(), 1.0);
        }
    }

    #[test]
    fn refitting_rebuilds_parameters_and_feature_functions() {
        let (x, y) = tiny_three_class_data();
        let mut model = MaxEnt::default();
        let config = MaxEntConfig {
            epochs: 3,
            ..MaxEntConfig::default()
        };
        model.fit(&x, &y, 3, config).unwrap();
        assert_eq!(model.feature_functions().len(), 9);

        let second_x = Matrix::from_rows(&[&vec![-1.0], &vec![1.0]]).unwrap();
        model.fit(&second_x, &[0, 1], 2, config).unwrap();

        assert_eq!(model.feature_functions().len(), 2 * (1 + 1));
        assert_eq!(model.predict_proba(&second_x).unwrap()[0].len(), 2);
    }
}
