//! 经典机器学习算法实现
//!
//! 包含线性回归、多项式回归、逻辑回归、离散分类朴素贝叶斯与最大熵模型。

mod linear;
mod logistic;
mod maxent;
mod naive_bayes;
mod polynomial;

pub use linear::{LinearConfig, LinearRegression};
pub use logistic::{LogisticConfig, LogisticRegression};
pub use maxent::{ClassId, FeatureFn, FeatureIndex, MaxEnt, MaxEntConfig};
pub use naive_bayes::{CategoricalNB, CategoricalNb};
pub use polynomial::{PolynomialFeatures, PolynomialRegression};
