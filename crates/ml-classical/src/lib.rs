mod linear;
mod logistic;
mod maxent;
mod naive_bayes;
mod polynomial;

pub use linear::LinearRegression;
pub use logistic::{LogisticConfig, LogisticRegression};
pub use maxent::{ClassId, FeatureFn, FeatureIndex, MaxEnt, MaxEntConfig};
pub use naive_bayes::CategoricalNb;
pub use polynomial::{PolynomialFeatures, PolynomialRegression};
