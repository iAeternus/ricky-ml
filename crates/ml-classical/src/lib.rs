mod linear;
mod logistic;
mod naive_bayes;
mod polynomial;

pub use linear::LinearRegression;
pub use logistic::{LogisticConfig, LogisticRegression};
pub use naive_bayes::CategoricalNb;
pub use polynomial::{PolynomialFeatures, PolynomialRegression};
