mod linear;
mod logistic;
mod polynomial;

pub use linear::LinearRegression;
pub use logistic::{LogisticConfig, LogisticRegression};
pub use polynomial::{PolynomialFeatures, PolynomialRegression};
