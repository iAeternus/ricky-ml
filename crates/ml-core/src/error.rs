use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MlError {
    #[error("shape mismatch: {0}")]
    Shape(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("model has not been fitted")]
    NotFitted,
    #[error("numerical failure: {0}")]
    Numerical(String),
    #[error("backend failure: {0}")]
    Backend(String),
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, MlError>;
