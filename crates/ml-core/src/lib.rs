mod activation;
mod backend;
mod data;
mod error;
mod train;
mod traits;
pub mod utils;

pub use activation::{relu, relu_prime, sigmoid, sigmoid_prime, softmax, softplus, softplus_prime, tanh};
pub use backend::{Backend, Device, LinearAlgebraBackend};
pub use data::{
    Column, Dataset, DatasetBatches, DatasetIntoIter, DatasetIter, DatasetIterMut, Matrix, MatrixCols, MatrixRows, MatrixRowsMut,
    RealFieldScalar, Scalar,
};
pub use error::{MlError, Result};
pub use train::TrainingReport;
pub use traits::Predictor;
