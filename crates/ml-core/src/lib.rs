mod activation;
mod backend;
mod data;
mod error;
mod train;
mod traits;
pub mod utils;

pub use activation::{sigmoid, softplus};
pub use backend::{Backend, Device, LinearAlgebraBackend};
pub use data::{
    Dataset, DatasetIntoIter, DatasetIter, DatasetIterMut, Matrix, MatrixRows, MatrixRowsMut,
    RealFieldScalar, Scalar,
};
pub use error::{MlError, Result};
pub use traits::Predictor;
pub use train::TrainingReport;