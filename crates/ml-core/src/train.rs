use crate::Scalar;

/// 训练结果
///
/// 默认标量类型为 `f64`，与现有算法一致。
#[derive(Debug, Clone)]
pub struct TrainingReport<T: Scalar = f64> {
    pub epochs: usize,
    pub losses: Vec<T>,
    pub converged: bool,
}
