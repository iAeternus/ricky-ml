use crate::{Matrix, Result, Scalar};

/// 预测器
pub trait Predictor<T: Scalar> {
    /// 预测结果类型
    type Output;

    /// 根据输入特征矩阵生成预测结果
    fn predict(&self, x: &Matrix<T>) -> Result<Self::Output>;
}
