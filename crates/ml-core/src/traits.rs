use crate::{Matrix, Result, Scalar};

/// 预测器
pub trait Predictor<T: Scalar> {
    /// 预测结果类型
    type Output;

    /// 根据输入特征矩阵生成预测结果
    fn predict(&self, x: &Matrix<T>) -> Result<Self::Output>;

    /// 模型是否已完成拟合
    ///
    /// 默认返回 `false`，各模型可按需覆盖。
    fn is_fitted(&self) -> bool {
        false
    }
}
