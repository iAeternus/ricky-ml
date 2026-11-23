use crate::{Matrix, Result, Scalar};

/// 计算设备
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu { name: String },
}

/// 计算后端
pub trait Backend {
    fn device(&self) -> Device;
    fn name(&self) -> &'static str;
}

/// 线性代数计算能力
pub trait LinearAlgebraBackend: Backend {
    /// 求解最小二乘问题，返回使残差平方和最小的系数向量
    ///
    /// 给定设计矩阵 `design` 和目标向量 `targets`，求解：
    /// `minimize ||design * coefficients - targets||₂²`
    ///
    /// # Arguments
    /// - `design`: 设计矩阵，形状为 `(n_samples, n_features)`
    /// - `targets`: 目标值向量，长度应与设计矩阵的行数一致
    /// - `relative_tolerance`: 数值秩判定使用的相对容差，用于处理矩阵的数值秩亏问题
    ///
    /// # Returns
    /// 返回最小二乘系数向量，长度等于设计矩阵的列数
    ///
    /// # Errors
    /// 当输入维度不匹配、容差参数无效或求解过程中发生数值计算错误时返回错误
    ///
    /// # Notes
    /// - 支持超定或欠定系统的具体程度取决于后端实现
    /// - 当最小二乘解不唯一时，具体返回结果取决于后端采用的数值求解方法
    /// - 具体求解算法由后端实现决定，例如 QR 分解或奇异值分解（SVD）
    fn solve_least_squares<T: Scalar>(
        &self,
        design: &Matrix<T>,
        targets: &[T],
        relative_tolerance: f64,
    ) -> Result<Vec<T>>;
}
