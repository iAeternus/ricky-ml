use crate::{Matrix, RealFieldScalar, Result};

/// 计算设备
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// 预留的 GPU 后端变体，当前无实现
    Gpu {
        name: String,
    },
}

/// 计算后端
pub trait Backend {
    fn device(&self) -> Device;
    fn name(&self) -> &'static str;
}

/// 线性代数计算能力
///
/// T 表示当前后端支持的具体实数域标量类型
pub trait LinearAlgebraBackend<T: RealFieldScalar>: crate::Backend {
    /// 求解最小二乘问题
    ///
    /// minimize ||design * coefficients - targets||₂²
    ///
    /// # Arguments
    /// - design: 设计矩阵，形状为 (n_samples, n_features)
    /// - targets: 目标向量，长度为 n_samples
    /// - relative_tolerance: 数值秩判定的相对容差
    ///
    /// # Returns
    /// 系数向量，长度为 n_features
    ///
    /// # Errors
    /// - 输入维度不匹配
    /// - 输入矩阵为空
    /// - 容差不合法
    /// - 数值分解或求解失败
    /// - 计算结果包含非有限值
    fn solve_least_squares(&self, design: &Matrix<T>, targets: &[T], relative_tolerance: T) -> Result<Vec<T>>;

    /// 矩阵乘法，默认三重循环实现
    ///
    /// 后端可覆盖以接入加速内核（如 nalgebra）。
    /// 形状不匹配时返回 [`MlError::Shape`]。
    fn matmul(&self, a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>> {
        a.try_mul(b)
    }

    /// 矩阵-向量乘法，默认实现
    fn matvec(&self, a: &Matrix<T>, v: &[T]) -> Result<Vec<T>> {
        a.matvec(v)
    }
}
