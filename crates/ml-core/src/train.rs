/// 训练结果
#[derive(Debug, Clone)]
pub struct TrainingReport {
    pub epochs: usize,
    pub losses: Vec<f64>,
    pub converged: bool,
}
