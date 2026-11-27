//! 多项式回归案例
//! cargo run -p ml-classical --example polynomial_regression

use std::error::Error;
use std::fs;
use std::path::Path;

use ml_backend::CpuBackend;
use ml_classical::PolynomialRegression;
use ml_core::{Matrix, Predictor, utils};

/// 读取二次多项式回归数据集
///
/// CSV 格式：x,y
///
/// 返回：
/// - X: 特征矩阵，形状为 (n_samples, 1)
/// - y: 目标向量
fn load_dataset(path: impl AsRef<Path>) -> Result<(Matrix<f64>, Vec<f64>), Box<dyn Error>> {
    let content = fs::read_to_string(path)?;
    let mut features = Vec::new();
    let mut targets = Vec::new();

    // 跳过 CSV 表头
    for (line_index, line) in content.lines().enumerate().skip(1) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let values: Vec<f64> = line
            .split(',')
            .map(|value| value.trim().parse::<f64>())
            .collect::<std::result::Result<_, _>>()?;

        if values.len() != 2 {
            return Err(format!(
                "invalid CSV row at line {}: expected 2 columns, got {}",
                line_index + 1,
                values.len(),
            )
            .into());
        }

        utils::validate_slice_finite(&values)?;

        features.push(values[0]);
        targets.push(values[1]);
    }

    if targets.is_empty() {
        return Err("dataset is empty".into());
    }

    let num_samples = targets.len();
    let x = Matrix::new(num_samples, 1, features)?;
    Ok((x, targets))
}

fn main() -> Result<(), Box<dyn Error>> {
    // 1. 读取数据集
    let dataset_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/data/quadratic.csv");

    let (x, y) = load_dataset(&dataset_path)?;
    println!("Dataset loaded successfully.");
    println!("Samples: {}", x.rows());
    println!("Original features: {}", x.cols());

    // 2. 创建计算后端
    let backend = CpuBackend;

    // 3. 创建二次多项式回归模型
    let mut model = PolynomialRegression::new(2)?;

    // 4. 训练模型
    model.fit(&x, &y, &backend)?;
    println!("\nTraining completed.");
    println!("Polynomial degree: 2");

    // 5. 批量预测
    let predictions = model.predict(&x)?;

    // 6. 计算训练集均方误差
    let mse = y
        .iter()
        .zip(&predictions)
        .map(|(actual, predicted)| (actual - predicted).powi(2))
        .sum::<f64>()
        / y.len() as f64;
    println!("Training MSE: {:.12}", mse);

    // 7. 输出预测结果
    println!("\nPredictions:");
    for (i, (actual, predicted)) in y.iter().zip(&predictions).enumerate() {
        println!(
            "Sample {}: actual = {:.4}, predicted = {:.4}",
            i + 1,
            actual,
            predicted,
        );
    }

    // 8. 测试一个训练数据中没有出现过的新输入
    let prediction = model.predict_one(&[3.0])?;
    println!("\nNew sample:");
    println!("x = 3.0");
    println!("Predicted y = {:.6}", prediction);

    Ok(())
}
