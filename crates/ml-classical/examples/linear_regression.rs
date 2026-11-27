//! 线性回归案例
//! cargo run -p ml-classical --example linear_regression

use std::error::Error;
use std::fs;
use std::path::Path;

use ml_backend::CpuBackend;
use ml_classical::LinearRegression;
use ml_core::{Matrix, Predictor, utils};

/// 加载线性回归数据集
///
/// CSV 格式：x1,x2,y
///
/// 返回：
/// - X: 特征矩阵，形状为 (n_samples, 2)
/// - y: 目标值向量，长度为 n_samples
fn load_dataset(path: impl AsRef<Path>) -> Result<(Matrix<f64>, Vec<f64>), Box<dyn Error>> {
    let content = fs::read_to_string(path)?;

    let mut features = Vec::new();
    let mut targets = Vec::new();

    // 第一行为 CSV 表头，从第二行开始读取
    for (line_index, line) in content.lines().enumerate().skip(1) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let values: Vec<f64> = line
            .split(',')
            .map(|value| value.trim().parse::<f64>())
            .collect::<Result<_, _>>()?;

        // 两个特征和一个目标值
        if values.len() != 3 {
            return Err(format!(
                "invalid CSV row at line {}: expected 3 columns, got {}",
                line_index + 1,
                values.len(),
            )
            .into());
        }

        utils::validate_slice_finite(&values)?;

        features.push(values[0]);
        features.push(values[1]);
        targets.push(values[2]);
    }

    if targets.is_empty() {
        return Err("dataset is empty".into());
    }

    let num_samples = targets.len();
    let num_features = 2;

    let x = Matrix::new(num_samples, num_features, features)?;
    Ok((x, targets))
}

fn main() -> Result<(), Box<dyn Error>> {
    // 1. 读取数据集
    let dataset_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/data/linear_regression.csv");

    let (x, y) = load_dataset(&dataset_path)?;
    println!("Dataset loaded successfully.");
    println!("Samples: {}", x.rows());
    println!("Features: {}", x.cols());

    // 2. 创建计算后端
    let backend = CpuBackend;

    // 3. 创建模型
    let mut model = LinearRegression::default();

    // 4. 训练模型
    model.fit(&x, &y, &backend)?;
    println!("\nTraining completed.");

    // 5. 输出模型参数
    let bias = model.intercept().expect("model should be fitted");
    let coefficients = model.coefficients().expect("model should be fitted");
    println!("Intercept: {:.6}", bias);
    for (i, coef) in coefficients.iter().enumerate() {
        println!("Coefficient x{}: {:.6}", i + 1, coef);
    }

    // 6. 使用训练集进行预测
    let predictions = model.predict(&x)?;

    // 7. 计算训练集均方误差
    let mse = y
        .iter()
        .zip(&predictions)
        .map(|(actual, predicted)| (actual - predicted).powi(2))
        .sum::<f64>()
        / y.len() as f64;
    println!("\nTraining MSE: {:.10}", mse);

    // 8. 展示预测结果
    println!("\nPredictions:");
    for (i, (actual, predicted)) in y.iter().zip(&predictions).enumerate() {
        println!(
            "Sample {}: actual = {:.4}, predicted = {:.4}",
            i + 1,
            actual,
            predicted,
        );
    }

    Ok(())
}
