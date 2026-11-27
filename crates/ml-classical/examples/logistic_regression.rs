//! 逻辑回归案例
//! cargo run -p ml-classical --example logistic_regression

use std::error::Error;
use std::fs;
use std::path::Path;

use ml_classical::{LogisticConfig, LogisticRegression};
use ml_core::{Matrix, Predictor, utils};

/// 加载二分类数据集
///
/// CSV 格式：x1,x2,y
///
/// 返回特征矩阵和目标标签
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

        if values.len() != 3 {
            return Err(format!(
                "invalid CSV row at line {}: expected 3 columns, got {}",
                line_index + 1,
                values.len(),
            )
            .into());
        }

        utils::validate_slice_finite(&values)?;

        // 使用硬标签 0 和 1
        if values[2] != 0.0 && values[2] != 1.0 {
            return Err(format!("invalid binary label at line {}", line_index + 1,).into());
        }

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
    // 1. 加载数据集
    let dataset_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/data/binary_classification.csv");
    let (x, y) = load_dataset(&dataset_path)?;
    println!("Dataset loaded successfully.");
    println!("Samples: {}", x.rows());
    println!("Features: {}", x.cols());

    // 2. 创建逻辑回归模型
    let mut model = LogisticRegression::default();

    // 3. 配置训练参数
    let config = LogisticConfig {
        epochs: 5000,
        learning_rate: 0.1,
        l2: 0.01,
        tolerance: 1e-4,
    };

    // 4. 训练模型
    let report = model.fit(&x, &y, config)?;
    println!("\nTraining completed.");
    println!("Epochs: {}", report.epochs);
    println!("Converged: {}", report.converged);
    let final_loss = report
        .losses
        .last()
        .copied()
        .expect("training must record at least one loss");
    println!("Final loss: {:.8}", final_loss);

    // 5. 输出模型参数
    println!("\nModel parameters:");
    println!("Intercept: {:.6}", model.intercept());
    for (i, weight) in model.coefficients().iter().enumerate() {
        println!("Coefficient x{}: {:.6}", i + 1, weight);
    }

    // 6. 预测正类别概率
    let probabilities = model.predict_proba(&x)?;

    // 7. 根据默认阈值 0.5 预测类别
    let predictions = model.predict(&x)?;

    // 8. 计算训练集准确率
    let mut correct = 0;
    for (&actual, &predicted) in y.iter().zip(&predictions) {
        if usize::from(actual >= 0.5) == predicted {
            correct += 1;
        }
    }
    let accuracy = correct as f64 / y.len() as f64;
    println!("\nTraining accuracy: {:.2}%", accuracy * 100.0);

    // 9. 输出预测结果
    println!("\nPredictions:");
    println!(
        "{:<8} {:<10} {:<14} {:<10}",
        "Sample", "Actual", "P(y=1)", "Predicted",
    );
    for i in 0..y.len() {
        println!(
            "{:<8} {:<10.0} {:<14.6} {:<10}",
            i + 1,
            y[i],
            probabilities[i],
            predictions[i],
        );
    }

    // 10. 测试新样本
    let new_sample = [0.5, 1.5];
    let probability = model.predict_proba_one(&new_sample)?;
    let predicted = usize::from(probability >= 0.5);
    println!("\nNew sample:");
    println!("x1 = {:.2}, x2 = {:.2}", new_sample[0], new_sample[1]);
    println!("P(y=1) = {:.6}", probability);
    println!("Predicted class = {}", predicted);

    Ok(())
}
