//! 离散分类朴素贝叶斯案例
//! cargo run -p ml-classical --example categorical_nb

use std::error::Error;
use std::fs;
use std::path::Path;

use ml_classical::CategoricalNb;
use ml_core::{Matrix, Predictor, utils};

/// 读取离散分类数据集
///
/// CSV 格式：outlook,temperature,humidity,wind,play
///
/// 特征编码：
/// - outlook: sunny=0, overcast=1, rainy=2
/// - temperature: hot=0, mild=1, cool=2
/// - humidity: high=0, normal=1
/// - wind: weak=0, strong=1
/// - play: no=0, yes=1
///
/// 返回：
/// - X: 特征矩阵，形状为 (n_samples, 4)
/// - y: 类别标签，0 表示 No，1 表示 Yes
fn load_dataset(path: impl AsRef<Path>) -> Result<(Matrix<f64>, Vec<usize>), Box<dyn Error>> {
    let content = fs::read_to_string(path)?;
    let mut features = Vec::new();
    let mut targets = Vec::new();

    // 跳过 CSV 表头
    for (line_index, line) in content.lines().enumerate().skip(1) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let values: Vec<&str> = line.split(',').map(str::trim).collect();
        if values.len() != 5 {
            return Err(format!(
                "invalid CSV row at line {}: expected 5 columns, got {}",
                line_index + 1,
                values.len(),
            )
            .into());
        }

        let row: Vec<f64> = values[..4]
            .iter()
            .map(|value| value.parse::<f64>())
            .collect::<std::result::Result<_, _>>()?;
        utils::validate_slice_finite(&row)?;

        let label = values[4].parse::<usize>()?;
        if label >= 2 {
            return Err(format!(
                "invalid class label at line {}: expected 0 or 1, got {}",
                line_index + 1,
                label,
            )
            .into());
        }

        features.extend(row);
        targets.push(label);
    }

    if targets.is_empty() {
        return Err("dataset is empty".into());
    }

    let num_samples = targets.len();
    let x = Matrix::new(num_samples, 4, features)?;
    Ok((x, targets))
}

fn class_name(class_id: usize) -> &'static str {
    match class_id {
        0 => "No",
        1 => "Yes",
        _ => "Unknown",
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // 1. 读取数据集
    let dataset_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/data/categorical_nb.csv");

    let (x, y) = load_dataset(&dataset_path)?;
    println!("Dataset loaded successfully.");
    println!("Samples: {}", x.rows());
    println!("Categorical features: {}", x.cols());
    println!("Classes: 2 (No=0, Yes=1)");

    // 2. 定义每个特征的类别数量
    // Outlook 有 3 类，Temperature 有 3 类，Humidity 和 Wind 各有 2 类
    let categories_per_feature = vec![3, 3, 2, 2];

    // 3. 创建离散分类朴素贝叶斯模型
    // alpha=1.0 表示使用拉普拉斯平滑，类别先验默认使用最大似然估计
    let mut model = CategoricalNb::new(categories_per_feature, 2, 1.0)?;

    // 4. 训练模型
    model.fit(&x, &y)?;
    println!("\nTraining completed.");
    println!("Conditional smoothing alpha: 1.0");

    // 5. 批量预测类别与后验概率
    let predictions = model.predict(&x)?;
    let probabilities = model.predict_proba(&x)?;

    // 6. 计算训练集分类准确率
    let correct = y
        .iter()
        .zip(&predictions)
        .filter(|(actual, predicted)| actual == predicted)
        .count();
    let accuracy = correct as f64 / y.len() as f64;
    println!(
        "Training accuracy: {:.2}% ({}/{})",
        accuracy * 100.0,
        correct,
        y.len()
    );

    // 7. 输出训练样本预测结果
    println!("\nPredictions:");
    for (i, ((actual, predicted), probability)) in
        y.iter().zip(&predictions).zip(&probabilities).enumerate()
    {
        println!(
            "Sample {}: actual = {}, predicted = {}, P(No) = {:.4}, P(Yes) = {:.4}",
            i + 1,
            class_name(*actual),
            class_name(*predicted),
            probability[0],
            probability[1],
        );
    }

    // 8. 测试训练数据中没有出现过的特征组合
    // Sunny + Hot + Normal + Strong
    let new_sample = [0.0, 0.0, 1.0, 1.0];
    let predicted_class = model.predict_one(&new_sample)?;
    let new_probabilities = model.predict_proba_one(&new_sample)?;

    println!("\nNew sample:");
    println!("Outlook = Sunny");
    println!("Temperature = Hot");
    println!("Humidity = Normal");
    println!("Wind = Strong");
    println!("Predicted class = {}", class_name(predicted_class));
    println!("P(No) = {:.6}", new_probabilities[0]);
    println!("P(Yes) = {:.6}", new_probabilities[1]);

    Ok(())
}
