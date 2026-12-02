use std::{
    iter::FusedIterator,
    slice::{Iter, IterMut},
    vec::IntoIter,
};

use crate::{
    Matrix, MlError, RealFieldScalar, Result,
    data::{MatrixRows, MatrixRowsMut, Scalar},
};

#[derive(Debug, Clone)]
pub struct Dataset<T: Scalar> {
    pub x: Matrix<T>,
    pub y: Vec<T>,
}

impl<T: Scalar> Dataset<T> {
    pub(crate) fn new_unchecked(x: Matrix<T>, y: Vec<T>) -> Self {
        Self { x, y }
    }

    pub fn new(x: Matrix<T>, y: Vec<T>) -> Result<Self> {
        x.validate_non_empty()?;
        if x.rows() != y.len() {
            return Err(MlError::Shape(format!("{} samples but {} targets", x.rows(), y.len())));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(MlError::InvalidInput("targets contain NaN or infinity".into()));
        }
        Ok(Self::new_unchecked(x, y))
    }

    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn num_features(&self) -> usize {
        self.x.cols()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    pub fn iter(&self) -> DatasetIter<'_, T> {
        DatasetIter { rows: self.x.row_iter(), targets: self.y.iter() }
    }

    pub fn iter_mut(&mut self) -> DatasetIterMut<'_, T> {
        let rows = self.x.row_iter_mut();
        let targets = self.y.iter_mut();
        DatasetIterMut { rows, targets }
    }

    /// 按比例顺序切分数据集
    ///
    /// `ratios` 必须非空、有限、非负且之和为 1（容差 1e-9）。
    /// 切分点采用四舍五入，最后一段补齐到 `len`。
    pub fn split(self, ratios: &[f64]) -> Result<Vec<Self>> {
        if ratios.is_empty() {
            return Err(MlError::InvalidInput("split ratios must not be empty".into()));
        }
        if ratios.iter().any(|&r| !r.is_finite() || r < 0.0) {
            return Err(MlError::InvalidInput("split ratios must be finite and non-negative".into()));
        }
        let sum: f64 = ratios.iter().sum();
        if (sum - 1.0).abs() > 1e-9 {
            return Err(MlError::InvalidInput("split ratios must sum to 1".into()));
        }

        let n = self.len();
        let mut bounds = Vec::with_capacity(ratios.len() + 1);
        let mut acc = 0.0;
        bounds.push(0usize);
        for &r in &ratios[..ratios.len() - 1] {
            acc += r;
            bounds.push((acc * n as f64).round() as usize);
        }
        bounds.push(n);

        let mut parts = Vec::with_capacity(ratios.len());
        for pair in bounds.windows(2) {
            let indices: Vec<usize> = (pair[0]..pair[1]).collect();
            let x = self.x.select_rows(&indices)?;
            let y = indices.iter().map(|&k| self.y[k]).collect();
            parts.push(Self::new_unchecked(x, y));
        }
        Ok(parts)
    }

    /// 批量迭代器
    ///
    /// `batch_size` 必须为正。
    pub fn batch_iter(&self, batch_size: usize) -> Result<DatasetBatches<'_, T>> {
        if batch_size == 0 {
            return Err(MlError::InvalidInput("batch size must be positive".into()));
        }
        Ok(DatasetBatches { dataset: self, batch_size, front: 0, n: self.len() })
    }

    /// 使用给定随机数生成器打乱样本顺序
    pub fn shuffle(&mut self, rng: &mut impl rand::Rng) -> Result<()> {
        use rand::seq::SliceRandom;

        let mut indices: Vec<usize> = (0..self.len()).collect();
        indices.shuffle(rng);
        let x = self.x.select_rows(&indices)?;
        let y = indices.iter().map(|&k| self.y[k]).collect();
        self.x = x;
        self.y = y;
        Ok(())
    }
}

impl<T: RealFieldScalar> Dataset<T> {
    /// 标准化每个特征（零均值、单位方差）
    ///
    /// 方差为零的特征保持为零。
    pub fn standardize(&mut self) -> Result<()> {
        let n = self.len();
        if n == 0 {
            return Ok(());
        }
        let inv_n = T::from_f64(1.0 / n as f64);

        for j in 0..self.num_features() {
            let sum = (0..self.x.rows()).map(|i| self.x[(i, j)]).fold(T::zero(), |a, b| a + b);
            let mean = sum * inv_n;

            let var = (0..self.x.rows())
                .map(|i| {
                    let d = self.x[(i, j)] - mean;
                    d * d
                })
                .fold(T::zero(), |a, b| a + b)
                * inv_n;
            let std = var.sqrt();

            for i in 0..self.x.rows() {
                self.x[(i, j)] = if std == T::zero() { T::zero() } else { (self.x[(i, j)] - mean) / std };
            }
        }
        Ok(())
    }
}

impl<'a, T: Scalar> IntoIterator for &'a Dataset<T> {
    type Item = (&'a [T], &'a T);
    type IntoIter = DatasetIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T: Scalar> IntoIterator for &'a mut Dataset<T> {
    type Item = (&'a mut [T], &'a mut T);
    type IntoIter = DatasetIterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T: Scalar> IntoIterator for Dataset<T> {
    type Item = (Vec<T>, T);
    type IntoIter = DatasetIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        let rows = self.x.rows();
        let cols = self.x.cols();
        let features = self.x.into_vec().into_iter();
        let targets = self.y.into_iter();
        let feature_rows = features.len().checked_div(cols).unwrap_or(rows);
        let remaining = rows.min(feature_rows).min(targets.len());
        DatasetIntoIter { features, targets, cols, remaining }
    }
}

pub struct DatasetIter<'a, T: Scalar> {
    rows: MatrixRows<'a, T>,
    targets: Iter<'a, T>,
}

impl<'a, T: Scalar> Iterator for DatasetIter<'a, T> {
    type Item = (&'a [T], &'a T);

    fn next(&mut self) -> Option<Self::Item> {
        let row = self.rows.next()?;
        let target = self.targets.next()?;
        Some((row, target))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.rows.len().min(self.targets.len());
        (remaining, Some(remaining))
    }
}

impl<'a, T: Scalar> DoubleEndedIterator for DatasetIter<'a, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let row = self.rows.next_back()?;
        let target = self.targets.next_back()?;
        Some((row, target))
    }
}

impl<T: Scalar> ExactSizeIterator for DatasetIter<'_, T> {}

impl<T: Scalar> FusedIterator for DatasetIter<'_, T> {}

pub struct DatasetIterMut<'a, T: Scalar> {
    rows: MatrixRowsMut<'a, T>,
    targets: IterMut<'a, T>,
}

impl<'a, T: Scalar> Iterator for DatasetIterMut<'a, T> {
    type Item = (&'a mut [T], &'a mut T);

    fn next(&mut self) -> Option<Self::Item> {
        let row = self.rows.next()?;
        let target = self.targets.next()?;
        Some((row, target))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.rows.len().min(self.targets.len());
        (remaining, Some(remaining))
    }
}

impl<'a, T: Scalar> DoubleEndedIterator for DatasetIterMut<'a, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let row = self.rows.next_back()?;
        let target = self.targets.next_back()?;
        Some((row, target))
    }
}

impl<T: Scalar> ExactSizeIterator for DatasetIterMut<'_, T> {}

impl<T: Scalar> FusedIterator for DatasetIterMut<'_, T> {}

pub struct DatasetIntoIter<T: Scalar> {
    features: IntoIter<T>,
    targets: IntoIter<T>,
    cols: usize,
    remaining: usize,
}

impl<T: Scalar> Iterator for DatasetIntoIter<T> {
    type Item = (Vec<T>, T);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let mut row = Vec::with_capacity(self.cols);
        for _ in 0..self.cols {
            match self.features.next() {
                Some(value) => row.push(value),
                None => {
                    self.remaining = 0;
                    return None;
                }
            }
        }
        let target = self.targets.next()?;
        self.remaining -= 1;
        Some((row, target))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<T: Scalar> DoubleEndedIterator for DatasetIntoIter<T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }

        let mut row = Vec::with_capacity(self.cols);
        for _ in 0..self.cols {
            match self.features.next_back() {
                Some(value) => row.push(value),
                None => {
                    self.remaining = 0;
                    return None;
                }
            }
        }
        row.reverse();
        let target = self.targets.next_back()?;
        self.remaining -= 1;
        Some((row, target))
    }
}

impl<T: Scalar> ExactSizeIterator for DatasetIntoIter<T> {}

impl<T: Scalar> FusedIterator for DatasetIntoIter<T> {}

/// 批量迭代器，每次产出一个 [`Dataset`] 子集
#[derive(Debug)]
pub struct DatasetBatches<'a, T: Scalar> {
    dataset: &'a Dataset<T>,
    batch_size: usize,
    front: usize,
    n: usize,
}

impl<'a, T: Scalar> Iterator for DatasetBatches<'a, T> {
    type Item = Dataset<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.n {
            return None;
        }
        let end = (self.front + self.batch_size).min(self.n);
        let indices: Vec<usize> = (self.front..end).collect();
        self.front = end;
        let x = self
            .dataset
            .x
            .select_rows(&indices)
            .expect("batch indices are always in bounds");
        let y = indices.iter().map(|&k| self.dataset.y[k]).collect();
        Some(Dataset::new_unchecked(x, y))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.n - self.front).div_ceil(self.batch_size);
        (remaining, Some(remaining))
    }
}

impl<T: Scalar> ExactSizeIterator for DatasetBatches<'_, T> {}

impl<T: Scalar> FusedIterator for DatasetBatches<'_, T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iterators() -> Result<()> {
        let mut dataset = Dataset::new(Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?, vec![0.0, 1.0])?;

        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.num_features(), 2);

        // Immutable iteration
        let samples = dataset.iter().map(|(x, y)| (x.to_vec(), *y)).collect::<Vec<_>>();
        assert_eq!(samples, vec![(vec![1.0, 2.0], 0.0), (vec![3.0, 4.0], 1.0),]);

        // Mutable iteration
        for (x, y) in &mut dataset {
            x[0] *= 2.0;
            *y += 1.0;
        }
        assert_eq!(dataset.x.as_slice(), &[2.0, 2.0, 6.0, 4.0]);
        assert_eq!(dataset.y, vec![1.0, 2.0]);

        // Double-ended iteration
        assert_eq!(dataset.iter().next_back().unwrap().0, &[6.0, 4.0]);

        // Owned iteration
        let mut owned = dataset.into_iter();
        assert_eq!(owned.next(), Some((vec![2.0, 2.0], 1.0)));
        assert_eq!(owned.next_back(), Some((vec![6.0, 4.0], 2.0)));
        assert_eq!(owned.len(), 0);

        Ok(())
    }

    #[test]
    fn test_zero_column_matrix_row_iterator() {
        let mut matrix = Matrix::<f64>::zeros(3, 0);
        assert_eq!(matrix.row_iter().count(), 3);
        assert_eq!(matrix.row_iter_mut().count(), 3);
    }

    fn numeric_dataset(n: usize) -> Result<Dataset<f64>> {
        let x = Matrix::new(n, 1, (0..n).map(|v| v as f64).collect())?;
        let y = (0..n).map(|v| v as f64).collect();
        Dataset::new(x, y)
    }

    #[test]
    fn test_split() -> Result<()> {
        let dataset = numeric_dataset(10)?;
        let parts = dataset.split(&[0.7, 0.3])?;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].len(), 7);
        assert_eq!(parts[1].len(), 3);
        assert_eq!(parts[0].y[0], 0.0);
        assert_eq!(parts[1].y[0], 7.0);
        Ok(())
    }

    #[test]
    fn test_split_single_ratio() -> Result<()> {
        let dataset = numeric_dataset(4)?;
        let parts = dataset.split(&[1.0])?;
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 4);
        Ok(())
    }

    #[test]
    fn test_split_rejects_bad_ratios() {
        let dataset = numeric_dataset(4).unwrap();
        assert!(dataset.clone().split(&[]).is_err());
        assert!(dataset.clone().split(&[0.5, 0.4]).is_err());
        assert!(dataset.clone().split(&[0.5, -0.5]).is_err());
        assert!(dataset.split(&[f64::NAN]).is_err());
    }

    #[test]
    fn test_batch_iter() -> Result<()> {
        let dataset = numeric_dataset(5)?;
        let batches: Vec<_> = dataset.batch_iter(2)?.collect();
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].len(), 2);
        assert_eq!(batches[1].len(), 2);
        assert_eq!(batches[2].len(), 1);
        assert_eq!(batches[2].y, vec![4.0]);
        Ok(())
    }

    #[test]
    fn test_batch_iter_rejects_zero_size() {
        let dataset = numeric_dataset(5).unwrap();
        assert!(dataset.batch_iter(0).is_err());
    }

    #[test]
    fn test_standardize() -> Result<()> {
        let mut dataset = numeric_dataset(4)?;
        dataset.standardize()?;
        assert!(dataset.x.mean().abs() < 1e-12);
        let var = dataset.x.iter().map(|&v| v * v).sum::<f64>() / 4.0;
        assert!((var - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_shuffle_is_deterministic() -> Result<()> {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut a = numeric_dataset(8)?;
        let mut b = numeric_dataset(8)?;
        let mut rng_a = ChaCha8Rng::seed_from_u64(42);
        let mut rng_b = ChaCha8Rng::seed_from_u64(42);
        a.shuffle(&mut rng_a)?;
        b.shuffle(&mut rng_b)?;
        assert_eq!(a.x, b.x);
        assert_eq!(a.y, b.y);
        Ok(())
    }
}
