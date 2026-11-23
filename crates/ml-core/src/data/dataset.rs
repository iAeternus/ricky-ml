use std::{
    iter::FusedIterator,
    slice::{Iter, IterMut},
    vec::IntoIter,
};

use crate::{
    Matrix, MlError, Result,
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
            return Err(MlError::Shape(format!(
                "{} samples but {} targets",
                x.rows(),
                y.len()
            )));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(MlError::InvalidInput(
                "targets contain NaN or infinity".into(),
            ));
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
        DatasetIter {
            rows: self.x.row_iter(),
            targets: self.y.iter(),
        }
    }

    pub fn iter_mut(&mut self) -> DatasetIterMut<'_, T> {
        let rows = self.x.row_iter_mut();
        let targets = self.y.iter_mut();
        DatasetIterMut { rows, targets }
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
        let feature_rows = if cols == 0 {
            rows
        } else {
            features.len() / cols
        };
        let remaining = rows.min(feature_rows).min(targets.len());
        DatasetIntoIter {
            features,
            targets,
            cols,
            remaining,
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iterators() -> Result<()> {
        let mut dataset = Dataset::new(
            Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?,
            vec![0.0, 1.0],
        )?;

        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.num_features(), 2);

        // Immutable iteration
        let samples = dataset
            .iter()
            .map(|(x, y)| (x.to_vec(), *y))
            .collect::<Vec<_>>();
        assert_eq!(samples, vec![(vec![1.0, 2.0], 0.0), (vec![3.0, 4.0], 1.0),]);

        // Mutable iteration
        for (x, y) in &mut dataset {
            x[0] *= 2.0;
            *y += 1.0;
        }
        assert_eq!(dataset.x.as_slice(), &[2.0, 2.0, 6.0, 4.0]);
        assert_eq!(dataset.y, vec![1.0, 2.0]);

        // Double-ended iteration
        assert_eq!(dataset.iter().rev().next().unwrap().0, &[6.0, 4.0]);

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
}
