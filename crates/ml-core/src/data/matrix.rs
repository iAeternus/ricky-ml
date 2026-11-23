use std::{
    iter::FusedIterator,
    ops::{Index, IndexMut},
    slice::{Iter, IterMut},
};

use crate::{MlError, Result, data::Scalar, utils};

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix<T: Scalar> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: Scalar> Matrix<T> {
    pub(crate) fn new_unchecked(rows: usize, cols: usize, data: Vec<T>) -> Self {
        Self { rows, cols, data }
    }

    pub fn new(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(MlError::Shape(format!(
                "matrix {rows}x{cols} requires {} values, got {}",
                rows.saturating_mul(cols),
                data.len()
            )));
        }
        utils::validate_scalar_slice(&data)?;
        Ok(Self::new_unchecked(rows, cols, data))
    }

    pub fn empty() -> Self {
        Self::new_unchecked(0, 0, Vec::new())
    }

    pub fn from_rows(rows: &[&[T]]) -> Result<Self> {
        let cols = rows.first().map_or(0, |r| r.len());
        if rows.iter().any(|r| r.len() != cols) {
            return Err(MlError::Shape("ragged matrix rows".into()));
        }
        let data = rows.iter().flat_map(|r| r.iter().copied()).collect();
        Self::new(rows.len(), cols, data)
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new_unchecked(rows, cols, vec![T::zero(); rows.saturating_mul(cols)])
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self::new_unchecked(rows, cols, vec![T::one(); rows.saturating_mul(cols)])
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        if row >= self.rows || col >= self.cols {
            return Err(MlError::InvalidInput(format!(
                "matrix index ({row}, {col}) out of bounds for {}x{}",
                self.rows, self.cols
            )));
        }
        Ok(self[(row, col)])
    }

    pub fn set(&mut self, row: usize, col: usize, value: T) -> Result<()> {
        if row >= self.rows || col >= self.cols || !value.is_finite() {
            return Err(MlError::InvalidInput(
                "invalid matrix index or non-finite value".into(),
            ));
        }
        self[(row, col)] = value;
        Ok(())
    }

    pub fn row(&self, index: usize) -> Result<&[T]> {
        if index >= self.rows {
            return Err(MlError::InvalidInput(format!(
                "row index {index} out of bounds"
            )));
        }
        let start = index * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    pub fn column(&self, col: usize) -> Result<Vec<T>> {
        if col >= self.cols {
            return Err(MlError::InvalidInput("column out of bounds".into()));
        }
        Ok((0..self.rows).map(|r| self[(r, col)]).collect())
    }

    pub fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        let mut data = Vec::with_capacity(indices.len() * self.cols);
        for &i in indices {
            data.extend_from_slice(self.row(i)?);
        }
        Self::new(indices.len(), self.cols, data)
    }

    pub fn validate_non_empty(&self) -> Result<()> {
        if self.rows == 0 || self.cols == 0 {
            Err(MlError::InvalidInput(
                "matrix must have at least one row and one column".into(),
            ))
        } else {
            Ok(())
        }
    }

    pub fn iter(&self) -> Iter<'_, T> {
        self.data.iter()
    }

    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        self.data.iter_mut()
    }

    pub fn row_iter(&self) -> MatrixRows<'_, T> {
        MatrixRows {
            data: &self.data,
            cols: self.cols,
            front: 0,
            back: self.rows,
        }
    }

    pub fn row_iter_mut(&mut self) -> MatrixRowsMut<'_, T> {
        MatrixRowsMut {
            data: Some(&mut self.data),
            cols: self.cols,
            remaining: self.rows,
        }
    }
}

impl<T: Scalar> Default for Matrix<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: Scalar> Index<(usize, usize)> for Matrix<T> {
    type Output = T;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        &self.data[row * self.cols + col]
    }
}

impl<T: Scalar> IndexMut<(usize, usize)> for Matrix<T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        &mut self.data[row * self.cols + col]
    }
}

impl<T: Scalar> IntoIterator for Matrix<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl<'a, T: Scalar> IntoIterator for &'a Matrix<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T: Scalar> IntoIterator for &'a mut Matrix<T> {
    type Item = &'a mut T;
    type IntoIter = IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

#[derive(Debug, Clone)]
pub struct MatrixRows<'a, T> {
    data: &'a [T],
    cols: usize,
    front: usize,
    back: usize,
}

impl<'a, T> Iterator for MatrixRows<'a, T> {
    type Item = &'a [T];

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let row = self.front;
        self.front += 1;
        let start = row * self.cols;
        Some(&self.data[start..start + self.cols])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back - self.front;
        (remaining, Some(remaining))
    }
}

impl<T> DoubleEndedIterator for MatrixRows<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        let start = self.back * self.cols;
        Some(&self.data[start..start + self.cols])
    }
}

impl<T> ExactSizeIterator for MatrixRows<'_, T> {}

impl<T> FusedIterator for MatrixRows<'_, T> {}

#[derive(Debug)]
pub struct MatrixRowsMut<'a, T> {
    data: Option<&'a mut [T]>,
    cols: usize,
    remaining: usize,
}

impl<'a, T> Iterator for MatrixRowsMut<'a, T> {
    type Item = &'a mut [T];

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let data = self.data.take()?;
        let (row, rest) = data.split_at_mut(self.cols);
        self.data = Some(rest);
        self.remaining -= 1;
        Some(row)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<T> DoubleEndedIterator for MatrixRowsMut<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let data = self.data.take()?;
        let split = data.len() - self.cols;
        let (rest, row) = data.split_at_mut(split);
        self.data = Some(rest);
        self.remaining -= 1;
        Some(row)
    }
}

impl<T> ExactSizeIterator for MatrixRowsMut<'_, T> {}

impl<T> FusedIterator for MatrixRowsMut<'_, T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() -> Result<()> {
        let data: Vec<f64> = (0..12).map(|x| x as f64).collect();
        let m = Matrix::new(3, 4, data.clone())?;
        assert_eq!(m.shape(), (3, 4));
        assert_eq!(m.rows(), 3);
        assert_eq!(m.cols(), 4);
        assert_eq!(m.as_slice(), data.as_slice());
        Ok(())
    }

    #[test]
    fn test_new_shape_mismatch() {
        let result = Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 3.0]);
        assert!(matches!(result, Err(MlError::Shape(_))));
    }

    #[test]
    fn test_new_rejects_nan() {
        let result = Matrix::new(1, 2, vec![1.0_f64, f64::NAN]);
        assert!(matches!(result, Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_new_rejects_infinity() {
        let result = Matrix::new(1, 2, vec![1.0_f64, f64::INFINITY]);
        assert!(matches!(result, Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_empty() {
        let m = Matrix::<f64>::empty();
        assert_eq!(m.shape(), (0, 0));
        assert!(m.as_slice().is_empty());
    }

    #[test]
    fn test_from_rows() -> Result<()> {
        let rows: &[&[f64]] = &[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]];
        let m = Matrix::from_rows(rows)?;
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        Ok(())
    }

    #[test]
    fn test_from_rows_empty() -> Result<()> {
        let m = Matrix::<f64>::from_rows(&[])?;
        assert_eq!(m.shape(), (0, 0));
        assert!(m.as_slice().is_empty());
        Ok(())
    }

    #[test]
    fn test_from_rows_ragged() {
        let rows: &[&[f64]] = &[&[1.0, 2.0], &[3.0, 4.0, 5.0]];
        let result = Matrix::from_rows(rows);
        assert!(matches!(result, Err(MlError::Shape(_))));
    }

    #[test]
    fn test_zeros() {
        let m = Matrix::<f64>::zeros(2, 3);
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.as_slice(), &[0.0; 6]);
    }

    #[test]
    fn test_ones() {
        let m = Matrix::<f64>::ones(2, 3);
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.as_slice(), &[1.0; 6]);
    }

    #[test]
    fn test_zeros_with_zero_dimension() {
        let m = Matrix::<f64>::zeros(0, 3);
        assert_eq!(m.shape(), (0, 3));
        assert!(m.as_slice().is_empty());
    }

    #[test]
    fn test_shape() {
        let m = Matrix::<f64>::zeros(3, 4);
        assert_eq!(m.rows(), 3);
        assert_eq!(m.cols(), 4);
        assert_eq!(m.shape(), (3, 4));
    }

    #[test]
    fn test_as_slice() {
        let m = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(m.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_into_vec() {
        let m = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let data = m.into_vec();
        assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_row() -> Result<()> {
        let m = Matrix::new(3, 2, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        assert_eq!(m.row(0)?, &[1.0, 2.0]);
        assert_eq!(m.row(1)?, &[3.0, 4.0]);
        assert_eq!(m.row(2)?, &[5.0, 6.0]);
        Ok(())
    }

    #[test]
    fn test_row_out_of_bounds() {
        let m = Matrix::<f64>::zeros(2, 3);
        assert!(matches!(m.row(2), Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_get() -> Result<()> {
        let m = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        assert_eq!(m.get(0, 0)?, 1.0);
        assert_eq!(m.get(0, 2)?, 3.0);
        assert_eq!(m.get(1, 1)?, 5.0);
        Ok(())
    }

    #[test]
    fn test_get_out_of_bounds() {
        let m = Matrix::<f64>::zeros(2, 3);
        assert!(matches!(m.get(2, 0), Err(MlError::InvalidInput(_))));
        assert!(matches!(m.get(0, 3), Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_column() -> Result<()> {
        let m = Matrix::new(3, 2, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        assert_eq!(m.column(0)?, vec![1.0, 3.0, 5.0]);
        assert_eq!(m.column(1)?, vec![2.0, 4.0, 6.0]);
        Ok(())
    }

    #[test]
    fn test_column_out_of_bounds() {
        let m = Matrix::<f64>::zeros(2, 3);
        assert!(matches!(m.column(3), Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_set() -> Result<()> {
        let mut m = Matrix::<f64>::zeros(2, 2);
        m.set(0, 0, 1.0)?;
        m.set(1, 1, 5.0)?;
        assert_eq!(m.get(0, 0)?, 1.0);
        assert_eq!(m.get(1, 1)?, 5.0);
        Ok(())
    }

    #[test]
    fn test_set_out_of_bounds() {
        let mut m = Matrix::<f64>::zeros(2, 2);
        assert!(matches!(m.set(2, 0, 1.0), Err(MlError::InvalidInput(_))));
        assert!(matches!(m.set(0, 2, 1.0), Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_set_rejects_nan() {
        let mut m = Matrix::<f64>::zeros(2, 2);
        assert!(matches!(
            m.set(0, 0, f64::NAN),
            Err(MlError::InvalidInput(_))
        ));
        assert_eq!(m.get(0, 0).unwrap(), 0.0);
    }

    #[test]
    fn test_set_rejects_infinity() {
        let mut m = Matrix::<f64>::zeros(2, 2);
        assert!(matches!(
            m.set(0, 0, f64::INFINITY),
            Err(MlError::InvalidInput(_))
        ));
        assert_eq!(m.get(0, 0).unwrap(), 0.0);
    }

    #[test]
    fn test_select_rows() -> Result<()> {
        let m = Matrix::new(3, 2, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        let selected = m.select_rows(&[2, 0])?;
        assert_eq!(selected.shape(), (2, 2));
        assert_eq!(selected.as_slice(), &[5.0, 6.0, 1.0, 2.0]);
        Ok(())
    }

    #[test]
    fn test_select_rows_with_duplicates() -> Result<()> {
        let m = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let selected = m.select_rows(&[1, 1, 0])?;
        assert_eq!(selected.shape(), (3, 2));
        assert_eq!(selected.as_slice(), &[3.0, 4.0, 3.0, 4.0, 1.0, 2.0]);
        Ok(())
    }

    #[test]
    fn test_select_rows_empty() -> Result<()> {
        let m = Matrix::<f64>::zeros(3, 2);
        let selected = m.select_rows(&[])?;
        assert_eq!(selected.shape(), (0, 2));
        assert!(selected.as_slice().is_empty());
        Ok(())
    }

    #[test]
    fn test_select_rows_out_of_bounds() {
        let m = Matrix::<f64>::zeros(3, 2);
        assert!(matches!(
            m.select_rows(&[0, 3]),
            Err(MlError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_validate_non_empty() -> Result<()> {
        let m = Matrix::<f64>::ones(2, 3);
        assert!(m.validate_non_empty().is_ok());
        Ok(())
    }

    #[test]
    fn test_validate_non_empty_zero_rows() {
        let m = Matrix::<f64>::zeros(0, 3);
        assert!(matches!(
            m.validate_non_empty(),
            Err(MlError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_validate_non_empty_zero_cols() {
        let m = Matrix::<f64>::zeros(3, 0);
        assert!(matches!(
            m.validate_non_empty(),
            Err(MlError::InvalidInput(_))
        ));
    }

    #[test]
    fn test_index() -> Result<()> {
        let m = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(0, 1)], 2.0);
        assert_eq!(m[(1, 0)], 3.0);
        assert_eq!(m[(1, 1)], 4.0);
        Ok(())
    }

    #[test]
    fn test_index_mut() {
        let mut m = Matrix::<f64>::zeros(2, 2);
        m[(0, 1)] = 3.0;
        m[(1, 0)] = 5.0;
        assert_eq!(m[(0, 1)], 3.0);
        assert_eq!(m[(1, 0)], 5.0);
    }

    #[test]
    #[should_panic]
    fn test_index_out_of_bounds() {
        let m = Matrix::<f64>::zeros(2, 2);
        let _ = m[(2, 0)];
    }

    #[test]
    fn test_default() {
        let m = Matrix::<f64>::default();
        assert_eq!(m.shape(), (0, 0));
        assert!(m.as_slice().is_empty());
    }

    #[test]
    fn test_clone() {
        let m = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let cloned = m.clone();
        assert_eq!(m, cloned);
    }

    #[test]
    fn test_partial_eq() {
        let a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let b = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let c = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 5.0]).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn test_iterators() -> Result<()> {
        let mut matrix = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;

        // Flat iterator
        assert_eq!(
            matrix.iter().copied().collect::<Vec<_>>(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        // Row iterator
        assert_eq!(
            matrix.row_iter().collect::<Vec<_>>(),
            vec![&[1.0, 2.0][..], &[3.0, 4.0][..]]
        );

        // Double-ended row iterator
        assert_eq!(matrix.row_iter().rev().next().unwrap(), &[3.0, 4.0]);

        // Mutable row iterator
        for row in matrix.row_iter_mut() {
            row[0] *= 2.0;
        }
        assert_eq!(matrix.as_slice(), &[2.0, 2.0, 6.0, 4.0]);

        // Mutable element iterator
        for value in &mut matrix {
            *value += 1.0;
        }
        assert_eq!(matrix.as_slice(), &[3.0, 3.0, 7.0, 5.0]);

        Ok(())
    }
}
