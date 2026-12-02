use std::{
    iter::FusedIterator,
    ops::{Add, AddAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign},
    slice::{Iter, IterMut},
};

use crate::{MlError, RealFieldScalar, Result, data::Scalar, utils};

/// 行主序稠密矩阵
///
/// 数据保存在一维 `Vec` 中，按行优先排列。
/// 纯数据操作（构造、访问、转置、映射、切片）对任意 `Scalar` 开放；
/// 算术运算（加、减、乘、归约）要求 `T: RealFieldScalar`。
///
/// # 错误处理约定
/// - 契约型操作（矩阵运算形状不匹配、`Index`/`IndexMut` 越界）会 `panic`，
///   与 nalgebra / ndarray 一致；需要错误恢复时请使用 `try_*` 方法。
/// - 数据型错误（非有限值）返回 [`MlError::Numerical`]。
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
            return Err(MlError::Shape(format!("matrix {rows}x{cols} requires {} values, got {}", rows.saturating_mul(cols), data.len())));
        }
        utils::validate_slice_finite(&data)?;
        Ok(Self::new_unchecked(rows, cols, data))
    }

    /// 构造元素由闭包生成的矩阵，校验形状与有限性
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> T) -> Result<Self> {
        let mut data = Vec::with_capacity(rows.saturating_mul(cols));
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        Self::new(rows, cols, data)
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

    /// 单位矩阵
    ///
    /// # Panics
    /// `n * n` 溢出时 panic（契约型）。
    pub fn identity(n: usize) -> Self {
        let len = n.checked_mul(n).expect("identity matrix size overflow");
        let mut data = vec![T::zero(); len];
        for i in 0..n {
            data[i * n + i] = T::one();
        }
        Self::new_unchecked(n, n, data)
    }

    /// 对角矩阵，`diag` 为对角线元素
    pub fn diagonal(diag: &[T]) -> Result<Self> {
        utils::validate_slice_finite(diag)?;
        let n = diag.len();
        let len = n
            .checked_mul(n)
            .ok_or_else(|| MlError::Shape("diagonal matrix size overflow".into()))?;
        let mut data = vec![T::zero(); len];
        for (i, &value) in diag.iter().enumerate() {
            data[i * n + i] = value;
        }
        Ok(Self::new_unchecked(n, n, data))
    }

    /// 全零矩阵
    ///
    /// # Panics
    /// `rows * cols` 溢出时 panic（契约型）。
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let len = rows.checked_mul(cols).expect("matrix size overflow");
        Self::new_unchecked(rows, cols, vec![T::zero(); len])
    }

    /// 全一矩阵
    ///
    /// # Panics
    /// `rows * cols` 溢出时 panic（契约型）。
    pub fn ones(rows: usize, cols: usize) -> Self {
        let len = rows.checked_mul(cols).expect("matrix size overflow");
        Self::new_unchecked(rows, cols, vec![T::one(); len])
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

    /// 元素总数
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 是否没有元素
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        if row >= self.rows || col >= self.cols {
            return Err(MlError::InvalidInput(format!("matrix index ({row}, {col}) out of bounds for {}x{}", self.rows, self.cols)));
        }
        Ok(self[(row, col)])
    }

    /// 返回指定元素，不检查下标
    ///
    /// 调用者必须保证 `row < rows` 且 `col < cols`，否则越界 panic（契约型）。
    pub fn get_unchecked(&self, row: usize, col: usize) -> T {
        self.data[row * self.cols + col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: T) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(MlError::InvalidInput("matrix index out of bounds".into()));
        }
        if !value.is_finite() {
            return Err(MlError::Numerical("matrix value must be finite".into()));
        }
        self[(row, col)] = value;
        Ok(())
    }

    pub fn row(&self, index: usize) -> Result<&[T]> {
        if index >= self.rows {
            return Err(MlError::InvalidInput(format!("row index {index} out of bounds")));
        }
        Ok(self.row_unchecked(index))
    }

    /// 返回指定行，不检查下标
    ///
    /// 调用者必须保证 `index < rows`，否则越界 panic（契约型）。
    pub fn row_unchecked(&self, index: usize) -> &[T] {
        let start = index * self.cols;
        &self.data[start..start + self.cols]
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
        Ok(Self::new_unchecked(indices.len(), self.cols, data))
    }

    /// 按列索引选取列，顺序与 `indices` 一致，允许重复
    pub fn select_cols(&self, indices: &[usize]) -> Result<Self> {
        if let Some(&j) = indices.iter().find(|&&j| j >= self.cols) {
            return Err(MlError::InvalidInput(format!("column index {j} out of bounds for {} cols", self.cols)));
        }
        let mut data = Vec::with_capacity(indices.len() * self.rows);
        for i in 0..self.rows {
            for &j in indices {
                data.push(self[(i, j)]);
            }
        }
        Ok(Self::new_unchecked(self.rows, indices.len(), data))
    }

    /// 截取子矩阵 `[row, row+nrows) × [col, col+ncols)`
    ///
    /// 越界返回 [`MlError::Shape`]。
    pub fn block(&self, row: usize, col: usize, nrows: usize, ncols: usize) -> Result<Self> {
        let row_end = row.checked_add(nrows);
        let col_end = col.checked_add(ncols);
        if row_end.is_none_or(|end| end > self.rows) || col_end.is_none_or(|end| end > self.cols) {
            return Err(MlError::Shape(format!(
                "block {}x{} at ({row}, {col}) out of bounds for {}x{}",
                nrows, ncols, self.rows, self.cols
            )));
        }
        let mut data = Vec::with_capacity(nrows.saturating_mul(ncols));
        for i in row..row + nrows {
            for j in col..col + ncols {
                data.push(self[(i, j)]);
            }
        }
        Ok(Self::new_unchecked(nrows, ncols, data))
    }

    pub fn validate_non_empty(&self) -> Result<()> {
        if self.rows == 0 || self.cols == 0 {
            return Err(MlError::InvalidInput("matrix must have at least one row and one column".into()));
        }
        Ok(())
    }

    pub fn iter(&self) -> Iter<'_, T> {
        self.data.iter()
    }

    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        self.data.iter_mut()
    }

    pub fn row_iter(&self) -> MatrixRows<'_, T> {
        MatrixRows { data: &self.data, cols: self.cols, front: 0, back: self.rows }
    }

    pub fn row_iter_mut(&mut self) -> MatrixRowsMut<'_, T> {
        MatrixRowsMut { data: Some(&mut self.data), cols: self.cols, remaining: self.rows }
    }

    /// 列视图迭代器，逐个产出列引用（不拷贝）
    pub fn column_iter(&self) -> MatrixCols<'_, T> {
        MatrixCols { data: &self.data, rows: self.rows, cols: self.cols, front: 0, back: self.cols }
    }

    /// 转置
    pub fn transpose(&self) -> Self {
        let mut data = Vec::with_capacity(self.data.len());
        for j in 0..self.cols {
            for i in 0..self.rows {
                data.push(self[(i, j)]);
            }
        }
        Self::new_unchecked(self.cols, self.rows, data)
    }

    /// 逐元素映射，不校验输出有限性
    ///
    /// 若映射可能产生非有限值，请使用 [`Matrix::try_map`]。
    pub fn map(&self, f: impl Fn(T) -> T) -> Self {
        Self::new_unchecked(self.rows, self.cols, self.data.iter().copied().map(f).collect())
    }

    /// 逐元素映射并校验输出有限性
    pub fn try_map(&self, f: impl Fn(T) -> T) -> Result<Self> {
        let data = self.data.iter().copied().map(f).collect();
        Self::new(self.rows, self.cols, data)
    }
}

impl<T: RealFieldScalar> Matrix<T> {
    fn shape_mismatch(&self, rhs: &Self, op: &str) -> MlError {
        MlError::Shape(format!("matrix {op}: {}x{} and {}x{}", self.rows, self.cols, rhs.rows, rhs.cols))
    }

    /// 矩阵加法，形状不匹配返回 [`MlError::Shape`]
    pub fn try_add(&self, rhs: &Matrix<T>) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(self.shape_mismatch(rhs, "add"));
        }
        Ok(Self::new_unchecked(self.rows, self.cols, self.data.iter().zip(&rhs.data).map(|(&a, &b)| a + b).collect()))
    }

    /// 矩阵减法
    pub fn try_sub(&self, rhs: &Matrix<T>) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(self.shape_mismatch(rhs, "sub"));
        }
        Ok(Self::new_unchecked(self.rows, self.cols, self.data.iter().zip(&rhs.data).map(|(&a, &b)| a - b).collect()))
    }

    /// 矩阵乘法 `self * rhs`，要求 `self.cols == rhs.rows`
    pub fn try_mul(&self, rhs: &Matrix<T>) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(MlError::Shape(format!("matrix multiply: {}x{} and {}x{}", self.rows, self.cols, rhs.rows, rhs.cols)));
        }
        let mut data = vec![T::zero(); self.rows.saturating_mul(rhs.cols)];
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self[(i, k)];
                for j in 0..rhs.cols {
                    data[i * rhs.cols + j] = data[i * rhs.cols + j] + a * rhs[(k, j)];
                }
            }
        }
        Ok(Self::new_unchecked(self.rows, rhs.cols, data))
    }

    /// 逐元素乘法（Hadamard 积）
    pub fn mul_elementwise(&self, rhs: &Matrix<T>) -> Result<Self> {
        self.zip_with(rhs, |a, b| a * b)
    }

    /// 逐元素自定义二元运算
    pub fn zip_with(&self, rhs: &Matrix<T>, f: impl Fn(T, T) -> T) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(self.shape_mismatch(rhs, "zip_with"));
        }
        Ok(Self::new_unchecked(self.rows, self.cols, self.data.iter().zip(&rhs.data).map(|(&a, &b)| f(a, b)).collect()))
    }

    /// 标量数乘
    pub fn scale(&self, scalar: T) -> Self {
        self.map(|x| x * scalar)
    }

    /// 矩阵-向量乘法，要求 `self.cols == vec.len()`
    pub fn matvec(&self, vec: &[T]) -> Result<Vec<T>> {
        if self.cols != vec.len() {
            return Err(MlError::Shape(format!("matvec: {}x{} matrix and vector of length {}", self.rows, self.cols, vec.len())));
        }
        let mut out = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            let mut acc = T::zero();
            for j in 0..self.cols {
                acc = acc + self[(i, j)] * vec[j];
            }
            out.push(acc);
        }
        Ok(out)
    }

    /// 所有元素之和，空矩阵返回零
    pub fn sum(&self) -> T {
        self.data.iter().copied().fold(T::zero(), |a, b| a + b)
    }

    /// 每行元素之和，长度为 `rows`
    pub fn row_sums(&self) -> Vec<T> {
        (0..self.rows)
            .map(|i| {
                let start = i * self.cols;
                self.data[start..start + self.cols]
                    .iter()
                    .copied()
                    .fold(T::zero(), |a, b| a + b)
            })
            .collect()
    }

    /// 每列元素之和，长度为 `cols`
    pub fn col_sums(&self) -> Vec<T> {
        (0..self.cols)
            .map(|j| (0..self.rows).map(|i| self[(i, j)]).fold(T::zero(), |a, b| a + b))
            .collect()
    }

    /// 所有元素的均值，空矩阵返回零
    pub fn mean(&self) -> T {
        if self.data.is_empty() {
            return T::zero();
        }
        self.sum() / T::from_f64(self.data.len() as f64)
    }

    /// 绝对值最大值，空矩阵返回零
    pub fn max_abs(&self) -> T {
        self.data
            .iter()
            .copied()
            .map(|x| x.abs())
            .fold(T::zero(), |a, b| if b > a { b } else { a })
    }

    /// Frobenius 范数，采用 max-abs 缩放避免中间溢出
    pub fn norm(&self) -> T {
        let scale = self.max_abs();
        if scale == T::zero() {
            return T::zero();
        }
        let squared = self
            .data
            .iter()
            .copied()
            .map(|x| {
                let y = x / scale;
                y * y
            })
            .fold(T::zero(), |a, b| a + b);
        scale * squared.sqrt()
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

impl<T: Scalar> TryFrom<Vec<Vec<T>>> for Matrix<T> {
    type Error = MlError;

    fn try_from(rows: Vec<Vec<T>>) -> Result<Self> {
        let nrows = rows.len();
        let cols = rows.first().map_or(0, |r| r.len());
        if rows.iter().any(|r| r.len() != cols) {
            return Err(MlError::Shape("ragged matrix rows".into()));
        }
        let data = rows.into_iter().flatten().collect();
        Self::new(nrows, cols, data)
    }
}

/// 矩阵-矩阵二元运算符：`Add` / `Sub` / `Mul`
///
/// 运算符在形状不匹配时 panic（契约型，参考 nalgebra/ndarray）；
/// 需要错误恢复时使用对应的 `try_*` 方法。
macro_rules! impl_binary_op {
    ($trait:ident, $method:ident, $try:ident) => {
        impl<T: RealFieldScalar> $trait for Matrix<T> {
            type Output = Matrix<T>;

            fn $method(self, rhs: Matrix<T>) -> Matrix<T> {
                Matrix::$try(&self, &rhs).unwrap_or_else(|e| panic!("{e}"))
            }
        }
        impl<T: RealFieldScalar> $trait<&Matrix<T>> for Matrix<T> {
            type Output = Matrix<T>;

            fn $method(self, rhs: &Matrix<T>) -> Matrix<T> {
                Matrix::$try(&self, rhs).unwrap_or_else(|e| panic!("{e}"))
            }
        }
        impl<T: RealFieldScalar> $trait<Matrix<T>> for &Matrix<T> {
            type Output = Matrix<T>;

            fn $method(self, rhs: Matrix<T>) -> Matrix<T> {
                Matrix::$try(self, &rhs).unwrap_or_else(|e| panic!("{e}"))
            }
        }
        impl<T: RealFieldScalar> $trait<&Matrix<T>> for &Matrix<T> {
            type Output = Matrix<T>;

            fn $method(self, rhs: &Matrix<T>) -> Matrix<T> {
                Matrix::$try(self, rhs).unwrap_or_else(|e| panic!("{e}"))
            }
        }
    };
}

impl_binary_op!(Add, add, try_add);
impl_binary_op!(Sub, sub, try_sub);
impl_binary_op!(Mul, mul, try_mul);

impl<T: RealFieldScalar> Neg for Matrix<T> {
    type Output = Matrix<T>;

    fn neg(self) -> Matrix<T> {
        self.scale(-T::one())
    }
}

impl<T: RealFieldScalar> Neg for &Matrix<T> {
    type Output = Matrix<T>;

    fn neg(self) -> Matrix<T> {
        self.scale(-T::one())
    }
}

impl<T: RealFieldScalar> Mul<T> for Matrix<T> {
    type Output = Matrix<T>;

    fn mul(self, scalar: T) -> Matrix<T> {
        self.scale(scalar)
    }
}

impl<T: RealFieldScalar> Mul<T> for &Matrix<T> {
    type Output = Matrix<T>;

    fn mul(self, scalar: T) -> Matrix<T> {
        self.scale(scalar)
    }
}

impl<T: RealFieldScalar> AddAssign<&Matrix<T>> for Matrix<T> {
    fn add_assign(&mut self, rhs: &Matrix<T>) {
        let result = self.try_add(rhs).unwrap_or_else(|e| panic!("{e}"));
        self.data.copy_from_slice(result.as_slice());
    }
}

impl<T: RealFieldScalar> AddAssign<Matrix<T>> for Matrix<T> {
    fn add_assign(&mut self, rhs: Matrix<T>) {
        self.add_assign(&rhs);
    }
}

impl<T: RealFieldScalar> SubAssign<&Matrix<T>> for Matrix<T> {
    fn sub_assign(&mut self, rhs: &Matrix<T>) {
        let result = self.try_sub(rhs).unwrap_or_else(|e| panic!("{e}"));
        self.data.copy_from_slice(result.as_slice());
    }
}

impl<T: RealFieldScalar> SubAssign<Matrix<T>> for Matrix<T> {
    fn sub_assign(&mut self, rhs: Matrix<T>) {
        self.sub_assign(&rhs);
    }
}

impl<T: RealFieldScalar> MulAssign<T> for Matrix<T> {
    fn mul_assign(&mut self, scalar: T) {
        for value in &mut self.data {
            *value = *value * scalar;
        }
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

/// 列视图迭代器，逐个产出 [`Column`] 引用（不拷贝）
#[derive(Debug, Clone)]
pub struct MatrixCols<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    front: usize,
    back: usize,
}

impl<'a, T> Iterator for MatrixCols<'a, T> {
    type Item = Column<'a, T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let col = self.front;
        self.front += 1;
        Some(Column { data: self.data, stride: self.cols, col, current: 0, end: self.rows })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back - self.front;
        (remaining, Some(remaining))
    }
}

impl<T> DoubleEndedIterator for MatrixCols<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        Some(Column { data: self.data, stride: self.cols, col: self.back, current: 0, end: self.rows })
    }
}

impl<T> ExactSizeIterator for MatrixCols<'_, T> {}

impl<T> FusedIterator for MatrixCols<'_, T> {}

/// 单列视图
#[derive(Debug, Clone)]
pub struct Column<'a, T> {
    data: &'a [T],
    stride: usize,
    col: usize,
    current: usize,
    end: usize,
}

impl<'a, T> Iterator for Column<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current >= self.end {
            return None;
        }
        let index = self.current * self.stride + self.col;
        self.current += 1;
        Some(&self.data[index])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.end - self.current;
        (remaining, Some(remaining))
    }
}

impl<T> DoubleEndedIterator for Column<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.current >= self.end {
            return None;
        }
        self.end -= 1;
        let index = self.end * self.stride + self.col;
        Some(&self.data[index])
    }
}

impl<T> ExactSizeIterator for Column<'_, T> {}

impl<T> FusedIterator for Column<'_, T> {}

impl<'a, T: Clone> Column<'a, T> {
    /// 收集为 `Vec`
    pub fn to_vec(&self) -> Vec<T> {
        (0..self.len()).map(|i| self.data[i * self.stride + self.col].clone()).collect()
    }
}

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
        assert!(matches!(result, Err(MlError::Numerical(_))));
    }

    #[test]
    fn test_new_rejects_infinity() {
        let result = Matrix::new(1, 2, vec![1.0_f64, f64::INFINITY]);
        assert!(matches!(result, Err(MlError::Numerical(_))));
    }

    #[test]
    fn test_empty() {
        let m = Matrix::<f64>::empty();
        assert_eq!(m.shape(), (0, 0));
        assert!(m.as_slice().is_empty());
        assert_eq!(m.len(), 0);
        assert!(m.is_empty());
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
        assert_eq!(m.len(), 12);
        assert!(!m.is_empty());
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
        assert!(matches!(m.set(0, 0, f64::NAN), Err(MlError::Numerical(_))));
        assert_eq!(m.get(0, 0).unwrap(), 0.0);
    }

    #[test]
    fn test_set_rejects_infinity() {
        let mut m = Matrix::<f64>::zeros(2, 2);
        assert!(matches!(m.set(0, 0, f64::INFINITY), Err(MlError::Numerical(_))));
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
        assert!(matches!(m.select_rows(&[0, 3]), Err(MlError::InvalidInput(_))));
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
        assert!(matches!(m.validate_non_empty(), Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_validate_non_empty_zero_cols() {
        let m = Matrix::<f64>::zeros(3, 0);
        assert!(matches!(m.validate_non_empty(), Err(MlError::InvalidInput(_))));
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

        assert_eq!(matrix.iter().copied().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0, 4.0]);

        assert_eq!(matrix.row_iter().collect::<Vec<_>>(), vec![&[1.0, 2.0][..], &[3.0, 4.0][..]]);

        assert_eq!(matrix.row_iter().next_back().unwrap(), &[3.0, 4.0]);

        for row in matrix.row_iter_mut() {
            row[0] *= 2.0;
        }
        assert_eq!(matrix.as_slice(), &[2.0, 2.0, 6.0, 4.0]);

        for value in &mut matrix {
            *value += 1.0;
        }
        assert_eq!(matrix.as_slice(), &[3.0, 3.0, 7.0, 5.0]);

        Ok(())
    }

    #[test]
    fn test_identity() {
        let m = Matrix::<f64>::identity(3);
        assert_eq!(m.shape(), (3, 3));
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_eq!(m[(i, j)], expected);
            }
        }
    }

    #[test]
    fn test_diagonal() -> Result<()> {
        let m = Matrix::diagonal(&[1.0_f64, 2.0, 3.0])?;
        assert_eq!(m.shape(), (3, 3));
        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(1, 1)], 2.0);
        assert_eq!(m[(2, 2)], 3.0);
        assert_eq!(m[(0, 1)], 0.0);
        Ok(())
    }

    #[test]
    fn test_diagonal_rejects_non_finite() {
        assert!(matches!(Matrix::diagonal(&[1.0_f64, f64::NAN]), Err(MlError::Numerical(_))));
    }

    #[test]
    fn test_from_fn() -> Result<()> {
        let m = Matrix::from_fn(2, 3, |i, j| (i * 3 + j) as f64)?;
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.as_slice(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        Ok(())
    }

    #[test]
    fn test_from_fn_rejects_non_finite() {
        assert!(matches!(Matrix::from_fn(1, 2, |i, j| if i == 0 && j == 1 { f64::NAN } else { 0.0 }), Err(MlError::Numerical(_))));
    }

    #[test]
    fn test_try_from_vec() -> Result<()> {
        let m = Matrix::try_from(vec![vec![1.0_f64, 2.0], vec![3.0, 4.0]])?;
        assert_eq!(m.shape(), (2, 2));
        assert_eq!(m.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
        Ok(())
    }

    #[test]
    fn test_try_from_vec_ragged() {
        assert!(matches!(Matrix::try_from(vec![vec![1.0_f64], vec![2.0, 3.0]]), Err(MlError::Shape(_))));
    }

    #[test]
    fn test_add_sub() -> Result<()> {
        let a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let b = Matrix::new(2, 2, vec![5.0_f64, 6.0, 7.0, 8.0])?;
        assert_eq!(a.try_add(&b)?.as_slice(), &[6.0, 8.0, 10.0, 12.0]);
        assert_eq!(a.try_sub(&b)?.as_slice(), &[-4.0, -4.0, -4.0, -4.0]);
        Ok(())
    }

    #[test]
    fn test_add_shape_mismatch() {
        let a = Matrix::<f64>::zeros(2, 2);
        let b = Matrix::<f64>::zeros(3, 2);
        assert!(matches!(a.try_add(&b), Err(MlError::Shape(_))));
    }

    #[test]
    fn test_mul() -> Result<()> {
        let a = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        let b = Matrix::new(3, 2, vec![7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0])?;
        // [1 2 3; 4 5 6] * [7 8; 9 10; 11 12] = [58 64; 139 154]
        let c = a.try_mul(&b)?;
        assert_eq!(c.shape(), (2, 2));
        assert_eq!(c.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
        Ok(())
    }

    #[test]
    fn test_mul_shape_mismatch() {
        let a = Matrix::<f64>::zeros(2, 3);
        let b = Matrix::<f64>::zeros(2, 3);
        assert!(matches!(a.try_mul(&b), Err(MlError::Shape(_))));
    }

    #[test]
    fn test_mul_elementwise() -> Result<()> {
        let a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let b = Matrix::new(2, 2, vec![2.0_f64, 3.0, 4.0, 5.0])?;
        assert_eq!(a.mul_elementwise(&b)?.as_slice(), &[2.0, 6.0, 12.0, 20.0]);
        Ok(())
    }

    #[test]
    fn test_scale_and_neg() -> Result<()> {
        let a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        assert_eq!(a.scale(2.0).as_slice(), &[2.0, 4.0, 6.0, 8.0]);
        assert_eq!((-&a).as_slice(), &[-1.0, -2.0, -3.0, -4.0]);
        Ok(())
    }

    #[test]
    fn test_transpose() -> Result<()> {
        let a = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        let t = a.transpose();
        assert_eq!(t.shape(), (3, 2));
        assert_eq!(t.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(t.transpose(), a);
        Ok(())
    }

    #[test]
    fn test_map_and_try_map() -> Result<()> {
        let a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        assert_eq!(a.map(|x| x * x).as_slice(), &[1.0, 4.0, 9.0, 16.0]);
        assert_eq!(a.try_map(|x| x + 1.0)?.as_slice(), &[2.0, 3.0, 4.0, 5.0]);
        assert!(matches!(a.try_map(|x| x * f64::MAX), Err(MlError::Numerical(_))));
        Ok(())
    }

    #[test]
    fn test_reductions() -> Result<()> {
        let a = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        assert_eq!(a.sum(), 21.0);
        assert_eq!(a.row_sums(), vec![6.0, 15.0]);
        assert_eq!(a.col_sums(), vec![5.0, 7.0, 9.0]);
        assert_eq!(a.mean(), 3.5);
        assert_eq!(a.max_abs(), 6.0);
        assert!((a.norm() - 9.539392014169456).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_norm_extreme_values() -> Result<()> {
        let a = Matrix::new(1, 2, vec![1e200_f64, 1e200])?;
        assert!(a.norm().is_finite());
        Ok(())
    }

    #[test]
    fn test_empty_reductions() {
        let a = Matrix::<f64>::empty();
        assert_eq!(a.sum(), 0.0);
        assert_eq!(a.mean(), 0.0);
        assert_eq!(a.max_abs(), 0.0);
        assert_eq!(a.norm(), 0.0);
        assert!(a.row_sums().is_empty());
        assert!(a.col_sums().is_empty());
    }

    #[test]
    fn test_matvec() -> Result<()> {
        let a = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        assert_eq!(a.matvec(&[1.0, 2.0, 3.0])?, vec![14.0, 32.0]);
        assert!(matches!(a.matvec(&[1.0, 2.0]), Err(MlError::Shape(_))));
        Ok(())
    }

    #[test]
    fn test_select_cols() -> Result<()> {
        let a = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        let selected = a.select_cols(&[2, 0])?;
        assert_eq!(selected.shape(), (2, 2));
        assert_eq!(selected.as_slice(), &[3.0, 1.0, 6.0, 4.0]);
        Ok(())
    }

    #[test]
    fn test_select_cols_out_of_bounds() {
        let a = Matrix::<f64>::zeros(2, 3);
        assert!(matches!(a.select_cols(&[0, 3]), Err(MlError::InvalidInput(_))));
    }

    #[test]
    fn test_block() -> Result<()> {
        let a = Matrix::new(3, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])?;
        let b = a.block(1, 1, 2, 2)?;
        assert_eq!(b.shape(), (2, 2));
        assert_eq!(b.as_slice(), &[5.0, 6.0, 8.0, 9.0]);
        assert!(matches!(a.block(2, 2, 2, 2), Err(MlError::Shape(_))));
        Ok(())
    }

    #[test]
    fn test_column_iter() -> Result<()> {
        let a = Matrix::new(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
        let cols: Vec<Vec<f64>> = a.column_iter().map(|c| c.to_vec()).collect();
        assert_eq!(cols, vec![vec![1.0, 4.0], vec![2.0, 5.0], vec![3.0, 6.0]]);
        assert_eq!(a.column_iter().len(), 3);
        assert_eq!(a.column_iter().next_back().unwrap().to_vec(), vec![3.0, 6.0]);
        Ok(())
    }

    #[test]
    fn test_operator_matches_try_methods() -> Result<()> {
        let a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let b = Matrix::new(2, 2, vec![5.0_f64, 6.0, 7.0, 8.0])?;
        assert_eq!((&a + &b), a.try_add(&b)?);
        assert_eq!((&a - &b), a.try_sub(&b)?);
        assert_eq!((&a * &b), a.try_mul(&b)?);
        assert_eq!((&a * 2.0), a.scale(2.0));
        assert_eq!((-&a), a.scale(-1.0));
        Ok(())
    }

    #[test]
    fn test_operator_assign() -> Result<()> {
        let mut a = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let b = Matrix::new(2, 2, vec![5.0_f64, 6.0, 7.0, 8.0])?;
        a += &b;
        assert_eq!(a.as_slice(), &[6.0, 8.0, 10.0, 12.0]);
        a -= &b;
        assert_eq!(a.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
        a *= 3.0;
        assert_eq!(a.as_slice(), &[3.0, 6.0, 9.0, 12.0]);
        Ok(())
    }

    #[test]
    #[should_panic]
    fn test_operator_shape_mismatch_panics() {
        let a = Matrix::<f64>::zeros(2, 2);
        let b = Matrix::<f64>::zeros(3, 2);
        let _ = &a + &b;
    }

    #[test]
    fn test_row_unchecked() -> Result<()> {
        let m = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0])?;
        assert_eq!(m.row_unchecked(0), &[1.0, 2.0]);
        assert_eq!(m.get_unchecked(1, 1), 4.0);
        assert_eq!(m.row(1)?, m.row_unchecked(1));
        Ok(())
    }
}
