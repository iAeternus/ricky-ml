use ml_backend::CpuBackend;
use ml_core::{LinearAlgebraBackend, Matrix, Result};

#[test]
fn test_solve_least_squares_known_solution() -> Result<()> {
    let backend = CpuBackend;
    // y = 1 + 2x
    let design = Matrix::<f64>::new(4, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0])?;
    let targets: Vec<f64> = vec![1.0, 3.0, 5.0, 7.0];
    let sol = backend.solve_least_squares(&design, &targets, 1e-12)?;
    assert_eq!(sol.len(), 2);
    assert!((sol[0] - 1.0).abs() < 1e-9);
    assert!((sol[1] - 2.0).abs() < 1e-9);
    Ok(())
}

#[test]
fn test_solve_least_squares_rank_deficient() -> Result<()> {
    let backend = CpuBackend;
    // 所有行相同，设计矩阵秩亏
    let design = Matrix::<f64>::new(3, 2, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0])?;
    let targets: Vec<f64> = vec![1.0, 2.0, 3.0];
    let sol = backend.solve_least_squares(&design, &targets, 1e-12)?;
    assert_eq!(sol.len(), 2);
    assert!(sol.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_solve_least_squares_rejects_dimension_mismatch() {
    let backend = CpuBackend;
    let design = Matrix::<f64>::zeros(3, 2);
    let targets: Vec<f64> = vec![1.0, 2.0];
    assert!(backend.solve_least_squares(&design, &targets, 1e-12).is_err());
}

#[test]
fn test_solve_least_squares_rejects_bad_tolerance() {
    let backend = CpuBackend;
    let design = Matrix::<f64>::zeros(3, 2);
    let targets: Vec<f64> = vec![1.0, 2.0, 3.0];
    assert!(backend.solve_least_squares(&design, &targets, 0.0).is_err());
    assert!(backend.solve_least_squares(&design, &targets, -1.0).is_err());
}

#[test]
fn test_solve_least_squares_rejects_non_finite_input() {
    let backend = CpuBackend;
    let design = Matrix::<f64>::new(2, 1, vec![1.0, 2.0]).unwrap();
    let targets: Vec<f64> = vec![1.0, f64::NAN];
    assert!(backend.solve_least_squares(&design, &targets, 1e-12).is_err());
}

#[test]
fn test_matmul_matches_expected() -> Result<()> {
    let backend = CpuBackend;
    let a = Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Matrix::<f64>::new(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    let c = backend.matmul(&a, &b)?;
    assert_eq!(c.shape(), (2, 2));
    assert_eq!(c.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
    Ok(())
}

#[test]
fn test_matmul_shape_mismatch() {
    let backend = CpuBackend;
    let a = Matrix::<f64>::zeros(2, 3);
    let b = Matrix::<f64>::zeros(2, 3);
    assert!(backend.matmul(&a, &b).is_err());
}

#[test]
fn test_matvec() -> Result<()> {
    let backend = CpuBackend;
    let a = Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let v = vec![1.0_f64, 2.0, 3.0];
    let out = backend.matvec(&a, &v)?;
    assert_eq!(out, vec![14.0, 32.0]);
    Ok(())
}

#[test]
fn test_matvec_shape_mismatch() {
    let backend = CpuBackend;
    let a = Matrix::<f64>::zeros(2, 3);
    let v = vec![1.0_f64, 2.0];
    assert!(backend.matvec(&a, &v).is_err());
}
