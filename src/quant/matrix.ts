/**
 * Aurelia Wealth · 曜金智投 — Institutional Dense Linear Algebra Kernel
 * Pure TypeScript, zero external dependencies, deterministic IEEE-754 double precision.
 */

import { CORRELATION_MATRIX, VOLATILITIES_VEC } from '../data/assets';

export function identityMatrix(n: number): number[][] {
  const out: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) out[i][i] = 1;
  return out;
}

export function transpose(A: number[][]): number[][] {
  const rows = A.length;
  const cols = rows > 0 ? A[0].length : 0;
  const out: number[][] = Array.from({ length: cols }, () => new Array<number>(rows).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[j][i] = A[i][j];
    }
  }
  return out;
}

export function matMul(A: number[][], B: number[][]): number[][] {
  const m = A.length;
  const k = m > 0 ? A[0].length : 0;
  const n = B.length > 0 ? B[0].length : 0;
  if (B.length !== k) {
    throw new Error(`matMul dimension mismatch: (${m}x${k}) * (${B.length}x${n})`);
  }
  const out: number[][] = Array.from({ length: m }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < m; i++) {
    const rowA = A[i];
    const rowOut = out[i];
    for (let p = 0; p < k; p++) {
      const aip = rowA[p];
      if (aip === 0) continue;
      const rowB = B[p];
      for (let j = 0; j < n; j++) {
        rowOut[j] += aip * rowB[j];
      }
    }
  }
  return out;
}

export function matVec(A: number[][], v: number[]): number[] {
  const m = A.length;
  const out = new Array<number>(m).fill(0);
  for (let i = 0; i < m; i++) {
    const row = A[i];
    let sum = 0;
    for (let j = 0; j < row.length; j++) {
      sum += row[j] * v[j];
    }
    out[i] = sum;
  }
  return out;
}

export function vecDot(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

export function vecAdd(a: number[], b: number[]): number[] {
  return a.map((val, i) => val + b[i]);
}

export function vecSub(a: number[], b: number[]): number[] {
  return a.map((val, i) => val - b[i]);
}

export function vecScale(a: number[], scalar: number): number[] {
  return a.map((val) => val * scalar);
}

export function matAdd(A: number[][], B: number[][]): number[][] {
  return A.map((row, i) => row.map((val, j) => val + B[i][j]));
}

export function matScale(A: number[][], scalar: number): number[][] {
  return A.map((row) => row.map((val) => val * scalar));
}

export function quadraticForm(v: number[], M: number[][]): number {
  let sum = 0;
  const n = v.length;
  for (let i = 0; i < n; i++) {
    const vi = v[i];
    const row = M[i];
    for (let j = 0; j < n; j++) {
      sum += vi * row[j] * v[j];
    }
  }
  return sum;
}

/**
 * Construct Covariance Matrix: Sigma = diag(vols) * corr * diag(vols)
 */
export function covFromCorrVol(corr: number[][], vols: number[]): number[][] {
  const n = vols.length;
  const cov: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      cov[i][j] = corr[i][j] * vols[i] * vols[j];
    }
  }
  return cov;
}

/**
 * Cholesky-Banachiewicz Decomposition: A = L * L^T (lower triangular L).
 * Throws if matrix is not symmetric positive definite.
 */
export function cholesky(A: number[][]): number[][] {
  const n = A.length;
  const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) {
        sum += L[i][k] * L[j][k];
      }
      if (i === j) {
        const diag = A[i][i] - sum;
        if (diag <= 1e-14) {
          throw new Error(
            `Matrix is not positive definite at index ${i} (diag=${diag.toExponential(3)})`
          );
        }
        L[i][j] = Math.sqrt(diag);
      } else {
        L[i][j] = (A[i][j] - sum) / L[j][j];
      }
    }
  }
  return L;
}

/**
 * Checks whether a symmetric matrix is strictly positive definite via Cholesky.
 */
export function verifyPositiveDefinite(A: number[][]): {
  isPositiveDefinite: boolean;
  minDiagonal: number;
  choleskyFactor?: number[][];
} {
  try {
    const L = cholesky(A);
    let minDiag = Infinity;
    for (let i = 0; i < L.length; i++) {
      if (L[i][i] < minDiag) minDiag = L[i][i];
    }
    return { isPositiveDefinite: true, minDiagonal: minDiag, choleskyFactor: L };
  } catch {
    return { isPositiveDefinite: false, minDiagonal: 0 };
  }
}

/**
 * Gauss-Jordan Matrix Inversion with Partial Pivoting for numerical stability.
 */
export function invertMatrix(A: number[][]): number[][] {
  const n = A.length;
  const aug: number[][] = Array.from({ length: n }, (_, i) => {
    const row = new Array<number>(2 * n).fill(0);
    for (let j = 0; j < n; j++) row[j] = A[i][j];
    row[n + i] = 1;
    return row;
  });

  for (let col = 0; col < n; col++) {
    // Partial pivot selection
    let pivotRow = col;
    let maxAbs = Math.abs(aug[col][col]);
    for (let r = col + 1; r < n; r++) {
      const absVal = Math.abs(aug[r][col]);
      if (absVal > maxAbs) {
        maxAbs = absVal;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-14) {
      throw new Error(`Matrix is singular or nearly singular at column ${col}`);
    }
    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col][col];
    const rowCol = aug[col];
    for (let j = col; j < 2 * n; j++) {
      rowCol[j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      const rowR = aug[r];
      for (let j = col; j < 2 * n; j++) {
        rowR[j] -= factor * rowCol[j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

/**
 * Estimates the largest eigenvalue of a symmetric PSD matrix via power iteration.
 */
export function spectralNorm(A: number[][], iterations = 30): number {
  const n = A.length;
  let v = new Array<number>(n).fill(1 / Math.sqrt(n));
  let eigenvalue = 0;
  for (let k = 0; k < iterations; k++) {
    const Av = matVec(A, v);
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += Av[i] * Av[i];
    const norm = Math.sqrt(normSq);
    if (norm < 1e-15) return 0;
    eigenvalue = vecDot(v, Av);
    v = Av.map((x) => x / norm);
  }
  return Math.max(eigenvalue, 1e-10);
}

/**
 * Precomputed global 10×10 covariance matrix & Cholesky factors for the Aurelia ETF Universe.
 */
export const COVARIANCE_MATRIX: number[][] = covFromCorrVol(
  CORRELATION_MATRIX,
  VOLATILITIES_VEC
);

export const CORRELATION_CHOLESKY: number[][] = cholesky(CORRELATION_MATRIX);
export const COVARIANCE_CHOLESKY: number[][] = cholesky(COVARIANCE_MATRIX);
