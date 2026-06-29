// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  GradCheck.swift — proving the autograd engine is correct.
// =============================================================================
//
//  WHY BOTHER?
//  -----------
//  The backward pass in `Value.swift` is hand-derived calculus. A single wrong
//  sign or a forgotten factor would silently corrupt every gradient, and the
//  network would fail to learn for mysterious reasons. So before we trust the
//  engine to train anything, we verify it numerically.
//
//  THE METHOD: compare analytic vs. numerical gradients
//  ----------------------------------------------------
//  There are two independent ways to get a derivative:
//
//    1. ANALYTIC (what our engine does): apply the chain rule symbolically.
//       Run `out.backward()` and read each input's `.grad`.
//
//    2. NUMERICAL (the definition of a derivative): nudge an input by a tiny
//       amount and watch how the output changes. We use the "central
//       difference" formula, which is more accurate than a one-sided one:
//
//             df/dx  ≈  ( f(x + ε) − f(x − ε) ) / (2ε)
//
//       Its error shrinks like ε² (versus ε for the one-sided version), so with
//       ε ≈ 1e-6 we expect agreement to many decimal places.
//
//  If the two methods agree across a function that exercises EVERY operation
//  (+, −, ·, /, pow, tanh, exp, log), we can be confident the backward rules
//  are right. This same trick ("gradient checking") is exactly how the authors
//  of real frameworks test their autodiff.

/// The single test function. It is written once and used in two modes:
///   * pass the live input Values and call `.backward()`  → analytic gradient
///   * pass perturbed copies and read `.data`             → numerical gradient
///
/// The body deliberately strings together all of our operations. Input values
/// were chosen so every intermediate stays in a valid domain (the arguments to
/// `log` and to the squaring stay positive, etc.).
private func testExpression(_ x: [Value]) -> Value {
    let a = x[0], b = x[1], c = x[2]

    let s = a * b + c        // multiply, then add        → 2·(-3) + 10 = 4
    let t = s.tanh()         // squash into (-1, 1)        → tanh(4) ≈ 0.999
    let u = t + 2.0          // shift to be safely positive → ≈ 2.999  (uses + Double)
    let v = u.pow(2.0)       // power rule                  → ≈ 8.995
    let denom = a * a + 1.0  // strictly positive
    let w = v / denom        // division (= v · denom^-1)   → positive
    let z = w.exp()          // exponential                 → positive
    let out = z.log() - b    // logarithm, then subtraction
    return out
}

/// Run the gradient check and print a small comparison table. Returns `true`
/// if every analytic gradient matches its numerical estimate within tolerance.
@discardableResult
func runGradientCheck() -> Bool {
    print("Function under test:")
    print("    s = a*b + c;  t = tanh(s);  u = t + 2;  v = u^2;")
    print("    w = v / (a*a + 1);  out = log(exp(w)) - b")
    print("Evaluated at a = 2, b = -3, c = 10\n")

    // --- Analytic gradients via backpropagation -----------------------------
    let inputs = [Value(2.0), Value(-3.0), Value(10.0)]
    let output = testExpression(inputs)
    output.backward()
    let analytic = inputs.map { $0.grad }

    // --- Numerical gradients via central differences ------------------------
    // For each input we rebuild the expression from scratch with that single
    // input nudged up and down by ε, using FRESH Value nodes each time (so no
    // stale gradients or shared state leak between evaluations).
    let eps = 1e-6
    let base = inputs.map { $0.data }
    var numerical = [Double](repeating: 0, count: inputs.count)
    for i in inputs.indices {
        var up = base
        var down = base
        up[i] += eps
        down[i] -= eps
        let fUp = testExpression(up.map { Value($0) }).data
        let fDown = testExpression(down.map { Value($0) }).data
        numerical[i] = (fUp - fDown) / (2 * eps)
    }

    // --- Compare -------------------------------------------------------------
    let names = ["a", "b", "c"]
    let tolerance = 1e-5
    var allMatch = true

    // Small left/right padding helpers so the table lines up without relying on
    // platform-specific `String(format:)` object specifiers (%@/%s differ
    // between Linux and macOS Foundation). We use `String(format:)` ONLY for
    // the floating-point columns, which behave identically on both platforms.
    func padLeft(_ s: String, _ width: Int) -> String {
        s.count >= width ? s : String(repeating: " ", count: width - s.count) + s
    }
    func padRight(_ s: String, _ width: Int) -> String {
        s.count >= width ? s : s + String(repeating: " ", count: width - s.count)
    }

    print(padRight("var", 6) + padLeft("analytic", 16)
          + padLeft("numerical", 16) + padLeft("|diff|", 14))
    for i in inputs.indices {
        let diff = abs(analytic[i] - numerical[i])
        if diff > tolerance { allMatch = false }
        let row = padRight(names[i], 6)
            + padLeft(String(format: "%.8f", analytic[i]), 16)
            + padLeft(String(format: "%.8f", numerical[i]), 16)
            + padLeft(String(format: "%.2e", diff), 14)
        print(row)
    }

    print("")
    if allMatch {
        print("RESULT: PASS — analytic and numerical gradients agree (tolerance \(tolerance)).")
        print("        The autograd engine computes correct derivatives. ✅")
    } else {
        print("RESULT: FAIL — gradients disagree beyond tolerance \(tolerance). ❌")
    }
    return allMatch
}
