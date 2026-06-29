// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  Value.swift — a scalar reverse-mode automatic-differentiation engine.
// =============================================================================
//
//  This is the heart of the whole project. If you understand this file, you
//  understand how every modern deep-learning framework (PyTorch, TensorFlow,
//  JAX, MLX, ...) computes gradients under the hood. They do it for big arrays
//  on a GPU; we do it for single numbers on a CPU. The *idea* is identical.
//
//  THE PROBLEM WE ARE SOLVING
//  --------------------------
//  Training a neural network means minimizing a single number — the "loss" —
//  by nudging thousands of parameters in the direction that decreases it. To
//  know which direction that is, we need the partial derivative of the loss
//  with respect to every parameter. That collection of partial derivatives is
//  the "gradient". Computing it by hand for a deep network is hopeless, so we
//  let the computer do it automatically.
//
//  THE KEY INSIGHT: build a graph, then replay it backwards
//  --------------------------------------------------------
//  Every numerical computation, no matter how complex, is just a sequence of
//  elementary operations (+, *, tanh, ...). As we compute the forward value,
//  we secretly record each operation and which inputs ("children") produced
//  each result. This recording is a Directed Acyclic Graph (DAG) called the
//  "computation graph".
//
//  Once we have the final scalar output, we apply the chain rule from calculus
//  in reverse — from the output back toward the inputs — accumulating a
//  derivative at every node. This is "reverse-mode autodiff", a.k.a.
//  "backpropagation". The beauty is that it computes the derivative of ONE
//  output with respect to ALL inputs in a single backward pass.
//
//  THE CHAIN RULE, STATED PLAINLY
//  ------------------------------
//  If the loss L depends on a node `v`, and `v` is used by one or more "parent"
//  nodes p (the operations that consume v), then:
//
//        dL/dv  =  Σ over parents p of   (dL/dp) · (dp/dv)
//
//  In words: the gradient flowing into a node is the sum, over every place the
//  node is used, of (the gradient at the parent) times (the local derivative
//  of the parent with respect to this node). Each operation below knows its own
//  *local* derivative (dp/dv); the engine handles multiplying by the incoming
//  gradient (dL/dp) and summing the contributions.
//
//  WHY A CLASS (REFERENCE TYPE) AND NOT A STRUCT?
//  ----------------------------------------------
//  A node may be *shared*: the same `Value` can feed into several operations
//  (e.g. `x` appearing twice in `x*x + x`). The graph must reflect that those
//  are the SAME node so their gradient contributions add up. Reference
//  semantics (a class) give us shared identity for free; a struct (value
//  semantics) would copy the node and silently break gradient accumulation.

final class Value {

    // -------------------------------------------------------------------------
    //  Stored properties
    // -------------------------------------------------------------------------

    /// The forward value — the actual number this node holds (e.g. 3.0).
    /// We allow it to be mutated so the optimizer can update parameters in place
    /// (`p.data -= learningRate * p.grad`).
    var data: Double

    /// The gradient dL/d(self): how much the final loss `L` changes per unit
    /// change in `self.data`. It starts at 0 and is *accumulated* (+=) during
    /// the backward pass — never simply assigned — because a node used in
    /// several places receives a contribution from each (see the chain rule
    /// above). The optimizer reads this to know which way to step.
    var grad: Double

    /// The backward rule for the operation that PRODUCED this node. Given the
    /// already-accumulated gradient at this node (`outGrad` = dL/d(self)), it
    /// pushes the appropriate share into each child's `.grad`.
    ///
    /// Design note: the closure receives the upstream gradient as a *parameter*
    /// rather than reading it from `self`. That is deliberate — it means the
    /// closure only needs to capture this node's CHILDREN, never `self`. If it
    /// captured `self`, then `self` would strongly reference a closure that
    /// strongly references `self`: a retain cycle that leaks memory under ARC.
    /// By passing the gradient in, the graph stays a clean tree of strong
    /// references pointing only *downward* (parent → child), with no cycles.
    private var _backward: (_ outGrad: Double) -> Void

    /// The child nodes (operands) that were combined to produce this node.
    /// Leaf nodes (raw inputs / parameters) have no children. We keep these so
    /// the backward pass can find the whole graph by walking from the output.
    let children: [Value]

    /// A short human-readable tag for the operation that created this node
    /// (e.g. "+", "*", "tanh"). Purely for debugging / printing the graph.
    let op: String

    // -------------------------------------------------------------------------
    //  Construction
    // -------------------------------------------------------------------------

    /// Create a Value. Leaf values (the numbers you start with — inputs and
    /// trainable parameters) are made with just `Value(3.0)`. The `children`
    /// and `op` arguments are filled in by the arithmetic operations below when
    /// they build intermediate nodes.
    init(_ data: Double, children: [Value] = [], op: String = "") {
        self.data = data
        self.grad = 0.0
        self.children = children
        self.op = op
        // Leaves have nothing to back-propagate into, so the default rule is a
        // no-op. Operations replace this with their own rule.
        self._backward = { _ in }
    }

    // =========================================================================
    //  MARK: - Elementary operations
    //
    //  Each operation does TWO things:
    //    (1) FORWARD: compute the resulting number and wrap it in a new Value,
    //        recording its children so the graph is connected.
    //    (2) BACKWARD: install a closure capturing the local derivative(s), so
    //        that during back-propagation the incoming gradient is routed to
    //        the children correctly.
    // =========================================================================

    // -------------------------------------------------------------------------
    //  Addition:  out = a + b
    //  Local derivatives:  d(out)/da = 1,  d(out)/db = 1
    //  So an incoming gradient flows UNCHANGED into both operands. Addition is
    //  a "gradient distributor".
    // -------------------------------------------------------------------------
    static func + (a: Value, b: Value) -> Value {
        let out = Value(a.data + b.data, children: [a, b], op: "+")
        out._backward = { outGrad in
            // dL/da += (dL/dout) · (dout/da) = outGrad · 1
            a.grad += outGrad
            // dL/db += (dL/dout) · (dout/db) = outGrad · 1
            b.grad += outGrad
        }
        return out
    }

    // -------------------------------------------------------------------------
    //  Multiplication:  out = a * b
    //  Local derivatives:  d(out)/da = b,  d(out)/db = a
    //  Each operand receives the incoming gradient scaled by the OTHER operand.
    //  Multiplication is a "gradient switcher".
    // -------------------------------------------------------------------------
    static func * (a: Value, b: Value) -> Value {
        let out = Value(a.data * b.data, children: [a, b], op: "*")
        out._backward = { outGrad in
            // dL/da += outGrad · b.data
            a.grad += b.data * outGrad
            // dL/db += outGrad · a.data
            b.grad += a.data * outGrad
        }
        return out
    }

    // -------------------------------------------------------------------------
    //  Power with a CONSTANT exponent:  out = a^k   (k is a fixed Double)
    //  Local derivative (the familiar power rule):  d(out)/da = k · a^(k-1)
    //
    //  We only support a constant exponent (not Value^Value). That single case
    //  is enough to build division (a / b == a * b^(-1)) and square roots, and
    //  it keeps the derivative simple.
    // -------------------------------------------------------------------------
    func pow(_ k: Double) -> Value {
        let out = Value(Foundation.pow(self.data, k), children: [self], op: "^\(k)")
        out._backward = { outGrad in
            // dL/d(self) += outGrad · k · self^(k-1)
            self.grad += (k * Foundation.pow(self.data, k - 1)) * outGrad
        }
        return out
    }

    // -------------------------------------------------------------------------
    //  Hyperbolic tangent:  out = tanh(a)
    //  This is a classic "squashing" nonlinearity: it maps any real number into
    //  the open interval (-1, 1), giving the network its ability to model
    //  non-linear relationships.
    //  Local derivative:  d(tanh(a))/da = 1 - tanh(a)^2 = 1 - out^2
    //  (Notice we can reuse the already-computed forward value `out.data`.)
    // -------------------------------------------------------------------------
    func tanh() -> Value {
        let t = Foundation.tanh(self.data)
        let out = Value(t, children: [self], op: "tanh")
        out._backward = { outGrad in
            // dL/d(self) += outGrad · (1 - t^2)
            self.grad += (1 - t * t) * outGrad
        }
        return out
    }

    // -------------------------------------------------------------------------
    //  Exponential:  out = e^a
    //  Local derivative:  d(e^a)/da = e^a = out  (the exponential is its own
    //  derivative — convenient!). Reuse the forward value.
    //  Used inside softmax to turn arbitrary "logits" into positive numbers.
    // -------------------------------------------------------------------------
    func exp() -> Value {
        let e = Foundation.exp(self.data)
        let out = Value(e, children: [self], op: "exp")
        out._backward = { outGrad in
            // dL/d(self) += outGrad · e^a
            self.grad += e * outGrad
        }
        return out
    }

    // -------------------------------------------------------------------------
    //  Natural logarithm:  out = ln(a)   (requires a > 0)
    //  Local derivative:  d(ln(a))/da = 1/a
    //  Used inside cross-entropy loss (the negative log-likelihood).
    // -------------------------------------------------------------------------
    func log() -> Value {
        let out = Value(Foundation.log(self.data), children: [self], op: "log")
        out._backward = { outGrad in
            // dL/d(self) += outGrad · (1 / a)
            self.grad += (1.0 / self.data) * outGrad
        }
        return out
    }

    // =========================================================================
    //  MARK: - Derived operations (built from the primitives above)
    //
    //  We do NOT need new backward rules for these: each one is expressed in
    //  terms of operations that already know how to differentiate themselves,
    //  so the chain rule composes automatically. This demonstrates the whole
    //  point of an autograd engine — define a handful of primitives, get
    //  everything else for free.
    // =========================================================================

    /// Unary negation:  -a  ==  a * (-1)
    static prefix func - (a: Value) -> Value {
        return a * Value(-1.0)
    }

    /// Subtraction:  a - b  ==  a + (-b)
    static func - (a: Value, b: Value) -> Value {
        return a + (-b)
    }

    /// Division:  a / b  ==  a * b^(-1)
    static func / (a: Value, b: Value) -> Value {
        return a * b.pow(-1.0)
    }

    // =========================================================================
    //  MARK: - Scalar (Double) convenience overloads
    //
    //  These let us write natural expressions that mix Values and plain numbers,
    //  e.g. `2.0 * x + 1.0`, by automatically wrapping the Double in a Value.
    //  Without them every literal constant would need `Value(...)` by hand.
    // =========================================================================

    static func + (a: Value, b: Double) -> Value { a + Value(b) }
    static func + (a: Double, b: Value) -> Value { Value(a) + b }
    static func - (a: Value, b: Double) -> Value { a - Value(b) }
    static func - (a: Double, b: Value) -> Value { Value(a) - b }
    static func * (a: Value, b: Double) -> Value { a * Value(b) }
    static func * (a: Double, b: Value) -> Value { Value(a) * b }
    static func / (a: Value, b: Double) -> Value { a / Value(b) }
    static func / (a: Double, b: Value) -> Value { Value(a) / b }

    // =========================================================================
    //  MARK: - The backward pass
    // =========================================================================

    /// Compute the gradient of THIS node (treated as the final scalar output,
    /// the "loss") with respect to every node in its computation graph. After
    /// this call returns, each node's `.grad` holds dL/d(that node).
    ///
    /// PRECONDITION: all `.grad` values in the graph are 0 before the call.
    ///   * Freshly built intermediate nodes already satisfy this (they start at
    ///     0 in `init`).
    ///   * Long-lived parameters that survive across training steps must be
    ///     zeroed by the caller first (otherwise gradients from consecutive
    ///     steps would pile up). The training loops do exactly that.
    ///
    /// There are two phases:
    ///   1. Topological sort — order the nodes so that every node comes AFTER
    ///      all of its children. Processing the reverse of this order guarantees
    ///      that when we handle a node, every parent that uses it has already
    ///      contributed its gradient, so the node's `.grad` is final/complete.
    ///   2. Propagation — seed the output's gradient to 1 (dL/dL = 1) and call
    ///      each node's recorded backward rule in reverse-topological order.
    func backward() {
        // --- Phase 1: build a topological ordering of the graph. ------------
        //
        // We use an ITERATIVE depth-first post-order traversal rather than a
        // recursive one. Why iterative? The graphs we build can be very deep —
        // for example, summing the loss over thousands of training examples
        // creates a long chain of additions. A recursive traversal would
        // recurse once per level and could overflow the call stack on large
        // inputs. An explicit stack lives on the heap and has no such limit.
        //
        // Each entry on the work stack is a node plus an index tracking how many
        // of its children we have descended into so far. We only emit (append to
        // `topo`) a node once all of its children have been emitted — that is
        // the defining property of post-order, and it yields children-before-
        // parents ordering.
        var topo: [Value] = []
        var visited = Set<ObjectIdentifier>()       // identity-based "seen" set
        var stack: [(node: Value, nextChild: Int)] = []

        visited.insert(ObjectIdentifier(self))
        stack.append((self, 0))

        while let top = stack.last {
            if top.nextChild < top.node.children.count {
                // Descend into the next not-yet-visited child.
                stack[stack.count - 1].nextChild += 1
                let child = top.node.children[top.nextChild]
                if !visited.contains(ObjectIdentifier(child)) {
                    visited.insert(ObjectIdentifier(child))
                    stack.append((child, 0))
                }
            } else {
                // All children handled → this node is finished (post-order).
                topo.append(top.node)
                stack.removeLast()
            }
        }

        // --- Phase 2: propagate gradients from the output backward. ---------
        //
        // Seed: the derivative of the output with respect to itself is 1.
        self.grad = 1.0

        // Walk nodes parents-before-children (the reverse of topological order).
        // By the time we reach a node, every parent that consumes it has already
        // run its backward rule and added its share into this node's `.grad`,
        // so `node.grad` now equals the complete dL/d(node). We pass that value
        // into the node's rule, which distributes it to the node's children.
        for node in topo.reversed() {
            node._backward(node.grad)
        }
    }
}

// =============================================================================
//  MARK: - Debug printing
// =============================================================================

extension Value: CustomStringConvertible {
    /// A compact textual form like `Value(data: 4.0, grad: 1.0)` — handy when
    /// inspecting small graphs by hand.
    var description: String {
        let opPart = op.isEmpty ? "" : ", op: \(op)"
        return "Value(data: \(data), grad: \(grad)\(opPart))"
    }
}
