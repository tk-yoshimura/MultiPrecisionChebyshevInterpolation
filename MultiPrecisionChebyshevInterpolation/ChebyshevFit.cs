using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    internal sealed class ChebyshevFit<TPrecision> where TPrecision : struct, IConstant {
        private readonly Domain domain;

        private ChebyshevFit(Domain domain, ChebyshevBasis<TPrecision>[] numerators, ChebyshevBasis<TPrecision>? denominator,
                             Vector<TPrecision>[] componentParameters, Vector<TPrecision>? denominatorParameters) {
            this.domain = domain;
            Numerators = numerators;
            Denominator = denominator;
            ComponentParameters = componentParameters;
            DenominatorParameters = denominatorParameters;
        }

        internal ChebyshevBasis<TPrecision>[] Numerators { get; }
        internal ChebyshevBasis<TPrecision> Numerator => Numerators[0];
        internal ChebyshevBasis<TPrecision>? Denominator { get; }
        internal Vector<TPrecision>[] ComponentParameters { get; }
        internal Vector<TPrecision> NumeratorParameters => ComponentParameters[0];
        internal Vector<TPrecision>? DenominatorParameters { get; }
        internal Vector<TPrecision> LowerBounds => domain.LowerBounds.Copy();
        internal Vector<TPrecision> UpperBounds => domain.UpperBounds.Copy();

        internal static Matrix<TPrecision> FromColumns(Vector<TPrecision>[] xs, Vector<TPrecision> ys) {
            ArgumentNullException.ThrowIfNull(ys);
            return FromColumns(xs, ys.Dim);
        }

        private static Matrix<TPrecision> FromColumns(Vector<TPrecision>[] xs, int responseRows) {
            ArgumentNullException.ThrowIfNull(xs);
            if (xs.Length == 0 || responseRows == 0 || xs.Any(axis => axis is null || axis.Dim != responseRows)) {
                throw new ArgumentException("Expected at least one variable and one value per response in each variable.", nameof(xs));
            }
            return Matrix<TPrecision>.HConcat(xs);
        }

        internal MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) {
            Evaluator evaluator = PreparePoint(xs);
            return evaluator.Predict(0);
        }

        internal Vector<TPrecision> PredictVector(Vector<TPrecision> xs) {
            Evaluator evaluator = PreparePoint(xs);
            Vector<TPrecision> prediction = Vector<TPrecision>.Zero(Numerators.Length);
            for (int component = 0; component < prediction.Dim; component++) {
                prediction[component] = evaluator.Predict(component);
            }
            return prediction;
        }

        private Evaluator PreparePoint(Vector<TPrecision> xs) {
            ArgumentNullException.ThrowIfNull(xs);
            if (xs.Dim != domain.Dimensions) {
                throw new ArgumentException("Expected one value per input variable.", nameof(xs));
            }

            Evaluator evaluator = new(this);
            for (int axis = 0; axis < xs.Dim; axis++) {
                evaluator.Point[axis] = domain.Normalize(xs[axis], axis);
            }
            evaluator.SetPoint();
            return evaluator;
        }

        internal Vector<TPrecision> Predict(Matrix<TPrecision> xs) {
            ValidateInputs(xs);
            Evaluator evaluator = new(this);
            Vector<TPrecision> predictions = Vector<TPrecision>.Zero(xs.Rows);
            for (int row = 0; row < xs.Rows; row++) {
                domain.ReadPoint(xs, row, evaluator.Point);
                evaluator.SetPoint();
                predictions[row] = evaluator.Predict(0);
            }
            return predictions;
        }

        internal Matrix<TPrecision> PredictVectors(Matrix<TPrecision> xs) {
            ValidateInputs(xs);
            Evaluator evaluator = new(this);
            MultiPrecision<TPrecision>[,] predictions = new MultiPrecision<TPrecision>[xs.Rows, Numerators.Length];
            for (int row = 0; row < xs.Rows; row++) {
                domain.ReadPoint(xs, row, evaluator.Point);
                evaluator.SetPoint();
                for (int component = 0; component < Numerators.Length; component++) {
                    predictions[row, component] = evaluator.Predict(component);
                }
            }
            return new(predictions);
        }

        private void ValidateInputs(Matrix<TPrecision> xs) {
            ArgumentNullException.ThrowIfNull(xs);
            if (xs.Columns != domain.Dimensions) {
                throw new ArgumentException("Expected one column per input variable.", nameof(xs));
            }
        }

        private sealed class Evaluator(ChebyshevFit<TPrecision> model) {
            internal MultiPrecision<TPrecision>[] Point { get; } = new MultiPrecision<TPrecision>[model.domain.Dimensions];
            private readonly ChebyshevBasis<TPrecision>.Evaluator[] numerators = Array.ConvertAll(model.Numerators, basis => basis.CreateEvaluator());
            private readonly ChebyshevBasis<TPrecision>.Evaluator? denominator = model.Denominator?.CreateEvaluator();
            private MultiPrecision<TPrecision> divisor = MultiPrecision<TPrecision>.One;

            internal void SetPoint() {
                if (denominator is not null) {
                    denominator.SetPoint(Point);
                    divisor = denominator.Evaluate(model.DenominatorParameters!);
                }
            }

            internal MultiPrecision<TPrecision> Predict(int component) {
                ChebyshevBasis<TPrecision>.Evaluator numerator = numerators[component];
                numerator.SetPoint(Point);
                MultiPrecision<TPrecision> value = numerator.Evaluate(model.ComponentParameters[component]);
                return denominator is null ? value : value / divisor;
            }
        }

        internal sealed class Training {
            private readonly Matrix<TPrecision> xs;
            private readonly Vector<TPrecision>[] ys;
            private readonly (int Row, MultiPrecision<TPrecision> Weight)[] active;
            private readonly Domain domain;

            internal Training(Matrix<TPrecision> xs, Vector<TPrecision> ys, Vector<TPrecision>? weights)
                : this(xs, SingleResponse(ys), weights) { }

            internal Training(Matrix<TPrecision> xs, Matrix<TPrecision> ys, Vector<TPrecision>? weights)
                : this(xs, ResponseColumns(ys), weights) { }

            internal Training(Vector<TPrecision>[] xs, Vector<TPrecision>[] ys, Vector<TPrecision>? weights)
                : this(FromColumns(xs, ResponseRowCount(ys)), ys, weights) { }

            private static Vector<TPrecision>[] SingleResponse(Vector<TPrecision> ys) {
                ArgumentNullException.ThrowIfNull(ys);
                return [ys];
            }

            private static Vector<TPrecision>[] ResponseColumns(Matrix<TPrecision> ys) {
                ArgumentNullException.ThrowIfNull(ys);
                return ys.Verticals;
            }

            private static int ResponseRowCount(Vector<TPrecision>[] ys) {
                ArgumentNullException.ThrowIfNull(ys);
                if (ys.Length == 0 || ys[0] is null) {
                    throw new ArgumentException("Expected at least one response component.", nameof(ys));
                }
                return ys[0].Dim;
            }

            private Training(Matrix<TPrecision> xs, Vector<TPrecision>[] ys, Vector<TPrecision>? weights) {
                ArgumentNullException.ThrowIfNull(xs);
                if (xs.Rows == 0 || xs.Columns == 0) {
                    throw new ArgumentException("Expected a nonempty design with one response per observation.", nameof(xs));
                }
                if (xs.Rows != ResponseRowCount(ys) || ys.Any(component => component is null || component.Dim != xs.Rows)) {
                    throw new ArgumentException("Expected one response per observation in each component.", nameof(ys));
                }
                if (weights is not null && weights.Dim != xs.Rows) {
                    throw new ArgumentException("Expected one weight per observation.", nameof(weights));
                }

                this.xs = xs;
                this.ys = ys;
                Vector<TPrecision> lower = Vector<TPrecision>.Fill(xs.Columns, MultiPrecision<TPrecision>.PositiveInfinity);
                Vector<TPrecision> upper = Vector<TPrecision>.Fill(xs.Columns, MultiPrecision<TPrecision>.NegativeInfinity);
                List<(int Row, MultiPrecision<TPrecision> Weight)> observations = [];
                for (int row = 0; row < xs.Rows; row++) {
                    MultiPrecision<TPrecision> weight = weights is null ? MultiPrecision<TPrecision>.One : weights[row];
                    if (!IsFinite(weight) || weight < 0) {
                        throw new ArgumentException("Weights must be finite and nonnegative.", nameof(weights));
                    }
                    if (MultiPrecision<TPrecision>.IsZero(weight)) {
                        continue;
                    }
                    foreach (Vector<TPrecision> component in ys) {
                        if (!IsFinite(component[row])) {
                            throw new ArgumentException("Responses with positive weights must be finite.", nameof(ys));
                        }
                    }
                    for (int axis = 0; axis < xs.Columns; axis++) {
                        MultiPrecision<TPrecision> value = xs[row, axis];
                        if (!IsFinite(value)) {
                            throw new ArgumentException("Coordinates with positive weights must be finite.", nameof(xs));
                        }
                        lower[axis] = MultiPrecision<TPrecision>.Min(lower[axis], value);
                        upper[axis] = MultiPrecision<TPrecision>.Max(upper[axis], value);
                    }
                    observations.Add((row, weight));
                }
                if (observations.Count == 0) {
                    throw new ArgumentException("At least one observation must have positive weight.", nameof(weights));
                }
                active = [.. observations];
                domain = new(lower, upper);
            }

            internal int Dimensions => xs.Columns;
            internal int ObservationCount => active.Length;
            internal int OutputCount => ys.Length;

            internal ChebyshevFit<TPrecision> Fit(ChebyshevBasis<TPrecision> numerator, ChebyshevBasis<TPrecision>? denominator,
                                                  MultiPrecision<TPrecision>? intercept) =>
                Fit([numerator], denominator, [intercept], nameof(intercept));

            internal ChebyshevFit<TPrecision> Fit(ChebyshevBasis<TPrecision>[] numerators, ChebyshevBasis<TPrecision>? denominator,
                                                  IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts, string interceptParameter) {
                int[] fixedIndices = new int[OutputCount];
                int[] offsets = new int[OutputCount + 1];
                int denominatorCount = (denominator?.Count ?? 1) - 1;
                Vector<TPrecision>[] p = new Vector<TPrecision>[OutputCount];
                for (int component = 0; component < OutputCount; component++) {
                    ChebyshevBasis<TPrecision> numerator = numerators[component];
                    MultiPrecision<TPrecision>? intercept = intercepts?[component];
                    if (intercept is not null && (!IsFinite(intercept) || (numerator.ConstantIndex < 0 && intercept != 0))) {
                        throw new ArgumentException("A fixed constant must be finite and requires a constant term when nonzero.", interceptParameter);
                    }
                    int fixedIndex = intercept is null ? -1 : numerator.ConstantIndex;
                    int count = numerator.Count - (fixedIndex >= 0 ? 1 : 0);
                    if (count > ObservationCount || (long)offsets[component] + count > Array.MaxLength) {
                        throw new ArgumentException("The requested numerator terms require more coefficients than observations with positive weight.");
                    }
                    offsets[component + 1] = offsets[component] + count;
                    fixedIndices[component] = fixedIndex;
                    p[component] = Vector<TPrecision>.Zero(numerator.Count);
                    if (fixedIndex >= 0) {
                        p[component][fixedIndex] = intercept!;
                    }
                }

                int numeratorCount = offsets[^1];
                long equationCount = (long)ObservationCount * OutputCount;
                long parameterCount = (long)numeratorCount + denominatorCount;
                if (parameterCount > equationCount) {
                    throw new ArgumentException("The requested terms require more coefficients than equations from observations with positive weight.");
                }
                Vector<TPrecision>? q = denominator is null ? null : Vector<TPrecision>.Zero(denominator.Count);
                if (q is not null) {
                    q[0] = MultiPrecision<TPrecision>.One;
                }
                if (parameterCount == 0) {
                    return new(domain, numerators, denominator, p, q);
                }
                if (equationCount > Array.MaxLength) {
                    throw new ArgumentException("The number of equations exceeds the supported array length.");
                }

                MultiPrecision<TPrecision> rootWeight = MultiPrecision<TPrecision>.Sqrt(active.Max(sample => sample.Weight)!);
                // One response scale across components preserves their relative weights in the joint fit.
                long responseExponent = long.MinValue;
                for (int component = 0; component < OutputCount; component++) {
                    responseExponent = Math.Max(responseExponent, intercepts?[component]?.Exponent ?? long.MinValue);
                    responseExponent = Math.Max(responseExponent, active.Max(sample => ys[component][sample.Row].Exponent));
                }
                MultiPrecision<TPrecision>[] constants = new MultiPrecision<TPrecision>[OutputCount];
                for (int component = 0; component < OutputCount; component++) {
                    constants[component] = MultiPrecision<TPrecision>.Ldexp(
                        intercepts?[component] ?? MultiPrecision<TPrecision>.Zero, -responseExponent);
                }

                MultiPrecision<TPrecision>[] point = new MultiPrecision<TPrecision>[Dimensions];
                MultiPrecision<TPrecision>[][] columns = new MultiPrecision<TPrecision>[(int)parameterCount][];
                for (int column = 0; column < columns.Length; column++) {
                    columns[column] = new MultiPrecision<TPrecision>[(int)equationCount];
                    if (OutputCount > 1 && column < numeratorCount) {
                        Array.Fill(columns[column], MultiPrecision<TPrecision>.Zero);
                    }
                }
                MultiPrecision<TPrecision>[] target = new MultiPrecision<TPrecision>[(int)equationCount];
                ChebyshevBasis<TPrecision>.Evaluator[] pBases = Array.ConvertAll(numerators, numerator => numerator.CreateEvaluator());
                ChebyshevBasis<TPrecision>.Evaluator? qBasis = denominatorCount > 0 ? denominator!.CreateEvaluator() : null;
                MultiPrecision<TPrecision>[] qValues = new MultiPrecision<TPrecision>[denominatorCount];
                for (int i = 0; i < active.Length; i++) {
                    (int row, MultiPrecision<TPrecision> weight) = active[i];
                    domain.ReadPoint(xs, row, point);
                    MultiPrecision<TPrecision> scale = MultiPrecision<TPrecision>.Sqrt(weight) / rootWeight;
                    if (qBasis is not null) {
                        qBasis.SetPoint(point);
                        for (int term = 0; term < denominatorCount; term++) {
                            qValues[term] = qBasis[term + 1];
                        }
                    }
                    for (int component = 0; component < OutputCount; component++) {
                        int equation = i * OutputCount + component;
                        MultiPrecision<TPrecision> response = MultiPrecision<TPrecision>.Ldexp(ys[component][row], -responseExponent);
                        target[equation] = scale * (response - constants[component]);
                        ChebyshevBasis<TPrecision>.Evaluator pBasis = pBases[component];
                        pBasis.SetPoint(point);
                        for (int term = 0, column = offsets[component]; term < numerators[component].Count; term++) {
                            if (term != fixedIndices[component]) {
                                columns[column++][equation] = scale * pBasis[term];
                            }
                        }
                        // P_j - y_j(Q - 1) = y_j. Every component contributes to the same denominator columns.
                        MultiPrecision<TPrecision> negativeResponse = -scale * response;
                        for (int term = 0; term < denominatorCount; term++) {
                            columns[numeratorCount + term][equation] = negativeResponse * qValues[term];
                        }
                    }
                }

                Vector<TPrecision> fitted = LeastSquares<TPrecision>.Solve(columns, target);
                for (int component = 0; component < OutputCount; component++) {
                    for (int term = 0, column = offsets[component]; term < numerators[component].Count; term++) {
                        if (term != fixedIndices[component]) {
                            p[component][term] = MultiPrecision<TPrecision>.Ldexp(fitted[column++], responseExponent);
                        }
                    }
                }
                for (int term = 1; term <= denominatorCount; term++) {
                    q![term] = fitted[numeratorCount + term - 1];
                }
                if (p.Any(parameters => !Vector<TPrecision>.IsFinite(parameters)) || (q is not null && !Vector<TPrecision>.IsFinite(q))) {
                    throw new ArithmeticException("The fitted coefficients exceed the representable range.");
                }
                return new(domain, numerators, denominator, p, q);
            }
        }

        private static bool IsFinite(MultiPrecision<TPrecision>? value) => value is not null && MultiPrecision<TPrecision>.IsFinite(value);

        private sealed class Domain {
            private readonly long[] exponents;
            private readonly MultiPrecision<TPrecision>[] origins;
            private readonly MultiPrecision<TPrecision>[] widths;
            private readonly bool[] centered;

            internal Domain(Vector<TPrecision> lower, Vector<TPrecision> upper) {
                LowerBounds = lower;
                UpperBounds = upper;
                exponents = new long[lower.Dim];
                origins = new MultiPrecision<TPrecision>[lower.Dim];
                widths = new MultiPrecision<TPrecision>[lower.Dim];
                centered = new bool[lower.Dim];
                for (int axis = 0; axis < widths.Length; axis++) {
                    long exponent = Math.Max(lower[axis].Exponent, upper[axis].Exponent);
                    exponents[axis] = exponent;
                    MultiPrecision<TPrecision> a = MultiPrecision<TPrecision>.Ldexp(lower[axis], -exponent);
                    MultiPrecision<TPrecision> b = MultiPrecision<TPrecision>.Ldexp(upper[axis], -exponent);
                    // For intervals spanning zero, subtract the midpoint directly to retain small coordinates.
                    centered[axis] = a < 0 && b > 0;
                    origins[axis] = centered[axis] ? MultiPrecision<TPrecision>.Ldexp(a + b, -1) : a;
                    widths[axis] = centered[axis] ? MultiPrecision<TPrecision>.Ldexp(b - a, -1) : b - a;
                }
            }

            internal Vector<TPrecision> LowerBounds { get; }
            internal Vector<TPrecision> UpperBounds { get; }
            internal int Dimensions => widths.Length;

            internal MultiPrecision<TPrecision> Normalize(MultiPrecision<TPrecision> value, int axis) {
                if (!IsFinite(value)) {
                    throw new ArgumentException("Expected finite input coordinates.", "xs");
                }
                MultiPrecision<TPrecision> width = widths[axis];
                if (MultiPrecision<TPrecision>.IsZero(width)) {
                    return MultiPrecision<TPrecision>.Zero;
                }
                if (value == LowerBounds[axis]) {
                    return -MultiPrecision<TPrecision>.One;
                }
                if (value == UpperBounds[axis]) {
                    return MultiPrecision<TPrecision>.One;
                }
                MultiPrecision<TPrecision> displacement = MultiPrecision<TPrecision>.Ldexp(value, -exponents[axis]) - origins[axis];
                MultiPrecision<TPrecision> ratio = displacement / width;
                return centered[axis] ? ratio : 2 * ratio - 1;
            }

            internal void ReadPoint(Matrix<TPrecision> xs, int row, MultiPrecision<TPrecision>[] point) {
                for (int axis = 0; axis < point.Length; axis++) {
                    point[axis] = Normalize(xs[row, axis], axis);
                }
            }
        }
    }
}
