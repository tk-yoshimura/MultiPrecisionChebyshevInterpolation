using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>One weighted equation with known numerator multipliers and coordinates on the Chebyshev domain.</summary>
    public readonly record struct LinearCombinationChebyshevObservation<TPrecision>(
        MultiPrecision<TPrecision>[] Coordinates, MultiPrecision<TPrecision>[] Multipliers,
        MultiPrecision<TPrecision> Target, MultiPrecision<TPrecision> Weight) where TPrecision : struct, IConstant;

    /// <summary>Fits several Chebyshev numerators with one shared Chebyshev denominator.</summary>
    /// <remarks>
    /// Each observation supplies its own linear combination of the numerators.
    /// The fit minimizes the weighted squared residual of
    /// sum_j multipliers[j] * P_j(coordinates) - target * Q(coordinates).
    /// Q has a fixed constant coefficient of one. The caller maps spatial coordinates to [-1, 1].
    /// </remarks>
    public sealed class LinearCombinationRationalChebyshevInterpolation<TPrecision> where TPrecision : struct, IConstant {
        private readonly ChebyshevBasis<TPrecision> basis;
        private readonly Vector<TPrecision>[] numerators;
        private readonly Vector<TPrecision> denominator;

        private LinearCombinationRationalChebyshevInterpolation(ChebyshevBasis<TPrecision> basis,
            Vector<TPrecision>[] numerators, Vector<TPrecision> denominator) {
            this.basis = basis;
            this.numerators = numerators;
            this.denominator = denominator;
        }

        /// <summary>Copies of the fitted numerator coefficients in the supplied numerator order.</summary>
        public Vector<TPrecision>[] NumeratorParameters => Array.ConvertAll(numerators, vector => vector.Copy());

        /// <summary>A copy of the denominator coefficients, beginning with the fixed constant one.</summary>
        public Vector<TPrecision> DenominatorParameters => denominator.Copy();

        /// <summary>Degree rows in coefficient order. Each coefficient vector uses its corresponding prefix.</summary>
        public int[][] Degrees => basis.GetDegrees();

        /// <summary>Fits observations in batches using multiprecision QR and reports cumulative positive-weight row counts.</summary>
        public static LinearCombinationRationalChebyshevInterpolation<TPrecision> Fit(
            IEnumerable<LinearCombinationChebyshevObservation<TPrecision>> observations, int dimensions,
            IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree, Action<long>? reportProgress = null) {
            PreparedSystem system = Prepare(observations, dimensions, numeratorMaxDegrees, denominatorMaxDegree, reportProgress, reusable: false);
            return Solve(system.Basis, system.NumeratorCounts, system.DenominatorCount, system.Columns, system.Target);
        }

        /// <summary>Fits degrees within the upper bounds of a reusable table of linear-combination observations.</summary>
        public static LinearCombinationRationalChebyshevInterpolation<TPrecision> Fit(
            LinearCombinationChebyshevSumTable<TPrecision> sumTable, IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree) {
            ArgumentNullException.ThrowIfNull(sumTable);
            ValidateDegrees(numeratorMaxDegrees, denominatorMaxDegree);
            PreparedSystem system = sumTable.System;
            int maxDegree = Math.Max(numeratorMaxDegrees.Max(), denominatorMaxDegree);
            if (numeratorMaxDegrees.Count != system.NumeratorCounts.Length || maxDegree > system.Basis.MaxDegree) {
                throw new ArgumentException("Expected the table's numerator count and degrees within its upper bounds.", nameof(numeratorMaxDegrees));
            }

            int[] counts = Array.ConvertAll(numeratorMaxDegrees.ToArray(), system.CountTerms);
            int denominatorCount = system.CountTerms(denominatorMaxDegree);
            if (denominatorCount > system.DenominatorCount) {
                throw new ArgumentOutOfRangeException(nameof(denominatorMaxDegree), "The degree exceeds the table's denominator degree.");
            }
            int columnCount = checked(counts.Sum() + denominatorCount - 1);
            if (system.ObservationCount < columnCount) {
                throw new ArgumentException("The fit requires at least as many positive-weight equations as free coefficients.", nameof(sumTable));
            }

            var columns = new MultiPrecision<TPrecision>[columnCount][];
            int source = 0, destination = 0;
            for (int component = 0; component < counts.Length; component++) {
                if (counts[component] > system.NumeratorCounts[component]) {
                    throw new ArgumentOutOfRangeException(nameof(numeratorMaxDegrees), "A degree exceeds the corresponding table numerator degree.");
                }
                for (int term = 0; term < counts[component]; term++) {
                    columns[destination++] = (MultiPrecision<TPrecision>[])system.Columns[source + term].Clone();
                }
                source += system.NumeratorCounts[component];
            }
            for (int term = 1; term < denominatorCount; term++) {
                columns[destination++] = (MultiPrecision<TPrecision>[])system.Columns[source++].Clone();
            }

            ChebyshevBasis<TPrecision> basis = maxDegree == system.Basis.MaxDegree ? system.Basis
                : ChebyshevBasis<TPrecision>.FromTotalDegree(sumTable.FeatureCount, maxDegree, Array.MaxLength, nameof(numeratorMaxDegrees));
            return Solve(basis, counts, denominatorCount, columns, (MultiPrecision<TPrecision>[])system.Target.Clone());
        }

        internal static PreparedSystem Prepare(IEnumerable<LinearCombinationChebyshevObservation<TPrecision>> observations,
            int dimensions, IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree, Action<long>? reportProgress, bool reusable) {
            ArgumentNullException.ThrowIfNull(observations);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
            ValidateDegrees(numeratorMaxDegrees, denominatorMaxDegree);

            int maxDegree = Math.Max(numeratorMaxDegrees.Max(), denominatorMaxDegree);
            var basis = ChebyshevBasis<TPrecision>.FromTotalDegree(dimensions, maxDegree, Array.MaxLength, nameof(numeratorMaxDegrees));
            int[] degrees = Array.ConvertAll(basis.GetDegrees(), row => row.Sum());
            int[] counts = [.. numeratorMaxDegrees.Select(CountTerms)];
            int numeratorCount = counts.Sum(), denominatorCount = CountTerms(denominatorMaxDegree);
            int columnCount = checked(numeratorCount + denominatorCount - 1);
            int batchLength = checked(columnCount + 512);
            var columns = new MultiPrecision<TPrecision>[columnCount][];
            for (int column = 0; column < columnCount; column++) {
                columns[column] = new MultiPrecision<TPrecision>[batchLength];
            }
            var target = new MultiPrecision<TPrecision>[batchLength];
            var features = new MultiPrecision<TPrecision>[basis.Count];
            var evaluator = basis.CreateEvaluator();
            long processed = 0, reported = 0;
            int rows = 0;
            foreach (var observation in observations) {
                if (!IsFinite(observation.Weight) || observation.Weight < 0) {
                    throw new ArgumentException("Observation weights must be finite and nonnegative.", nameof(observations));
                }
                if (observation.Weight == 0) {
                    continue;
                }
                if (observation.Coordinates?.Length != dimensions || observation.Coordinates.Any(value => !IsFinite(value) || value < -1 || value > 1)
                    || observation.Multipliers?.Length != counts.Length || observation.Multipliers.Any(value => !IsFinite(value))
                    || !IsFinite(observation.Target)) {
                    throw new ArgumentException("Expected normalized coordinates, finite multipliers and a finite target.", nameof(observations));
                }

                evaluator.SetPoint(observation.Coordinates);
                for (int term = 0; term < features.Length; term++) {
                    features[term] = evaluator[term];
                }
                MultiPrecision<TPrecision> weight = MultiPrecision<TPrecision>.Sqrt(observation.Weight);
                MultiPrecision<TPrecision> response = weight * observation.Target;
                int at = 0;
                for (int component = 0; component < counts.Length; component++) {
                    MultiPrecision<TPrecision> scale = weight * observation.Multipliers[component];
                    for (int term = 0; term < counts[component]; term++) {
                        columns[at++][rows] = scale == 0 ? MultiPrecision<TPrecision>.Zero : scale * features[term];
                    }
                }
                for (int term = 1; term < denominatorCount; term++) {
                    columns[at++][rows] = -response * features[term];
                }
                target[rows++] = response;
                processed++;

                if (rows == batchLength) {
                    LeastSquares<TPrecision>.Compress(columns, target);
                    rows = columnCount;
                    reported = processed;
                    reportProgress?.Invoke(reported);
                }
            }
            if (processed == 0) {
                throw new ArgumentException("Expected at least one positive-weight equation.", nameof(observations));
            }
            if (!reusable && processed < columnCount) {
                throw new ArgumentException("The fit requires at least as many positive-weight equations as free coefficients.", nameof(observations));
            }
            if (reported != processed) {
                reportProgress?.Invoke(processed);
            }

            Array.Resize(ref target, rows);
            for (int column = 0; column < columnCount; column++) {
                Array.Resize(ref columns[column], rows);
            }
            if (reusable && rows > columnCount) {
                // The discarded rows are orthogonal to every column in the table, including any subset used by a fit.
                LeastSquares<TPrecision>.Compress(columns, target);
                Array.Resize(ref target, columnCount);
                for (int column = 0; column < columnCount; column++) {
                    Array.Resize(ref columns[column], columnCount);
                }
            }
            return new(basis, degrees, counts, denominatorCount, columns, target, processed);

            int CountTerms(int degree) => Array.FindLastIndex(degrees, value => value <= degree) + 1;
        }

        internal sealed record PreparedSystem(ChebyshevBasis<TPrecision> Basis, int[] TermDegrees, int[] NumeratorCounts,
            int DenominatorCount, MultiPrecision<TPrecision>[][] Columns, MultiPrecision<TPrecision>[] Target, long ObservationCount) {
            internal int CountTerms(int degree) => Array.FindLastIndex(TermDegrees, value => value <= degree) + 1;
        }

        private static void ValidateDegrees(IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree) {
            ArgumentNullException.ThrowIfNull(numeratorMaxDegrees);
            ArgumentOutOfRangeException.ThrowIfNegative(denominatorMaxDegree);
            if (numeratorMaxDegrees.Count == 0 || numeratorMaxDegrees.Any(degree => degree < 0)) {
                throw new ArgumentException("Expected at least one nonnegative numerator degree.", nameof(numeratorMaxDegrees));
            }
        }

        private static LinearCombinationRationalChebyshevInterpolation<TPrecision> Solve(ChebyshevBasis<TPrecision> basis,
            int[] counts, int denominatorCount, MultiPrecision<TPrecision>[][] columns, MultiPrecision<TPrecision>[] target) {
            Vector<TPrecision> parameters = LeastSquares<TPrecision>.Solve(columns, target);
            if (!Vector<TPrecision>.IsFinite(parameters)) {
                throw new ArithmeticException("The fitted coefficients exceed the representable range.");
            }
            var p = new Vector<TPrecision>[counts.Length];
            int offset = 0;
            for (int component = 0; component < p.Length; component++) {
                p[component] = parameters[offset..(offset + counts[component])];
                offset += counts[component];
            }
            var q = Vector<TPrecision>.Zero(denominatorCount);
            q[0] = MultiPrecision<TPrecision>.One;
            for (int term = 1; term < denominatorCount; term++) {
                q[term] = parameters[offset++];
            }
            return new(basis, p, q);
        }

        /// <summary>Creates an evaluator to reuse basis storage when evaluating multiple points.</summary>
        public Evaluator CreateEvaluator() => new(this);

        private static bool IsFinite(MultiPrecision<TPrecision>? value) =>
            value is not null && MultiPrecision<TPrecision>.IsFinite(value);

        /// <summary>Evaluates the shared denominator and individual numerator polynomials at the current point.</summary>
        public sealed class Evaluator {
            private readonly LinearCombinationRationalChebyshevInterpolation<TPrecision> model;
            private readonly ChebyshevBasis<TPrecision>.Evaluator basisEvaluator;
            private readonly MultiPrecision<TPrecision>[] features;
            private readonly MultiPrecision<TPrecision>[] coordinates;

            internal Evaluator(LinearCombinationRationalChebyshevInterpolation<TPrecision> model) {
                this.model = model;
                basisEvaluator = model.basis.CreateEvaluator();
                features = new MultiPrecision<TPrecision>[model.basis.Count];
                coordinates = new MultiPrecision<TPrecision>[model.basis.GetDegrees()[0].Length];
            }

            /// <summary>Sets finite coordinates in the Chebyshev basis.</summary>
            public void SetPoint(ReadOnlySpan<MultiPrecision<TPrecision>> point) {
                if (point.Length != coordinates.Length) {
                    throw new ArgumentException("Expected one normalized value per coordinate.", nameof(point));
                }
                for (int axis = 0; axis < point.Length; axis++) {
                    if (!IsFinite(point[axis])) {
                        throw new ArgumentException("Coordinates must be finite.", nameof(point));
                    }
                }
                point.CopyTo(coordinates);
                basisEvaluator.SetPoint(coordinates);
                for (int term = 0; term < features.Length; term++) {
                    features[term] = basisEvaluator[term];
                }
            }

            /// <summary>Evaluates one numerator polynomial at the current point.</summary>
            public MultiPrecision<TPrecision> EvaluateNumerator(int index) => Evaluate(model.numerators[index]);

            /// <summary>Evaluates the shared denominator polynomial at the current point.</summary>
            public MultiPrecision<TPrecision> EvaluateDenominator() => Evaluate(model.denominator);

            private MultiPrecision<TPrecision> Evaluate(Vector<TPrecision> parameters) {
                if (features[0] is null) {
                    throw new InvalidOperationException("Set the evaluation point before evaluating the model.");
                }
                MultiPrecision<TPrecision> value = MultiPrecision<TPrecision>.Zero;
                for (int term = 0; term < parameters.Dim; term++) {
                    value += parameters[term] * features[term];
                }
                return value;
            }
        }
    }
}
