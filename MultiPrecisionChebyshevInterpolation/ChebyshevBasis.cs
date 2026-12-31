using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    internal sealed class ChebyshevBasis<TPrecision> where TPrecision : struct, IConstant {
        private readonly int[][] degrees;
        private readonly (int Axis, int Index)[][] factors;
        private readonly int[][] axisDegrees;

        private ChebyshevBasis(int dimensions, int[][] degrees) {
            this.degrees = degrees;
            factors = new (int Axis, int Index)[degrees.Length][];
            axisDegrees = new int[dimensions][];
            for (int axis = 0; axis < dimensions; axis++) {
                int variable = axis;
                axisDegrees[axis] = [.. degrees.Select(row => row[variable]).Where(degree => degree > 0).Distinct().Order()];
            }
            for (int term = 0; term < degrees.Length; term++) {
                List<(int Axis, int Index)> termFactors = [];
                for (int axis = 0; axis < dimensions; axis++) {
                    int degree = degrees[term][axis];
                    if (degree > 0) {
                        termFactors.Add((axis, Array.BinarySearch(axisDegrees[axis], degree)));
                    }
                }
                factors[term] = [.. termFactors];
                if (termFactors.Count == 0) {
                    ConstantIndex = term;
                }
                MaxDegree = Math.Max(MaxDegree, degrees[term].Sum());
            }
        }

        internal int Count => degrees.Length;
        internal int ConstantIndex { get; } = -1;
        internal int MaxDegree { get; }

        internal static IEqualityComparer<int[]> DegreeComparer { get; } = EqualityComparer<int[]>.Create(
            (left, right) => left.AsSpan().SequenceEqual(right),
            row => {
                HashCode hash = new();
                foreach (int degree in row) {
                    hash.Add(degree);
                }
                return hash.ToHashCode();
            });

        internal static ChebyshevBasis<TPrecision> FromTotalDegree(int dimensions, int maxDegree, long maxTerms, string parameterName) {
            ArgumentOutOfRangeException.ThrowIfNegative(maxDegree, parameterName);
            maxTerms = Math.Min(maxTerms, Array.MaxLength);
            int factors = Math.Min(dimensions, maxDegree);
            long offset = Math.Max(dimensions, maxDegree), count = 1;
            for (int i = 1; i <= factors && count <= maxTerms; i++) {
                count = count * (offset + i) / i;
            }
            if (count > maxTerms) {
                throw new ArgumentException("The requested degree requires more coefficients than observations.", parameterName);
            }

            int[][] degrees = new int[(int)count][];
            int term = 0;
            for (int total = 0; total <= maxDegree; total++) {
                int[] row = new int[dimensions];
                row[0] = total;
                while (true) {
                    degrees[term++] = (int[])row.Clone();
                    int axis = dimensions - 2;
                    while (axis >= 0 && row[axis] == 0) {
                        axis--;
                    }
                    if (axis < 0) {
                        break;
                    }
                    int remainder = row[^1] + 1;
                    row[^1] = 0;
                    row[axis]--;
                    row[axis + 1] = remainder;
                }
            }
            return new(dimensions, degrees);
        }

        internal static ChebyshevBasis<TPrecision> FromDegrees(
            int dimensions, IReadOnlyList<IReadOnlyList<int>> degrees, string parameterName, bool implicitConstant = false) {
            ArgumentNullException.ThrowIfNull(degrees, parameterName);
            if (degrees.Count == 0 && !implicitConstant) {
                throw new ArgumentException("Expected at least one degree row.", parameterName);
            }

            int offset = implicitConstant ? 1 : 0;
            int[][] terms = new int[checked(degrees.Count + offset)][];
            HashSet<int[]> seen = new(DegreeComparer);
            if (implicitConstant) {
                terms[0] = new int[dimensions];
            }
            for (int term = 0; term < degrees.Count; term++) {
                IReadOnlyList<int> row = degrees[term];
                if (row is null || row.Count != dimensions) {
                    throw new ArgumentException("Expected one degree per input variable in each term.", parameterName);
                }
                int[] copy = row.ToArray();
                if (copy.Any(degree => degree < 0) || copy.Sum(degree => (long)degree) > int.MaxValue) {
                    throw new ArgumentException("Degrees must be nonnegative and their sum must fit in Int32.", parameterName);
                }
                if (implicitConstant && copy.All(degree => degree == 0)) {
                    throw new ArgumentException("Omit the implicit denominator constant.", parameterName);
                }
                if (!seen.Add(copy)) {
                    throw new ArgumentException("Degree rows must be distinct.", parameterName);
                }
                terms[term + offset] = copy;
            }
            return new(dimensions, terms);
        }

        internal int[][] GetDegrees() => Array.ConvertAll(degrees, row => (int[])row.Clone());

        internal int[] DegreeRow(int term) => degrees[term];

        internal string[] GetTermNames(string[] variableNames) {
            ArgumentNullException.ThrowIfNull(variableNames);
            if (variableNames.Length != axisDegrees.Length || variableNames.Any(string.IsNullOrWhiteSpace)) {
                throw new ArgumentException("Expected one nonblank name per input variable.", nameof(variableNames));
            }
            return Array.ConvertAll(factors, term => term.Length == 0 ? "1" : string.Join(" * ",
                term.Select(factor => FormattableString.Invariant($"T{axisDegrees[factor.Axis][factor.Index]}({variableNames[factor.Axis]})"))));
        }

        internal Evaluator CreateEvaluator() => new(this);

        internal sealed class Evaluator(ChebyshevBasis<TPrecision> basis) {
            private readonly MultiPrecision<TPrecision>[][] axisValues = Array.ConvertAll(basis.axisDegrees,
                degrees => new MultiPrecision<TPrecision>[degrees.Length]);

            internal void SetPoint(MultiPrecision<TPrecision>[] coordinates) {
                for (int axis = 0; axis < axisValues.Length; axis++) {
                    MultiPrecision<TPrecision>[] values = axisValues[axis];
                    if (values.Length == 0) {
                        continue;
                    }
                    MultiPrecision<TPrecision> x = coordinates[axis], twiceX = 2 * x;
                    MultiPrecision<TPrecision> current = MultiPrecision<TPrecision>.One, next = x;
                    int degree = 0;
                    for (int index = 0; index < values.Length; index++) {
                        int requested = basis.axisDegrees[axis][index];
                        if (requested - degree > 16) {
                            (current, next) = EvaluatePair(x, requested);
                            degree = requested;
                        }
                        while (degree < requested) {
                            (current, next) = (next, twiceX * next - current);
                            degree++;
                        }
                        values[index] = current;
                    }
                }
            }

            internal MultiPrecision<TPrecision> this[int term] {
                get {
                    MultiPrecision<TPrecision> value = MultiPrecision<TPrecision>.One;
                    foreach ((int axis, int index) in basis.factors[term]) {
                        value *= axisValues[axis][index];
                    }
                    return value;
                }
            }

            internal MultiPrecision<TPrecision> Evaluate(Vector<TPrecision> parameters) {
                MultiPrecision<TPrecision> value = MultiPrecision<TPrecision>.Zero;
                for (int term = 0; term < basis.Count; term++) {
                    value += parameters[term] * this[term];
                }
                return value;
            }

            // Return (T_n, T_(n+1)) without walking every degree in a sparse basis.
            internal static (MultiPrecision<TPrecision>, MultiPrecision<TPrecision>) EvaluatePair(MultiPrecision<TPrecision> x, int degree) {
                if (degree == 0) {
                    return (MultiPrecision<TPrecision>.One, x);
                }
                (MultiPrecision<TPrecision> a, MultiPrecision<TPrecision> b) = EvaluatePair(x, degree / 2);
                MultiPrecision<TPrecision> odd = 2 * a * b - x;
                return (degree & 1) == 0 ? (2 * MultiPrecision<TPrecision>.Square(a) - 1, odd)
                                         : (odd, 2 * MultiPrecision<TPrecision>.Square(b) - 1);
            }
        }
    }
}
