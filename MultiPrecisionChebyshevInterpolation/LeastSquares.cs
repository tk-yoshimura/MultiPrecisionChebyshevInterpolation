using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    internal static class LeastSquares<TPrecision> where TPrecision : struct, IConstant {
        // Householder QR with column pivoting avoids squaring the condition number of the design.
        internal static Vector<TPrecision> Solve(MultiPrecision<TPrecision>[][] columns, MultiPrecision<TPrecision>[] target) {
            int count = columns.Length, rows = target.Length;
            int[] order = Enumerable.Range(0, count).ToArray();
            long[] exponents = new long[count];
            for (int column = 0; column < count; column++) {
                MultiPrecision<TPrecision>[] values = columns[column];
                long exponent = values.Max(value => value.Exponent);
                exponents[column] = exponent;
                for (int row = 0; row < rows; row++) {
                    values[row] = MultiPrecision<TPrecision>.Ldexp(values[row], -exponent);
                }
            }

            MultiPrecision<TPrecision> tolerance = MultiPrecision<TPrecision>.Ldexp(
                MultiPrecision<TPrecision>.Sqrt(rows), 8 - MultiPrecision<TPrecision>.Bits);
            for (int k = 0; k < count; k++) {
                int pivot = k;
                MultiPrecision<TPrecision> largest = SquareNorm(columns[k], k);
                for (int column = k + 1; column < count; column++) {
                    MultiPrecision<TPrecision> norm = SquareNorm(columns[column], k);
                    if (norm > largest) {
                        (pivot, largest) = (column, norm);
                    }
                }
                MultiPrecision<TPrecision> length = MultiPrecision<TPrecision>.Sqrt(largest);
                if (length <= tolerance || !MultiPrecision<TPrecision>.IsFinite(length)) {
                    throw new ArgumentException("The fitted terms are linearly dependent at the working precision.");
                }

                (columns[k], columns[pivot]) = (columns[pivot], columns[k]);
                (order[k], order[pivot]) = (order[pivot], order[k]);
                MultiPrecision<TPrecision>[] reflector = columns[k];
                MultiPrecision<TPrecision> diagonal = reflector[k] >= 0 ? -length : length;
                reflector[k] -= diagonal;
                MultiPrecision<TPrecision> factor = 2 / SquareNorm(reflector, k);
                for (int column = k + 1; column < count; column++) {
                    Reflect(columns[column], reflector, factor, k);
                }
                Reflect(target, reflector, factor, k);
                reflector[k] = diagonal;
            }

            MultiPrecision<TPrecision>[] solution = new MultiPrecision<TPrecision>[count];
            for (int row = count - 1; row >= 0; row--) {
                MultiPrecision<TPrecision> value = target[row];
                for (int column = row + 1; column < count; column++) {
                    value -= columns[column][row] * solution[column];
                }
                solution[row] = value / columns[row][row];
            }
            Vector<TPrecision> parameters = Vector<TPrecision>.Zero(count);
            for (int column = 0; column < count; column++) {
                int index = order[column];
                parameters[index] = MultiPrecision<TPrecision>.Ldexp(solution[column], -exponents[index]);
            }
            return parameters;
        }

        // Keep the triangular part of an unpivoted QR before appending the next batch.
        // The discarded rows have zero design coefficients, so their transformed
        // targets add only a constant to the least-squares objective.
        internal static void Compress(MultiPrecision<TPrecision>[][] columns, MultiPrecision<TPrecision>[] target) {
            for (int k = 0; k < columns.Length; k++) {
                MultiPrecision<TPrecision>[] reflector = columns[k];
                MultiPrecision<TPrecision> length = MultiPrecision<TPrecision>.Sqrt(SquareNorm(reflector, k));
                if (length == 0) {
                    continue;
                }

                MultiPrecision<TPrecision> diagonal = reflector[k] >= 0 ? -length : length;
                reflector[k] -= diagonal;
                MultiPrecision<TPrecision> factor = 2 / SquareNorm(reflector, k);
                for (int column = k + 1; column < columns.Length; column++) {
                    Reflect(columns[column], reflector, factor, k);
                }
                Reflect(target, reflector, factor, k);
                reflector[k] = diagonal;
                Array.Fill(reflector, MultiPrecision<TPrecision>.Zero, k + 1, columns.Length - k - 1);
            }
        }

        private static MultiPrecision<TPrecision> SquareNorm(MultiPrecision<TPrecision>[] values, int start) {
            MultiPrecision<TPrecision> sum = MultiPrecision<TPrecision>.Zero;
            for (int row = start; row < values.Length; row++) {
                sum += MultiPrecision<TPrecision>.Square(values[row]);
            }
            return sum;
        }

        private static void Reflect(MultiPrecision<TPrecision>[] values, MultiPrecision<TPrecision>[] reflector,
                                    MultiPrecision<TPrecision> factor, int start) {
            MultiPrecision<TPrecision> dot = MultiPrecision<TPrecision>.Zero;
            for (int row = start; row < values.Length; row++) {
                dot += values[row] * reflector[row];
            }
            MultiPrecision<TPrecision> projection = factor * dot;
            for (int row = start; row < values.Length; row++) {
                values[row] -= projection * reflector[row];
            }
        }
    }
}
