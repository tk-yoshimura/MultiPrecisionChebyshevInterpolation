using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>Expands first-kind Chebyshev polynomials into the standard monomial basis.</summary>
    public static class ChebyshevBasisConversion<TPrecision> where TPrecision : struct, IConstant {
        /// <summary>Expands a univariate series with coefficients in increasing Chebyshev degree.</summary>
        /// <returns>Coefficients of 1, x, x², and so on, in the same coordinate as the input series.</returns>
        public static Vector<TPrecision> ToMonomialBasis(Vector<TPrecision> parameters) {
            ArgumentNullException.ThrowIfNull(parameters);
            if (parameters.Dim == 0) {
                throw new ArgumentException("Expected at least one Chebyshev coefficient.", nameof(parameters));
            }

            Vector<TPrecision> result = Vector<TPrecision>.Zero(parameters.Dim);
            for (int degree = 0; degree < parameters.Dim; degree++) {
                MultiPrecision<TPrecision> coefficient = ValidateCoefficient(parameters[degree]);
                if (!MultiPrecision<TPrecision>.IsZero(coefficient)) {
                    foreach ((int power, MultiPrecision<TPrecision> value) in ExpandChebyshev(degree)) {
                        result[power] += coefficient * value;
                    }
                }
            }
            return CheckResult(result);
        }

        /// <summary>Expands a multivariate Chebyshev product basis in the input coordinates.</summary>
        /// <param name="degrees">One row of Chebyshev degrees per coefficient, in input variable order.</param>
        /// <param name="parameters">Coefficients of the corresponding products of Chebyshev polynomials.</param>
        /// <param name="lowerBounds">Optional lower bounds for the normalization used by fitted models.</param>
        /// <param name="upperBounds">Optional upper bounds for the normalization used by fitted models.</param>
        /// <returns>Monomial exponents and their coefficients, ordered by increasing total degree with earlier variables first within a degree.</returns>
        /// <remarks>
        /// Omit both bounds to expand in the Chebyshev argument variables. Supply both bounds to expand in the
        /// original variables after substituting the affine maps to [-1, 1]. A constant axis has Chebyshev argument zero.
        /// Terms with a zero coefficient are omitted, except that the zero polynomial returns a single zero constant.
        /// </remarks>
        public static (int[][] Degrees, Vector<TPrecision> Parameters) ToMonomialBasis(
            IReadOnlyList<IReadOnlyList<int>> degrees, Vector<TPrecision> parameters,
            Vector<TPrecision>? lowerBounds = null, Vector<TPrecision>? upperBounds = null) {
            ArgumentNullException.ThrowIfNull(degrees);
            ArgumentNullException.ThrowIfNull(parameters);
            if (degrees.Count == 0 || degrees.Count != parameters.Dim || degrees[0] is not { Count: > 0 } first) {
                throw new ArgumentException("Expected one nonempty degree row per coefficient.", nameof(degrees));
            }

            int dimensions = first.Count;
            (MultiPrecision<TPrecision> Scale, MultiPrecision<TPrecision> Shift)[] transforms = GetTransforms(dimensions, lowerBounds, upperBounds);
            Dictionary<(int Axis, int Degree), (int Power, MultiPrecision<TPrecision> Value)[]> expansions = [];
            Dictionary<int[], MultiPrecision<TPrecision>> result = new(ChebyshevBasis<TPrecision>.DegreeComparer);
            for (int term = 0; term < degrees.Count; term++) {
                IReadOnlyList<int> row = degrees[term];
                if (row is null || row.Count != dimensions || row.Any(degree => degree < 0)) {
                    throw new ArgumentException("Expected one nonnegative degree per input variable in every row.", nameof(degrees));
                }
                MultiPrecision<TPrecision> coefficient = ValidateCoefficient(parameters[term]);
                for (int axis = 0; axis < dimensions; axis++) {
                    if (MultiPrecision<TPrecision>.IsZero(transforms[axis].Scale)) {
                        // T_n(0) is zero for odd n and alternates between 1 and -1 for even n.
                        coefficient = (row[axis] % 4) switch {
                            0 => coefficient,
                            2 => -coefficient,
                            _ => MultiPrecision<TPrecision>.Zero,
                        };
                    }
                }
                if (MultiPrecision<TPrecision>.IsZero(coefficient)) {
                    continue;
                }

                long termCount = 1;
                for (int axis = 0; axis < dimensions; axis++) {
                    if (!MultiPrecision<TPrecision>.IsZero(transforms[axis].Scale)) {
                        termCount *= MultiPrecision<TPrecision>.IsZero(transforms[axis].Shift) ? row[axis] / 2L + 1 : row[axis] + 1L;
                        if (termCount > Array.MaxLength) {
                            throw new ArgumentException("A Chebyshev product expands to too many monomials.", nameof(degrees));
                        }
                    }
                }

                int[] powers = new int[dimensions];
                List<(int Axis, (int Power, MultiPrecision<TPrecision> Value)[] Terms)> factors = [];
                for (int axis = 0; axis < dimensions; axis++) {
                    int degree = row[axis];
                    (MultiPrecision<TPrecision> scale, MultiPrecision<TPrecision> shift) = transforms[axis];
                    if (degree == 0 || MultiPrecision<TPrecision>.IsZero(scale)) {
                        continue;
                    }
                    if (!expansions.TryGetValue((axis, degree), out var expansion)) {
                        expansion = ExpandAxis(degree, scale, shift);
                        expansions.Add((axis, degree), expansion);
                    }
                    if (expansion.Length == 1) {
                        powers[axis] = expansion[0].Power;
                        coefficient *= expansion[0].Value;
                    }
                    else {
                        factors.Add((axis, expansion));
                    }
                }
                Accumulate(0, coefficient);

                void Accumulate(int index, MultiPrecision<TPrecision> value) {
                    if (index == factors.Count) {
                        if (result.TryGetValue(powers, out MultiPrecision<TPrecision>? previous)) {
                            result[powers] = previous + value;
                        }
                        else {
                            result.Add((int[])powers.Clone(), value);
                        }
                        return;
                    }
                    var (axis, terms) = factors[index];
                    foreach (var (power, factor) in terms) {
                        powers[axis] = power;
                        Accumulate(index + 1, value * factor);
                    }
                }
            }

            var ordered = result.Where(term => !MultiPrecision<TPrecision>.IsZero(term.Value))
                .OrderBy(term => term.Key.Sum(power => (long)power))
                .ThenBy(term => term.Key, Comparer<int[]>.Create(ComparePowers)).ToArray();
            if (ordered.Length == 0) {
                return ([new int[dimensions]], Vector<TPrecision>.Zero(1));
            }
            return (Array.ConvertAll(ordered, term => term.Key), CheckResult(new Vector<TPrecision>(Array.ConvertAll(ordered, term => term.Value))));
        }

        private static (MultiPrecision<TPrecision> Scale, MultiPrecision<TPrecision> Shift)[] GetTransforms(
            int dimensions, Vector<TPrecision>? lowerBounds, Vector<TPrecision>? upperBounds) {
            var transforms = new (MultiPrecision<TPrecision> Scale, MultiPrecision<TPrecision> Shift)[dimensions];
            if (lowerBounds is null && upperBounds is null) {
                Array.Fill(transforms, (MultiPrecision<TPrecision>.One, MultiPrecision<TPrecision>.Zero));
                return transforms;
            }
            if (lowerBounds?.Dim != dimensions || upperBounds?.Dim != dimensions) {
                throw new ArgumentException("Supply both sets of bounds with one value per input variable.", nameof(lowerBounds));
            }

            for (int axis = 0; axis < dimensions; axis++) {
                MultiPrecision<TPrecision> lower = lowerBounds[axis], upper = upperBounds[axis];
                if (lower is null || !MultiPrecision<TPrecision>.IsFinite(lower)) {
                    throw new ArgumentException("Expected finite lower bounds.", nameof(lowerBounds));
                }
                if (upper is null || !MultiPrecision<TPrecision>.IsFinite(upper) || upper < lower) {
                    throw new ArgumentException("Expected finite upper bounds at least as large as the lower bounds.", nameof(upperBounds));
                }
                if (lower == upper) {
                    transforms[axis] = (MultiPrecision<TPrecision>.Zero, MultiPrecision<TPrecision>.Zero);
                    continue;
                }
                long exponent = Math.Max(lower.Exponent, upper.Exponent);
                MultiPrecision<TPrecision> a = MultiPrecision<TPrecision>.Ldexp(lower, -exponent);
                MultiPrecision<TPrecision> b = MultiPrecision<TPrecision>.Ldexp(upper, -exponent);
                MultiPrecision<TPrecision> width = b - a;
                MultiPrecision<TPrecision> scale = MultiPrecision<TPrecision>.Ldexp(2 / width, -exponent);
                MultiPrecision<TPrecision> shift = -(a + b) / width;
                if (MultiPrecision<TPrecision>.IsZero(scale) || !MultiPrecision<TPrecision>.IsFinite(scale) || !MultiPrecision<TPrecision>.IsFinite(shift)) {
                    throw new ArithmeticException("The affine coordinate map exceeds the representable range.");
                }
                transforms[axis] = (scale, shift);
            }
            return transforms;
        }

        private static IEnumerable<(int Power, MultiPrecision<TPrecision> Value)> ExpandChebyshev(int degree) {
            MultiPrecision<TPrecision> coefficient = MultiPrecision<TPrecision>.Ldexp(MultiPrecision<TPrecision>.One, Math.Max(0, degree - 1));
            yield return (degree, coefficient);
            // Equate coefficients in (1 - x²)T_n'' - x T_n' + n² T_n = 0.
            for (int power = degree; power >= 2; power -= 2) {
                int next = power - 2;
                long numerator = (long)power * (power - 1);
                long denominator = (degree - next) * ((long)degree + next);
                coefficient = -coefficient * numerator / denominator;
                yield return (next, coefficient);
            }
        }

        private static (int Power, MultiPrecision<TPrecision> Value)[] ExpandAxis(int degree,
            MultiPrecision<TPrecision> scale, MultiPrecision<TPrecision> shift) {
            if (MultiPrecision<TPrecision>.IsZero(shift)) {
                return [.. ExpandChebyshev(degree).Select(term => (term.Power,
                    scale == MultiPrecision<TPrecision>.One ? term.Value : term.Value * MultiPrecision<TPrecision>.Pow(scale, (long)term.Power)))];
            }

            // Apply Horner's rule to T_n by multiplying by the affine argument at each step.
            MultiPrecision<TPrecision>[] values = new MultiPrecision<TPrecision>[degree + 1];
            using var terms = ExpandChebyshev(degree).GetEnumerator();
            terms.MoveNext();
            values[0] = terms.Current.Value;
            for (int length = 1; length <= degree; length++) {
                values[length] = scale * values[length - 1];
                for (int power = length - 1; power > 0; power--) {
                    values[power] = scale * values[power - 1] + shift * values[power];
                }
                values[0] *= shift;
                if ((length & 1) == 0) {
                    terms.MoveNext();
                    values[0] += terms.Current.Value;
                }
            }
            return [.. values.Select((value, power) => (power, value)).Where(term => !MultiPrecision<TPrecision>.IsZero(term.value))];
        }

        private static int ComparePowers(int[]? left, int[]? right) {
            for (int axis = 0; axis < left!.Length; axis++) {
                int comparison = right![axis].CompareTo(left[axis]);
                if (comparison != 0) {
                    return comparison;
                }
            }
            return 0;
        }

        private static MultiPrecision<TPrecision> ValidateCoefficient(MultiPrecision<TPrecision>? value) {
            if (value is null || !MultiPrecision<TPrecision>.IsFinite(value)) {
                throw new ArgumentException("Chebyshev coefficients must be finite.", "parameters");
            }
            return value;
        }

        private static Vector<TPrecision> CheckResult(Vector<TPrecision> result) {
            if (!Vector<TPrecision>.IsFinite(result)) {
                throw new ArithmeticException("The monomial coefficients exceed the representable range.");
            }
            return result;
        }
    }
}
