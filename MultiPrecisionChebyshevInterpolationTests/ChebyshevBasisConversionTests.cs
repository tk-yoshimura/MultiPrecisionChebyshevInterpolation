using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionChebyshevInterpolationTests {
    [TestClass]
    public sealed class ChebyshevBasisConversionTests {
        [TestMethod]
        public void ExpandsUnivariateSeriesInAscendingPowers() {
            Real tiny = Real.Ldexp(1, -120);
            Vector coefficients = new(new Real[] { 3, tiny, 2, -1, 0, 0, 1 });

            Vector expanded = ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis(coefficients);

            CollectionAssert.AreEqual(new Real[] { 0, 3 + tiny, 22, -4, -48, 0, 32 }, (Real[])expanded);
        }

        [TestMethod]
        public void AccumulatesMultivariateProductsAndOmitsCancelledTerms() {
            int[][] degrees = [[2, 1, 3], [0, 1, 3], [2, 1, 3], [0, 2, 0], [0, 0, 2], [0, 0, 0]];
            Vector coefficients = new(new Real[] { 3, 2, -1, 5, 7, 12 });

            var expanded = ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis(degrees, coefficients);

            AssertExpansion(expanded, [[0, 2, 0], [0, 0, 2], [2, 1, 1], [2, 1, 3]], [10, 14, -12, 16]);
        }

        [TestMethod]
        public void SubstitutesOriginalCoordinatesAndHandlesAConstantAxis() {
            int[][] degrees = [[2, 1, 0], [1, 0, 2], [0, 4, int.MaxValue]];
            Vector coefficients = new(new Real[] { 1, 3, 9 });
            Vector lower = new(new Real[] { 2, -3, 100 });
            Vector upper = new(new Real[] { 6, 1, 100 });

            var expanded = ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis(degrees, coefficients, lower, upper);

            AssertExpansion(expanded, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [1, 1, 0], [2, 1, 0]],
                [(Real)19 / 2, (Real)(-7) / 2, (Real)7 / 2, (Real)1 / 4, -2, (Real)1 / 4]);
        }

        [TestMethod]
        public void ExpandsAModelInItsOriginalCoordinates() {
            Vector x = new(new Real[] { 2, 3, 4, 5, 6 });
            Vector y = new(new Real[] { 7, 2, 1, 4, 11 });
            var model = ChebyshevInterpolation<Pow2.N8>.Fit([x], y, maxDegree: 2);
            var (degrees, coefficients) = ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis(
                model.Degrees, model.Parameters, model.LowerBounds, model.UpperBounds);
            Real point = (Real)11 / 2;
            Real result = Real.Zero;
            for (int term = 0; term < degrees.Length; term++) {
                result += coefficients[term] * Real.Pow(point, (long)degrees[term][0]);
            }

            Real prediction = model.Predict(new Vector(new Real[] { point }));
            Assert.IsTrue(Real.Abs(result - prediction) < Real.Ldexp(1, -225));
        }

        [TestMethod]
        public void HandlesZeroAndRejectsInvalidDegreesOrBounds() {
            Vector coefficients = new(new Real[] { -1, 1 });
            var zero = ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis([[2, 1], [2, 1]], coefficients);
            AssertExpansion(zero, [[0, 0]], [0]);

            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis([[2], [-1]], coefficients));
            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis([[0]], coefficients));
            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis([[0], [1]], coefficients,
                lowerBounds: new Vector(new Real[] { 0 })));
            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis(new Vector(new Real[] { Real.NaN })));
        }

        private static void AssertExpansion((int[][] Degrees, Vector Parameters) actual, int[][] degrees, Real[] parameters) {
            Assert.AreEqual(degrees.Length, actual.Degrees.Length);
            for (int term = 0; term < degrees.Length; term++) {
                CollectionAssert.AreEqual(degrees[term], actual.Degrees[term]);
            }
            CollectionAssert.AreEqual(parameters, (Real[])actual.Parameters);
        }
    }
}
