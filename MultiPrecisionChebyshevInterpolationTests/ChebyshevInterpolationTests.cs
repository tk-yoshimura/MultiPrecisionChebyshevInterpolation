using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Matrix = MultiPrecisionAlgebra.Matrix<MultiPrecision.Pow2.N8>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionChebyshevInterpolationTests {
    [TestClass]
    public sealed class ChebyshevInterpolationTests {
        [TestMethod]
        public void RecoversBivariateCoefficientsAtMultiprecision() {
            Real tiny = Real.Ldexp(1, -110);
            Real origin = Real.Ldexp(1, 100);
            (Matrix xs, Vector ys) = Grid((u, v) => (origin + 2 * u, (3 + v) / 16,
                3 + tiny * u - 2 * v + 5 * (2 * u * u - 1) + 7 * u * v + 11 * (2 * v * v - 1)));

            var model = ChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, 2);

            AssertCoefficients([3, tiny, -2, 5, 7, 11], model.Parameters);
            CollectionAssert.AreEqual(new[] { "1", "T1(u)", "T1(v)", "T2(u)", "T1(u) * T1(v)", "T2(v)" }, model.GetTermNames("u", "v"));
            Assert.AreEqual(origin - 2, model.LowerBounds[0]);
            Assert.AreEqual(origin + 2, model.UpperBounds[0]);
            AssertCoefficients((Real[])ys, model.Predict(xs));
            AssertNear(-13, model.Predict(new Vector(new Real[] { origin, (Real)3 / 16 })));
        }

        [TestMethod]
        public void InterpolatesNearlyDependentColumns() {
            Real offset = Real.Ldexp(1, -90);
            Matrix xs = new(new Real[,] { { -1, -1 }, { 0, offset }, { 1, 1 } });
            Vector ys = new(new Real[] { -9, 3 + 7 * offset, 15 });

            var model = ChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, 1);
            var cached = ChebyshevInterpolation<Pow2.N8>.Fit(new SumTable<Pow2.N8>(xs, ys), 1);

            AssertCoefficients([3, 5, 7], model.Parameters, 150);
            AssertCoefficients([3, 5, 7], cached.Parameters, 150);
            AssertNear(1, model.Predict(new Vector(new Real[] { 1, -1 })), 150);
        }

        [TestMethod]
        public void FitsThreeIndependentVariables() {
            Matrix xs = new(new Real[,] { { 1, 1, 1 }, { 1, -1, -1 }, { -1, 1, -1 }, { -1, -1, 1 } });
            Vector ys = new(new Real[] { 17, -7, -1, 3 });

            var model = ChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, 1);

            AssertCoefficients([3, 2, 5, 7], model.Parameters);
        }

        [TestMethod]
        public void PreservesSmallCoordinatesNearTheCenterOfASymmetricInterval() {
            Vector x = new(new Real[] { -1, 1 });
            Real tiny = Real.Ldexp(1, -300);
            var model = ChebyshevInterpolation<Pow2.N8>.Fit([x], x, 1, intercept: 0);

            AssertNear(1, model.Predict(new Vector(new Real[] { tiny })) / tiny);
        }

        [TestMethod]
        public void UsesObservationWeightsAndIgnoresZeroWeightRows() {
            Vector axis = new(new Real[] { -1, 1, 100 });
            Vector ys = new(new Real[] { 2, 6, Real.NaN });
            Vector weights = new(new Real[] { 1, 3, 0 });

            var model = ChebyshevInterpolation<Pow2.N8>.Fit([axis], ys, 0, weights: weights);

            AssertNear(5, model.Parameters[0]);
            Assert.AreEqual(Real.One, model.UpperBounds[0]);
            Assert.AreEqual((Real)7, ChebyshevInterpolation<Pow2.N8>.Fit([axis], ys, 0, intercept: 7, weights: weights).Parameters[0]);
        }

        [TestMethod]
        public void PreservesExplicitDegreeOrderAndFixedConstant() {
            Vector u = new(new Real[] { -1, 0, 1 });
            Vector v = new(new Real[] { 100, 100, 100 });
            Vector ys = new(new Real[] { 7, 1, 7 });
            int[][] degrees = [[2, 0], [0, 0]];

            var model = ChebyshevInterpolation<Pow2.N8>.Fit([u, v], ys, degrees, intercept: 4);
            degrees[0][0] = 0;
            model.Parameters[0] = -30;
            model.Degrees[0][0] = 1;

            AssertCoefficients([3, 4], model.Parameters);
            CollectionAssert.AreEqual(new[] { 2, 0 }, model.Degrees[0]);
            AssertNear(1, model.Predict(new Vector(new Real[] { 0, 20 })));
        }

        [TestMethod]
        public void SupportsSparseHighDegrees() {
            Vector x = new(new Real[] { -1, 0, 1 });
            Vector ys = new(new Real[] { -2, 0, 2 });

            var model = ChebyshevInterpolation<Pow2.N8>.Fit([x], ys, new int[][] { [int.MaxValue] });

            AssertNear(2, model.Parameters[0]);
            // For n = 1 modulo 6, T_n(1/2) = 1/2.
            AssertNear(1, model.Predict(new Vector(new Real[] { (Real)1 / 2 })), 200);
        }

        [TestMethod]
        public void RecoversRationalCoefficients() {
            (Matrix xs, Vector ys) = Grid((u, v) => (u, v, RationalValue(u, v)));
            int[][] numerator = [[1, 1], [0, 0], [1, 0], [0, 1]];
            int[][] denominator = [[0, 1], [1, 0]];

            var model = RationalChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, numerator, denominator, intercept: 3);
            var totalDegree = RationalChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, 2, 1);

            AssertCoefficients([1, 3, 2, -4], model.NumeratorParameters);
            AssertCoefficients([1, (Real)(-1) / 16, (Real)1 / 8], model.DenominatorParameters);
            AssertCoefficients([3, 2, -4, 0, 1, 0], totalDegree.NumeratorParameters);
            AssertCoefficients([1, (Real)1 / 8, (Real)(-1) / 16], totalDegree.DenominatorParameters);
            Real u = (Real)1 / 4, v = (Real)(-1) / 8;
            AssertNear(RationalValue(u, v), model.Predict(new Vector(new Real[] { u, v })));
            AssertCoefficients((Real[])ys, model.Predict(xs));
        }

        [TestMethod]
        public void JointlyRecoversADenominatorThatEachComponentAloneCannotIdentify() {
            Real tiny = Real.Ldexp(1, -100);
            Matrix xs = new(new Real[,] { { -1 }, { 0 }, { 1 } });
            Matrix ys = Matrix.Zero(3, 2);
            for (int row = 0; row < xs.Rows; row++) {
                Real x = xs[row, 0];
                Real q = 1 + tiny * x + (2 * x * x - 1) / 8;
                ys[row, 0] = (3 + 2 * x) / q;
                ys[row, 1] = (-1 + 5 * x) / q;
            }

            var model = VectorRationalChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, [1, 1], denominatorMaxDegree: 2);

            Assert.AreEqual(2, model.OutputCount);
            CollectionAssert.AreEqual(new[] { 1, 1 }, model.NumeratorMaxDegrees);
            AssertCoefficients([1, tiny, (Real)1 / 8], model.DenominatorParameters);
            AssertCoefficients([3, 2], model.NumeratorParameters[0]);
            AssertCoefficients([-1, 5], model.NumeratorParameters[1]);
            Matrix predicted = model.Predict(xs);
            Assert.AreEqual(ys.Shape, predicted.Shape);
            for (int row = 0; row < ys.Rows; row++) {
                for (int component = 0; component < ys.Columns; component++) {
                    AssertNear(ys[row, component], predicted[row, component]);
                }
            }
            Assert.ThrowsExactly<ArgumentException>(() => RationalChebyshevInterpolation<Pow2.N8>.Fit(xs, ys.Vertical(0), 1, 2));

            Matrix dependent = new(new Real[,] { { ys[0, 0], ys[0, 0] }, { ys[1, 0], ys[1, 0] }, { ys[2, 0], ys[2, 0] } });
            Assert.ThrowsExactly<ArgumentException>(() => VectorRationalChebyshevInterpolation<Pow2.N8>.Fit(xs, dependent, [1, 1], 2));
        }

        [TestMethod]
        public void FitsDifferentExplicitNumeratorsWithASpatialDenominator() {
            Vector u = new(new Real[] { -1, -1, 1, 1, Real.NaN });
            Vector v = new(new Real[] { -1, 1, -1, 1, 99 });
            Vector[] ys = [Vector.Zero(5), Vector.Zero(5), Vector.Zero(5)];
            Vector weights = new(new Real[] { 1, 4, 2, 3, 0 });
            for (int row = 0; row < u.Dim - 1; row++) {
                Real q = 1 + u[row] / 4;
                ys[0][row] = (3 + u[row] * v[row]) / q;
                ys[1][row] = -2 * v[row] / q;
                ys[2][row] = 7 / q;
            }
            ys[0][^1] = Real.NaN;
            int[][][] numeratorDegrees = [[[1, 1], [0, 0]], [[0, 1]], [[0, 0]]];
            int[][] denominatorDegrees = [[1, 0]];

            var model = VectorRationalChebyshevInterpolation<Pow2.N8>.Fit([u, v], ys, numeratorDegrees, denominatorDegrees,
                intercepts: [3, null, null], weights: weights);

            AssertCoefficients([1, 3], model.NumeratorParameters[0]);
            AssertCoefficients([-2], model.NumeratorParameters[1]);
            AssertCoefficients([7], model.NumeratorParameters[2]);
            AssertCoefficients([1, (Real)1 / 4], model.DenominatorParameters);
            Assert.AreEqual(Real.One, model.UpperBounds[1]);
            var termNames = model.GetTermNames("u", "v");
            CollectionAssert.AreEqual(new[] { "T1(u) * T1(v)", "1" }, termNames.Numerators[0]);
            CollectionAssert.AreEqual(new[] { "1", "T1(u)" }, termNames.Denominator);
            Real x = (Real)1 / 2, y = (Real)(-1) / 2, denominator = 1 + x / 4;
            AssertCoefficients([(3 + x * y) / denominator, -2 * y / denominator, 7 / denominator],
                model.Predict(new Vector(new Real[] { x, y })));
        }

        [TestMethod]
        public void MinimizesOneWeightedResidualObjectiveAcrossOutputs() {
            Matrix xs = new(new Real[,] { { -1 }, { 1 } });
            Matrix ys = new(new Real[,] { { 1, 4 }, { 2, 1 } });
            Vector weights = new(new Real[] { 1, 3 });

            var model = VectorRationalChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, [0, 0], 1, intercepts: [1, 2], weights: weights);

            AssertCoefficients([1], model.NumeratorParameters[0]);
            AssertCoefficients([2], model.NumeratorParameters[1]);
            AssertCoefficients([1, (Real)5 / 32], model.DenominatorParameters);
            Assert.ThrowsExactly<ArgumentException>(() => VectorRationalChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, [0], 1));
        }

        [TestMethod]
        public void RejectsUnidentifiableFitsAndInvalidInputs() {
            Matrix dependent = new(new Real[,] { { -1, -1 }, { 0, 0 }, { 1, 1 } });
            Vector ys = new(new Real[] { 1, 2, 3 });

            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevInterpolation<Pow2.N8>.Fit(dependent, ys, 1));
            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevInterpolation<Pow2.N8>.Fit(dependent, ys, 1,
                weights: new Vector(new Real[] { 1, 0, 1 })));
            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevInterpolation<Pow2.N8>.Fit(dependent, ys, 0,
                weights: new Vector(new Real[] { 1, -1, 1 })));
            Assert.ThrowsExactly<ArgumentException>(() => ChebyshevInterpolation<Pow2.N8>.Fit(dependent, ys, new int[][] { [0, 0], [0, 0] }));
            Assert.ThrowsExactly<ArgumentException>(() => RationalChebyshevInterpolation<Pow2.N8>.Fit(dependent, ys,
                new int[][] { [0, 0] }, new int[][] { [0, 0] }));
        }

        [TestMethod]
        public void SumTableSnapshotsObservationsAndSeparatesWeightConfigurations() {
            Vector x = new(new Real[] { 0, 1, 2 });
            Vector y = new(new Real[] { 1, 3, 7 });
            var table = new SumTable<Pow2.N8>(x, y);
            Assert.AreEqual((Real)6, table[[1], 1]);
            Assert.AreEqual((Real)59, table[[0], 2]);

            x[2] = 100;
            y[2] = -10;
            Vector weights = new(new Real[] { 0, 2, 1 });
            table.W = weights;
            weights[1] = 0;
            table.W![0] = 10;
            Assert.AreEqual((Real)1, table[[1], 1]);
            var weighted = ChebyshevInterpolation<Pow2.N8>.Fit(table, 0);
            AssertNear((Real)13 / 3, weighted.Parameters[0]);
            Assert.AreEqual(Real.One, weighted.LowerBounds[0]);

            var overridden = ChebyshevInterpolation<Pow2.N8>.Fit(table, 0, weights: new Vector(new Real[] { 1, 0, 1 }));
            AssertNear(4, overridden.Parameters[0]);
            Assert.AreEqual((Real)1, table[[1], 1]);

            table.W = new Vector(new Real[] { 0, 1, 1 });
            Assert.AreEqual((Real)4, table[[1], 1]);
            AssertNear(5, ChebyshevInterpolation<Pow2.N8>.Fit(table, 0).Parameters[0]);
            Assert.ThrowsExactly<ArgumentException>(() => table.W = new Vector(new Real[] { 0, -1, 1 }));
            Assert.AreEqual((Real)4, table[[1], 1]);
            table.W = null;
            Assert.AreEqual((Real)6, table[[1], 1]);
        }

        [TestMethod]
        public void SumTableSupportsConcurrentPolynomialAndRationalFits() {
            (Matrix xs, Vector ys) = Grid((u, v) => (u, v, RationalValue(u, v)));
            var table = new SumTable<Pow2.N8>(xs, ys);
            var polynomial = ChebyshevInterpolation<Pow2.N8>.Fit(xs, ys, 2);
            Real moment = 0;
            for (int row = 0; row < xs.Rows; row++) {
                moment += xs[row, 0] * xs[row, 1] * ys[row];
            }

            Parallel.For(0, 8, _ => {
                AssertCoefficients((Real[])polynomial.Parameters, ChebyshevInterpolation<Pow2.N8>.Fit(table, 2).Parameters);
                var rational = RationalChebyshevInterpolation<Pow2.N8>.Fit(table,
                    numeratorDegrees: [[1, 1], [0, 0], [1, 0], [0, 1]], denominatorDegrees: [[1, 0], [0, 1]], intercept: 3);
                AssertCoefficients([1, 3, 2, -4], rational.NumeratorParameters);
                AssertCoefficients([1, (Real)1 / 8, (Real)(-1) / 16], rational.DenominatorParameters);
                AssertNear(moment, table[[1, 1], 1]);
            });
        }

        [TestMethod]
        public void SumTableCachesTermsAcrossVectorRationalModels() {
            Matrix xs = new(new Real[,] { { -1 }, { 0 }, { 1 } });
            Matrix ys = Matrix.Zero(3, 2);
            for (int row = 0; row < xs.Rows; row++) {
                Real x = xs[row, 0];
                Real q = 1 + x / 16 + (2 * x * x - 1) / 8;
                ys[row, 0] = (3 + 2 * x) / q;
                ys[row, 1] = (-1 + 5 * x) / q;
            }
            var table = new SumTable<Pow2.N8>(xs, ys);

            var cached = VectorRationalChebyshevInterpolation<Pow2.N8>.Fit(table, [1, 1], 2);
            var reordered = VectorRationalChebyshevInterpolation<Pow2.N8>.Fit(table,
                numeratorDegrees: [[[1], [0]], [[0], [1]]], denominatorDegrees: [[2], [1]]);

            AssertCoefficients([1, (Real)1 / 16, (Real)1 / 8], cached.DenominatorParameters);
            AssertCoefficients([1, (Real)1 / 8, (Real)1 / 16], reordered.DenominatorParameters);
            AssertCoefficients([2, 3], reordered.NumeratorParameters[0]);
            AssertCoefficients([-1, 5], reordered.NumeratorParameters[1]);
            AssertNear(ys[0, 1] + ys[1, 1] + ys[2, 1], table.GetMoment([0], 1, 1));
        }

        [TestMethod]
        public void LinearCombinationSumTableReusesOneEnumerationAcrossDegreeSelections() {
            int enumerations = 0;
            long progress = 0;
            var table = new LinearCombinationChebyshevSumTable<Pow2.N8>(ReadOnce(), 1, [3, 2], 2,
                reportProgress: count => progress = count);

            var exact = LinearCombinationRationalChebyshevInterpolation<Pow2.N8>.Fit(table, [1, 0], 1);
            var smaller = LinearCombinationRationalChebyshevInterpolation<Pow2.N8>.Fit(table, [0, 0], 0);
            var direct = LinearCombinationRationalChebyshevInterpolation<Pow2.N8>.Fit(Observations(), 1, [0, 0], 0);

            Assert.AreEqual(1, enumerations);
            Assert.AreEqual(600L, table.ObservationCount);
            Assert.AreEqual(table.ObservationCount, progress);
            AssertCoefficients([2, 3], exact.NumeratorParameters[0]);
            AssertCoefficients([-1], exact.NumeratorParameters[1]);
            AssertCoefficients([1, (Real)1 / 8], exact.DenominatorParameters);
            AssertCoefficients((Real[])direct.NumeratorParameters[0], smaller.NumeratorParameters[0]);
            AssertCoefficients((Real[])direct.NumeratorParameters[1], smaller.NumeratorParameters[1]);
            Assert.ThrowsExactly<ArgumentOutOfRangeException>(() =>
                LinearCombinationRationalChebyshevInterpolation<Pow2.N8>.Fit(table, [0, 3], 0));

            var shortTable = new LinearCombinationChebyshevSumTable<Pow2.N8>(Observations().Take(2), 1, [3, 2], 2);
            var shortModel = LinearCombinationRationalChebyshevInterpolation<Pow2.N8>.Fit(shortTable, [0, 0], 0);
            Assert.AreEqual(2, shortModel.NumeratorParameters.Length);
            Assert.ThrowsExactly<ArgumentException>(() =>
                LinearCombinationRationalChebyshevInterpolation<Pow2.N8>.Fit(shortTable, [1, 0], 1));

            IEnumerable<LinearCombinationChebyshevObservation<Pow2.N8>> ReadOnce() {
                enumerations++;
                Assert.AreEqual(1, enumerations);
                foreach (var observation in Observations()) {
                    yield return observation;
                }
            }

            static IEnumerable<LinearCombinationChebyshevObservation<Pow2.N8>> Observations() {
                for (int i = 0; i < 600; i++) {
                    Real x = (Real)(i % 5 - 2) / 2;
                    Real multiplier = i % 2 == 0 ? Real.One : -Real.One;
                    Real response = (2 + 3 * x - multiplier) / (1 + x / 8);
                    yield return new([x], [Real.One, multiplier], response, 1 + i % 3);
                }
            }
        }

        private static Real RationalValue(Real u, Real v) => (3 + 2 * u - 4 * v + u * v) / (1 + u / 8 - v / 16);

        private static (Matrix Xs, Vector Ys) Grid(Func<Real, Real, (Real X, Real Y, Real Response)> transform) {
            Matrix xs = Matrix.Zero(25, 2);
            Vector ys = Vector.Zero(25);
            for (int i = 0, row = 0; i < 5; i++) {
                for (int j = 0; j < 5; j++, row++) {
                    (xs[row, 0], xs[row, 1], ys[row]) = transform((Real)(i - 2) / 2, (Real)(j - 2) / 2);
                }
            }
            return (xs, ys);
        }

        private static void AssertCoefficients(Real[] expected, Vector actual, int bits = 230) {
            Assert.AreEqual(expected.Length, actual.Dim);
            for (int i = 0; i < expected.Length; i++) {
                AssertNear(expected[i], actual[i], bits);
            }
        }

        private static void AssertNear(Real expected, Real actual, int bits = 230) {
            Assert.IsTrue(Real.Abs(expected - actual) < Real.Ldexp(1, -bits), $"Expected {expected}, received {actual}.");
        }
    }
}
