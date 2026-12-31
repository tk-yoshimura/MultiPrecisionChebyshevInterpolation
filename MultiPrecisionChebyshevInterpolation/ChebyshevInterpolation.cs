using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>A multivariate polynomial fitted in a product basis of first-kind Chebyshev polynomials.</summary>
    /// <remarks>
    /// Each variable is mapped from its fitted bounds to [-1, 1]. Constant axes are mapped to zero.
    /// The fit minimizes the weighted sum of squared residuals and interpolates when the system is square and full rank.
    /// The fitted terms must be linearly independent over observations with positive weight.
    /// </remarks>
    public sealed class ChebyshevInterpolation<TPrecision> where TPrecision : struct, IConstant {
        private readonly ChebyshevFit<TPrecision> model;

        private ChebyshevInterpolation(ChebyshevFit<TPrecision> model) => this.model = model;

        /// <summary>The maximum total degree.</summary>
        public int MaxDegree => model.Numerator.MaxDegree;

        /// <summary>A copy of the coefficient vector in basis order.</summary>
        public Vector<TPrecision> Parameters => model.NumeratorParameters.Copy();

        /// <summary>A copy of the degree rows in coefficient order.</summary>
        public int[][] Degrees => model.Numerator.GetDegrees();

        /// <summary>The per-axis minima among observations with positive weight.</summary>
        public Vector<TPrecision> LowerBounds => model.LowerBounds;

        /// <summary>The per-axis maxima among observations with positive weight.</summary>
        public Vector<TPrecision> UpperBounds => model.UpperBounds;

        /// <summary>Returns the Chebyshev product names in coefficient order.</summary>
        public string[] GetTermNames(params string[] variableNames) => model.Numerator.GetTermNames(variableNames);

        /// <summary>Fits all terms through the requested total degree from one vector per input variable.</summary>
        public static ChebyshevInterpolation<TPrecision> Fit(Vector<TPrecision>[] xs, Vector<TPrecision> ys, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(ChebyshevFit<TPrecision>.FromColumns(xs, ys), ys, maxDegree, intercept, weights);

        /// <summary>Fits all terms through the requested total degree from one observation per matrix row.</summary>
        /// <remarks>
        /// Terms are ordered by increasing total degree, with earlier variables taking precedence within each degree.
        /// The optional intercept fixes the coefficient of the all-zero degree row. Zero-weight observations are ignored.
        /// </remarks>
        public static ChebyshevInterpolation<TPrecision> Fit(Matrix<TPrecision> xs, Vector<TPrecision> ys, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), maxDegree, intercept);

        /// <summary>Fits a total-degree basis using cached observations and Chebyshev terms.</summary>
        /// <remarks>Omitting weights uses the table's default weights.</remarks>
        public static ChebyshevInterpolation<TPrecision> Fit(SumTable<TPrecision> sumTable, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            return Fit(sumTable.CaptureWeights(weights, scalar: true), maxDegree, intercept);
        }

        private static ChebyshevInterpolation<TPrecision> Fit(ChebyshevFit<TPrecision>.Training data, int maxDegree,
            MultiPrecision<TPrecision>? intercept) {
            long maxTerms = (long)data.ObservationCount + (intercept is null ? 0 : 1);
            ChebyshevBasis<TPrecision> basis = ChebyshevBasis<TPrecision>.FromTotalDegree(data.Dimensions, maxDegree, maxTerms, nameof(maxDegree));
            return new(data.Fit(basis, null, intercept));
        }

        /// <summary>Fits the specified degree rows from one vector per input variable.</summary>
        public static ChebyshevInterpolation<TPrecision> Fit(Vector<TPrecision>[] xs, Vector<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<int>> degrees, MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(ChebyshevFit<TPrecision>.FromColumns(xs, ys), ys, degrees, intercept, weights);

        /// <summary>Fits the specified degree rows from one observation per matrix row.</summary>
        /// <remarks>
        /// Each row gives one nonnegative Chebyshev degree per variable. Coefficients follow the supplied row order.
        /// A nonzero intercept requires an all-zero degree row.
        /// </remarks>
        public static ChebyshevInterpolation<TPrecision> Fit(Matrix<TPrecision> xs, Vector<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<int>> degrees, MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), degrees, intercept);

        /// <summary>Fits explicit degree rows using cached observations and Chebyshev terms.</summary>
        public static ChebyshevInterpolation<TPrecision> Fit(SumTable<TPrecision> sumTable,
            IReadOnlyList<IReadOnlyList<int>> degrees, MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            return Fit(sumTable.CaptureWeights(weights, scalar: true), degrees, intercept);
        }

        private static ChebyshevInterpolation<TPrecision> Fit(ChebyshevFit<TPrecision>.Training data,
            IReadOnlyList<IReadOnlyList<int>> degrees, MultiPrecision<TPrecision>? intercept) {
            ChebyshevBasis<TPrecision> basis = ChebyshevBasis<TPrecision>.FromDegrees(data.Dimensions, degrees, nameof(degrees));
            return new(data.Fit(basis, null, intercept));
        }

        /// <summary>Evaluates the fitted polynomial at a point in the original coordinates.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) => model.Predict(xs);

        /// <summary>Evaluates the fitted polynomial at each matrix row in the original coordinates.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) => model.Predict(xs);
    }
}
