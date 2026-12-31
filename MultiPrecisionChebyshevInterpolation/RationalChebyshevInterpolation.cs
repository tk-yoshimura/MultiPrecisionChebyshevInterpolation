using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>A multivariate rational approximation with first-kind Chebyshev product bases.</summary>
    /// <remarks>
    /// The fit minimizes the weighted sum of squared residuals of P(x) - y Q(x).
    /// The coefficient of the all-zero degree row in Q is fixed at one. Each variable is mapped
    /// from its fitted bounds to [-1, 1], with constant axes mapped to zero. Prediction evaluates P(x) / Q(x).
    /// The fitted columns of the linearized system must be linearly independent over observations with positive weight.
    /// </remarks>
    public sealed class RationalChebyshevInterpolation<TPrecision> where TPrecision : struct, IConstant {
        private readonly ChebyshevFit<TPrecision> model;

        private RationalChebyshevInterpolation(ChebyshevFit<TPrecision> model) => this.model = model;

        /// <summary>The maximum total degree of the numerator.</summary>
        public int NumeratorMaxDegree => model.Numerator.MaxDegree;

        /// <summary>The maximum total degree of the denominator.</summary>
        public int DenominatorMaxDegree => model.Denominator!.MaxDegree;

        /// <summary>A copy of the numerator coefficients in basis order.</summary>
        public Vector<TPrecision> NumeratorParameters => model.NumeratorParameters.Copy();

        /// <summary>A copy of the denominator coefficients, beginning with the fixed constant one.</summary>
        public Vector<TPrecision> DenominatorParameters => model.DenominatorParameters!.Copy();

        /// <summary>A copy of the numerator degree rows in coefficient order.</summary>
        public int[][] NumeratorDegrees => model.Numerator.GetDegrees();

        /// <summary>A copy of the denominator degree rows in coefficient order.</summary>
        public int[][] DenominatorDegrees => model.Denominator!.GetDegrees();

        /// <summary>The per-axis minima among observations with positive weight.</summary>
        public Vector<TPrecision> LowerBounds => model.LowerBounds;

        /// <summary>The per-axis maxima among observations with positive weight.</summary>
        public Vector<TPrecision> UpperBounds => model.UpperBounds;

        /// <summary>Returns the Chebyshev product names in the respective coefficient orders.</summary>
        public (string[] Numerator, string[] Denominator) GetTermNames(params string[] variableNames) =>
            (model.Numerator.GetTermNames(variableNames), model.Denominator!.GetTermNames(variableNames));

        /// <summary>Fits total-degree bases from one vector per input variable.</summary>
        public static RationalChebyshevInterpolation<TPrecision> Fit(Vector<TPrecision>[] xs, Vector<TPrecision> ys,
            int numeratorMaxDegree, int denominatorMaxDegree, MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(ChebyshevFit<TPrecision>.FromColumns(xs, ys), ys, numeratorMaxDegree, denominatorMaxDegree, intercept, weights);

        /// <summary>Fits total-degree bases from one observation per matrix row.</summary>
        /// <remarks>The optional intercept fixes the numerator's constant coefficient. Zero-weight observations are ignored.</remarks>
        public static RationalChebyshevInterpolation<TPrecision> Fit(Matrix<TPrecision> xs, Vector<TPrecision> ys,
            int numeratorMaxDegree, int denominatorMaxDegree, MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), numeratorMaxDegree, denominatorMaxDegree, intercept);

        /// <summary>Fits total-degree bases using cached observations and Chebyshev terms.</summary>
        /// <remarks>Omitting weights uses the table's default weights.</remarks>
        public static RationalChebyshevInterpolation<TPrecision> Fit(SumTable<TPrecision> sumTable,
            int numeratorMaxDegree, int denominatorMaxDegree, MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            return Fit(sumTable.CaptureWeights(weights, scalar: true), numeratorMaxDegree, denominatorMaxDegree, intercept);
        }

        private static RationalChebyshevInterpolation<TPrecision> Fit(ChebyshevFit<TPrecision>.Training data,
            int numeratorMaxDegree, int denominatorMaxDegree, MultiPrecision<TPrecision>? intercept) {
            long maxTerms = (long)data.ObservationCount + (intercept is null ? 0 : 1);
            ChebyshevBasis<TPrecision> numerator = ChebyshevBasis<TPrecision>.FromTotalDegree(
                data.Dimensions, numeratorMaxDegree, maxTerms, nameof(numeratorMaxDegree));
            ChebyshevBasis<TPrecision> denominator = ChebyshevBasis<TPrecision>.FromTotalDegree(
                data.Dimensions, denominatorMaxDegree, maxTerms - numerator.Count + 1, nameof(denominatorMaxDegree));
            return new(data.Fit(numerator, denominator, intercept));
        }

        /// <summary>Fits the specified degree rows from one vector per input variable.</summary>
        public static RationalChebyshevInterpolation<TPrecision> Fit(Vector<TPrecision>[] xs, Vector<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(ChebyshevFit<TPrecision>.FromColumns(xs, ys), ys, numeratorDegrees, denominatorDegrees, intercept, weights);

        /// <summary>Fits the specified degree rows from one observation per matrix row.</summary>
        /// <remarks>
        /// Supply only nonconstant denominator terms. The all-zero denominator row is prepended automatically.
        /// A nonzero intercept requires an all-zero numerator degree row.
        /// </remarks>
        public static RationalChebyshevInterpolation<TPrecision> Fit(Matrix<TPrecision> xs, Vector<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), numeratorDegrees, denominatorDegrees, intercept);

        /// <summary>Fits explicit degree rows using cached observations and Chebyshev terms.</summary>
        public static RationalChebyshevInterpolation<TPrecision> Fit(SumTable<TPrecision> sumTable,
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            return Fit(sumTable.CaptureWeights(weights, scalar: true), numeratorDegrees, denominatorDegrees, intercept);
        }

        private static RationalChebyshevInterpolation<TPrecision> Fit(ChebyshevFit<TPrecision>.Training data,
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept) {
            ChebyshevBasis<TPrecision> numerator = ChebyshevBasis<TPrecision>.FromDegrees(data.Dimensions, numeratorDegrees, nameof(numeratorDegrees));
            ChebyshevBasis<TPrecision> denominator = ChebyshevBasis<TPrecision>.FromDegrees(
                data.Dimensions, denominatorDegrees, nameof(denominatorDegrees), implicitConstant: true);
            return new(data.Fit(numerator, denominator, intercept));
        }

        /// <summary>Evaluates the fitted rational function at a point in the original coordinates.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) => model.Predict(xs);

        /// <summary>Evaluates the fitted rational function at each matrix row in the original coordinates.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) => model.Predict(xs);
    }
}
