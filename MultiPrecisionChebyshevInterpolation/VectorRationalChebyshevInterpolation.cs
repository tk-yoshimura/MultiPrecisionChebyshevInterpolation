using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>A vector-valued rational approximation with a Chebyshev numerator per component and one shared denominator.</summary>
    /// <remarks>
    /// All components are fitted together by minimizing the weighted sum of squared residuals P_j(x) - y_j Q(x).
    /// The all-zero degree coefficient of Q is fixed at one. Inputs are normalized axis by axis using the bounds
    /// of the observations with positive weight. Constant input axes are mapped to zero.
    /// </remarks>
    public sealed class VectorRationalChebyshevInterpolation<TPrecision> where TPrecision : struct, IConstant {
        private readonly ChebyshevFit<TPrecision> model;

        private VectorRationalChebyshevInterpolation(ChebyshevFit<TPrecision> model) => this.model = model;

        /// <summary>The number of output components.</summary>
        public int OutputCount => model.Numerators.Length;

        /// <summary>The maximum total degree of each numerator in output order.</summary>
        public int[] NumeratorMaxDegrees => Array.ConvertAll(model.Numerators, numerator => numerator.MaxDegree);

        /// <summary>The maximum total degree of the shared denominator.</summary>
        public int DenominatorMaxDegree => model.Denominator!.MaxDegree;

        /// <summary>Copies of the coefficient vectors, one per output component in output order.</summary>
        public Vector<TPrecision>[] NumeratorParameters => Array.ConvertAll(model.ComponentParameters, parameters => parameters.Copy());

        /// <summary>A copy of the shared denominator coefficients, beginning with the fixed constant one.</summary>
        public Vector<TPrecision> DenominatorParameters => model.DenominatorParameters!.Copy();

        /// <summary>Copies of the numerator degree rows in output order and then coefficient order.</summary>
        public int[][][] NumeratorDegrees => Array.ConvertAll(model.Numerators, numerator => numerator.GetDegrees());

        /// <summary>A copy of the shared denominator degree rows in coefficient order.</summary>
        public int[][] DenominatorDegrees => model.Denominator!.GetDegrees();

        /// <summary>The per-axis minima among observations with positive weight.</summary>
        public Vector<TPrecision> LowerBounds => model.LowerBounds;

        /// <summary>The per-axis maxima among observations with positive weight.</summary>
        public Vector<TPrecision> UpperBounds => model.UpperBounds;

        /// <summary>Returns the Chebyshev product names in the respective coefficient orders.</summary>
        public (string[][] Numerators, string[] Denominator) GetTermNames(params string[] variableNames) =>
            (Array.ConvertAll(model.Numerators, numerator => numerator.GetTermNames(variableNames)), model.Denominator!.GetTermNames(variableNames));

        /// <summary>Fits total-degree bases from one vector per input variable and one vector per output component.</summary>
        public static VectorRationalChebyshevInterpolation<TPrecision> Fit(Vector<TPrecision>[] xs, Vector<TPrecision>[] ys,
            IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), numeratorMaxDegrees, denominatorMaxDegree, intercepts);

        /// <summary>Fits total-degree bases from matching observation rows in the input and response matrices.</summary>
        /// <remarks>
        /// Each response column has its own numerator degree. An optional intercept entry fixes a numerator's
        /// constant coefficient, and a null entry leaves it free. The same observation weight applies to every component.
        /// Terms are ordered by increasing total degree, with earlier variables taking precedence within each degree.
        /// </remarks>
        public static VectorRationalChebyshevInterpolation<TPrecision> Fit(Matrix<TPrecision> xs, Matrix<TPrecision> ys,
            IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), numeratorMaxDegrees, denominatorMaxDegree, intercepts);

        /// <summary>Fits total-degree bases using cached observations and Chebyshev terms.</summary>
        /// <remarks>Omitting weights uses the table's default weights.</remarks>
        public static VectorRationalChebyshevInterpolation<TPrecision> Fit(SumTable<TPrecision> sumTable,
            IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            return Fit(sumTable.CaptureWeights(weights), numeratorMaxDegrees, denominatorMaxDegree, intercepts);
        }

        private static VectorRationalChebyshevInterpolation<TPrecision> Fit(ChebyshevFit<TPrecision>.Training data,
            IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree, IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts) {
            ValidateComponentCounts(data.OutputCount, numeratorMaxDegrees, nameof(numeratorMaxDegrees), intercepts);
            ChebyshevBasis<TPrecision>[] numerators = new ChebyshevBasis<TPrecision>[data.OutputCount];
            long remainingCoefficients = (long)data.ObservationCount * data.OutputCount;
            for (int component = 0; component < numerators.Length; component++) {
                int fixedCount = intercepts?[component] is not null ? 1 : 0;
                numerators[component] = ChebyshevBasis<TPrecision>.FromTotalDegree(data.Dimensions, numeratorMaxDegrees[component],
                    (long)data.ObservationCount + fixedCount, nameof(numeratorMaxDegrees));
                remainingCoefficients -= numerators[component].Count - fixedCount;
            }
            ChebyshevBasis<TPrecision> denominator = ChebyshevBasis<TPrecision>.FromTotalDegree(
                data.Dimensions, denominatorMaxDegree, remainingCoefficients + 1, nameof(denominatorMaxDegree));
            return new(data.Fit(numerators, denominator, intercepts, nameof(intercepts)));
        }

        /// <summary>Fits explicit degree rows from one vector per input variable and one vector per output component.</summary>
        public static VectorRationalChebyshevInterpolation<TPrecision> Fit(Vector<TPrecision>[] xs, Vector<TPrecision>[] ys,
            IReadOnlyList<IReadOnlyList<IReadOnlyList<int>>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), numeratorDegrees, denominatorDegrees, intercepts);

        /// <summary>Fits explicit degree rows from matching observation rows in the input and response matrices.</summary>
        /// <remarks>
        /// Supply one numerator degree list per output component. Each degree row has one entry per input variable.
        /// Supply only nonconstant denominator rows. The all-zero denominator row is prepended automatically.
        /// A nonzero intercept requires an all-zero row in that component's numerator.
        /// </remarks>
        public static VectorRationalChebyshevInterpolation<TPrecision> Fit(Matrix<TPrecision> xs, Matrix<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<IReadOnlyList<int>>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts = null, Vector<TPrecision>? weights = null) =>
            Fit(new ChebyshevFit<TPrecision>.Training(xs, ys, weights), numeratorDegrees, denominatorDegrees, intercepts);

        /// <summary>Fits explicit degree rows using cached observations and Chebyshev terms.</summary>
        public static VectorRationalChebyshevInterpolation<TPrecision> Fit(SumTable<TPrecision> sumTable,
            IReadOnlyList<IReadOnlyList<IReadOnlyList<int>>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            return Fit(sumTable.CaptureWeights(weights), numeratorDegrees, denominatorDegrees, intercepts);
        }

        private static VectorRationalChebyshevInterpolation<TPrecision> Fit(ChebyshevFit<TPrecision>.Training data,
            IReadOnlyList<IReadOnlyList<IReadOnlyList<int>>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts) {
            ValidateComponentCounts(data.OutputCount, numeratorDegrees, nameof(numeratorDegrees), intercepts);
            ChebyshevBasis<TPrecision>[] numerators = new ChebyshevBasis<TPrecision>[data.OutputCount];
            for (int component = 0; component < numerators.Length; component++) {
                numerators[component] = ChebyshevBasis<TPrecision>.FromDegrees(data.Dimensions, numeratorDegrees[component], nameof(numeratorDegrees));
            }
            ChebyshevBasis<TPrecision> denominator = ChebyshevBasis<TPrecision>.FromDegrees(
                data.Dimensions, denominatorDegrees, nameof(denominatorDegrees), implicitConstant: true);
            return new(data.Fit(numerators, denominator, intercepts, nameof(intercepts)));
        }

        private static void ValidateComponentCounts<T>(int outputCount, IReadOnlyList<T> degrees, string parameterName,
            IReadOnlyList<MultiPrecision<TPrecision>?>? intercepts) {
            ArgumentNullException.ThrowIfNull(degrees, parameterName);
            if (degrees.Count != outputCount) {
                throw new ArgumentException("Expected one numerator specification per output component.", parameterName);
            }
            if (intercepts is not null && intercepts.Count != outputCount) {
                throw new ArgumentException("Expected one intercept entry per output component.", nameof(intercepts));
            }
        }

        /// <summary>Evaluates each output component at a single point in the original coordinates.</summary>
        public Vector<TPrecision> Predict(Vector<TPrecision> xs) => model.PredictVector(xs);

        /// <summary>Returns one prediction per observation row and one column per output component.</summary>
        public Matrix<TPrecision> Predict(Matrix<TPrecision> xs) => model.PredictVectors(xs);
    }
}
