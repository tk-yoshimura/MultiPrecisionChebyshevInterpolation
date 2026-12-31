using MultiPrecision;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>Caches a QR-compressed weighted design for repeated linear-combination rational fits.</summary>
    /// <remarks>
    /// Observations are enumerated once. The resulting table can be shared by concurrent fits at any degree
    /// up to the corresponding numerator or denominator maximum supplied when constructing it.
    /// </remarks>
    public sealed class LinearCombinationChebyshevSumTable<TPrecision> where TPrecision : struct, IConstant {
        internal LinearCombinationRationalChebyshevInterpolation<TPrecision>.PreparedSystem System { get; }

        /// <summary>Builds a table of weighted equations at the largest degrees to be fitted.</summary>
        public LinearCombinationChebyshevSumTable(IEnumerable<LinearCombinationChebyshevObservation<TPrecision>> observations,
            int dimensions, IReadOnlyList<int> numeratorMaxDegrees, int denominatorMaxDegree, Action<long>? reportProgress = null) {
            System = LinearCombinationRationalChebyshevInterpolation<TPrecision>.Prepare(
                observations, dimensions, numeratorMaxDegrees, denominatorMaxDegree, reportProgress, reusable: true);
            FeatureCount = dimensions;
        }

        /// <summary>The number of input coordinates.</summary>
        public int FeatureCount { get; }

        /// <summary>The number of positive-weight observations included in the table.</summary>
        public long ObservationCount => System.ObservationCount;
    }
}
