using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionChebyshevInterpolation {
    /// <summary>Caches Chebyshev basis values and weighted moments for fixed observations.</summary>
    /// <remarks>Fits can share a table concurrently. Each fit captures its weights and normalization when it starts.</remarks>
    public sealed class SumTable<TPrecision> where TPrecision : struct, IConstant {
        private readonly Matrix<TPrecision> xs;
        private readonly Vector<TPrecision>[] ys;
        private readonly Lock weightLock = new();
        private Vector<TPrecision>? weights;
        private Lazy<ChebyshevFit<TPrecision>.Training> defaultTraining;

        /// <summary>Copies observations of one input variable and one response.</summary>
        public SumTable(Vector<TPrecision> x, Vector<TPrecision> y) : this([x], y) { }

        /// <summary>Copies observations from one vector per input variable and a scalar response vector.</summary>
        public SumTable(Vector<TPrecision>[] xs, Vector<TPrecision> ys)
            : this(ChebyshevFit<TPrecision>.FromColumns(xs, ys), ys) { }

        /// <summary>Copies observations from a matrix with one input variable per column and a scalar response vector.</summary>
        public SumTable(Matrix<TPrecision> xs, Vector<TPrecision> ys)
            : this(xs, ChebyshevFit<TPrecision>.Training.SingleResponse(ys)) { }

        /// <summary>Copies observations from corresponding input and response matrix rows.</summary>
        public SumTable(Matrix<TPrecision> xs, Matrix<TPrecision> ys)
            : this(xs, ChebyshevFit<TPrecision>.Training.ResponseColumns(ys)) { }

        /// <summary>Copies observations from one vector per input variable and one vector per response component.</summary>
        public SumTable(Vector<TPrecision>[] xs, Vector<TPrecision>[] ys)
            : this(ChebyshevFit<TPrecision>.FromColumns(xs, ChebyshevFit<TPrecision>.Training.ResponseRowCount(ys)), ys) { }

        private SumTable(Matrix<TPrecision> xs, Vector<TPrecision>[] ys) {
            ChebyshevFit<TPrecision>.Training.ValidateShape(xs, ys);
            this.xs = xs.Copy();
            this.ys = Array.ConvertAll(ys, response => response.Copy());
            defaultTraining = Prepare(null, null);
        }

        /// <summary>The number of input variables.</summary>
        public int FeatureCount => xs.Columns;

        /// <summary>The total number of observations, including zero-weight observations.</summary>
        public int ObservationCount => xs.Rows;

        /// <summary>The number of response components.</summary>
        public int OutputCount => ys.Length;

        /// <summary>The default observation weights, or null for unit weights.</summary>
        /// <remarks>Changing the weights clears the weighted caches. Basis values are reused if the positive-weight rows stay the same.</remarks>
        public Vector<TPrecision>? W {
            get {
                lock (weightLock) {
                    return weights?.Copy();
                }
            }
            set {
                Vector<TPrecision>? copy = CopyWeights(value);
                if (copy is not null) {
                    bool anyPositive = false;
                    for (int row = 0; row < copy.Dim; row++) {
                        MultiPrecision<TPrecision> weight = copy[row];
                        if (weight is null || !MultiPrecision<TPrecision>.IsFinite(weight) || weight < 0) {
                            throw new ArgumentException("Weights must be finite and nonnegative.", nameof(value));
                        }
                        anyPositive |= weight > 0;
                    }
                    if (!anyPositive) {
                        throw new ArgumentException("At least one observation must have positive weight.", nameof(value));
                    }
                }
                lock (weightLock) {
                    ChebyshevFit<TPrecision>.Training? previous = defaultTraining.IsValueCreated ? defaultTraining.Value : null;
                    weights = copy;
                    defaultTraining = Prepare(copy, previous);
                }
            }
        }

        /// <summary>Returns the weighted sum of a Chebyshev product times a power of the first response.</summary>
        public MultiPrecision<TPrecision> this[IReadOnlyList<int> degrees, int responsePower] => GetMoment(degrees, 0, responsePower);

        /// <summary>Returns the weighted sum of a Chebyshev product times a power of the specified response component.</summary>
        public MultiPrecision<TPrecision> GetMoment(IReadOnlyList<int> degrees, int responseComponent, int responsePower) {
            ArgumentNullException.ThrowIfNull(degrees);
            ArgumentOutOfRangeException.ThrowIfNegative(responseComponent);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(responseComponent, OutputCount);
            ArgumentOutOfRangeException.ThrowIfNegative(responsePower);
            int[] row = degrees.ToArray();
            if (row.Length != FeatureCount || row.Any(degree => degree < 0)) {
                throw new ArgumentException("Expected one nonnegative degree per input variable.", nameof(degrees));
            }
            return CaptureWeights(null).GetMoment(row, responsePower == 0 ? 0 : responseComponent, responsePower);
        }

        internal ChebyshevFit<TPrecision>.Training CaptureWeights(Vector<TPrecision>? weights, bool scalar = false) {
            if (scalar && OutputCount != 1) {
                throw new ArgumentException("This fit requires a sum table with one response component.", "sumTable");
            }
            Lazy<ChebyshevFit<TPrecision>.Training> snapshot;
            lock (weightLock) {
                snapshot = defaultTraining;
            }
            if (weights is null) {
                return snapshot.Value;
            }
            return Prepare(CopyWeights(weights), snapshot.IsValueCreated ? snapshot.Value : null).Value;
        }

        private Lazy<ChebyshevFit<TPrecision>.Training> Prepare(Vector<TPrecision>? weights, ChebyshevFit<TPrecision>.Training? previous) =>
            new(() => new(xs, ys, weights, cacheBasis: true, previous));

        private Vector<TPrecision>? CopyWeights(Vector<TPrecision>? weights) {
            if (weights is not null && weights.Dim != ObservationCount) {
                throw new ArgumentException("Expected one weight per observation.", nameof(weights));
            }
            return weights?.Copy();
        }
    }
}
