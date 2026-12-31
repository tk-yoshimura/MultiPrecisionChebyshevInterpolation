# MultiPrecisionChebyshevInterpolation

Multivariate polynomial interpolation and rational approximation in a first-kind Chebyshev product basis. The library fits coefficients with multiprecision QR and supports multiple outputs with separate numerators and a shared denominator. 

## Requirement

- .NET 10.0
- [MultiPrecision](https://github.com/tk-yoshimura/MultiPrecision)
- [MultiPrecisionAlgebra](https://github.com/tk-yoshimura/MultiPrecisionAlgebra)

## Install

[Download DLL](https://github.com/tk-yoshimura/MultiPrecisionChebyshevInterpolation/releases)\
[Download Nuget](https://www.nuget.org/packages/tyoshimura.multiprecision.chebyshevinterpolation/)

## Usage

Pass one vector per input variable, or an input matrix with one observation per row. `Fit` maps each variable's observed range to `[-1, 1]` and maps constant axes to zero. `LowerBounds` and `UpperBounds` expose the fitted ranges. Pass coordinates in their original scale to `Predict`.

The optional `weights` vector assigns a finite, nonnegative weight to each observation. Rows with zero weight are omitted from the basis normalization and fit. The remaining equations must determine the fitted coefficients at the working precision.

### Polynomial interpolation

`maxDegree` includes all terms up to the given total degree, including mixed terms. Terms are ordered by increasing total degree, with earlier input variables taking precedence within a degree. `Parameters`, `Degrees`, and `GetTermNames` describe coefficients in the same order.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N8>;

Vector u = new(new Real[] { -1, -1, -1, 0, 0, 1 });
Vector v = new(new Real[] { -1, 0, 1, -1, 0, -1 });
Vector y = 1 + 2 * u - 3 * v + u * u + u * v + v * v;

var model = ChebyshevInterpolation<Pow2.N8>.Fit([u, v], y, maxDegree: 2);
Console.WriteLine(string.Join(", ", model.GetTermNames("u", "v")));
// 1, T1(u), T1(v), T2(u), T1(u) * T1(v), T2(v)
Console.WriteLine(model.Parameters);
Console.WriteLine(model.Predict(new Vector(new Real[] { (Real)1 / 2, (Real)1 / 4 })));
```

To select specific terms, pass `degrees` with one row per term and one nonnegative Chebyshev degree per input variable. For example, `[2, 1]` selects the product `T2(u) * T1(v)` in normalized coordinates. Explicit degree rows retain their order. An all-zero row selects the constant basis term, whose coefficient can be fixed with `intercept`. The fit interpolates for a square, full-rank system and uses weighted least squares when overdetermined.

#### Convert to the monomial basis

`ChebyshevBasisConversion<TPrecision>.ToMonomialBasis` expands Chebyshev polynomials algebraically with multiprecision arithmetic. For a univariate coefficient vector, it returns coefficients of `1, x, x², ...`. For multivariate products, pass the degree rows and coefficients to get monomial exponents and coefficients in increasing total degree.

```csharp
var (powers, coefficients) = ChebyshevBasisConversion<Pow2.N8>.ToMonomialBasis(
    model.Degrees, model.Parameters, model.LowerBounds, model.UpperBounds);
```

With bounds, the result uses the model's original coordinates. Omit the bounds to expand in the normalized Chebyshev coordinates. For a rational model, convert the numerator and denominator separately using their respective degree rows and coefficients.

### Rational approximation

`RationalChebyshevInterpolation` fits `P(x) / Q(x)` by minimizing the weighted squared residuals of `P(x) - y Q(x)`. The coefficient of the constant basis term of `Q` is fixed at one.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N8>;

Vector x = new(new Real[] { -1, (Real)(-1) / 2, 0, (Real)1 / 2, 1 });
Vector y = (2 + 3 * x + 5 * x * x) / (1 + ((Real)1 / 4) * x);

var model = RationalChebyshevInterpolation<Pow2.N8>.Fit([x], y,
    numeratorMaxDegree: 2, denominatorMaxDegree: 1);
Console.WriteLine(model.NumeratorParameters);
Console.WriteLine(model.DenominatorParameters);
```

Use `numeratorDegrees` and `denominatorDegrees` to select different terms for `P` and `Q`. List only nonconstant denominator rows. The all-zero denominator row is prepended, so `DenominatorParameters[0]` is one. An empty denominator list gives `Q(x) = 1`.

### Vector-valued rational approximation

`VectorRationalChebyshevInterpolation` fits one numerator `P_j` per output and a shared denominator `Q`. The same observation weight applies to every component's residual `P_j(x) - y_j Q(x)` in the joint fit. Pass one vector per output, or use matrices whose rows are observations and whose response columns are output components.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N8>;

Vector x = new(new Real[] { -1, 0, 1 });
Vector q = 1 + ((Real)1 / 8) * x + ((Real)1 / 4) * (2 * x * x - 1);
Vector y0 = (3 + 2 * x) / q;
Vector y1 = (-1 + 5 * x) / q;

var model = VectorRationalChebyshevInterpolation<Pow2.N8>.Fit([x], [y0, y1],
    numeratorMaxDegrees: [1, 1], denominatorMaxDegree: 2);
Console.WriteLine(model.NumeratorParameters[0]);
Console.WriteLine(model.NumeratorParameters[1]);
Console.WriteLine(model.DenominatorParameters);
Console.WriteLine(model.Predict(new Vector(new Real[] { (Real)1 / 2 })));
```

For explicit terms, pass one `numeratorDegrees` list per output and a single `denominatorDegrees` list. Each `intercepts` entry can fix the corresponding numerator's constant coefficient. A null entry leaves it free. Predicting a single point returns one vector in output order. Predicting a matrix returns one row per point and one column per output component.

### Reuse a sum table across fits

Create a `SumTable<TPrecision>` from fixed observations and pass it to `Fit` when trying different degrees or terms. Polynomial, rational, and vector-valued rational fits share cached normalized Chebyshev terms and weighted numerator columns. Each fit solves its selected system by multiprecision QR.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionChebyshevInterpolation;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N8>;

Vector x = new(new Real[] { -1, (Real)(-1) / 2, 0, (Real)1 / 2, 1 });
Vector y = (2 + 3 * x + 5 * x * x) / (1 + ((Real)1 / 4) * x);
var table = new SumTable<Pow2.N8>(x, y);

var polynomial = ChebyshevInterpolation<Pow2.N8>.Fit(table, maxDegree: 2);
var rational = RationalChebyshevInterpolation<Pow2.N8>.Fit(table, numeratorMaxDegree: 2, denominatorMaxDegree: 1);
Console.WriteLine(polynomial.Parameters);
Console.WriteLine(rational.DenominatorParameters);
Console.WriteLine(table[[1], 1]); // Weighted sum of T1(x) times y
```

Set `table.W` to change the default weights. The table retains unweighted basis values when the same rows stay active. Passing `weights` to `Fit` applies them only to that fit. The indexer `table[degrees, responsePower]` caches weighted moments of Chebyshev products and powers of the first response. Use `GetMoment` to select another response component.

### Rational approximation with linearly combined numerators

`LinearCombinationRationalChebyshevInterpolation<TPrecision>.Fit` takes a sequence of weighted scalar observations.
Each observation supplies spatial coordinates in `[-1, 1]`, one known multiplier per numerator, and a target.
For example, multipliers `[1, t, t*t]` let three spatial numerators have separate total degrees while sharing a
spatial denominator. The fit minimizes the weighted squared cross-multiplied residual, with the denominator's
constant coefficient fixed at one.

The fitter consumes observations once and reduces successive batches by multiprecision QR. Pass `reportProgress`
to observe the cumulative number of positive-weight equations.
`Degrees` is the shared total-degree term order. Each coefficient vector uses the prefix for its own degree.
Call `CreateEvaluator()` and `SetPoint(...)` to evaluate the denominator and the individual numerators before
combining them with the multipliers at the evaluation point.

For repeated fits, construct a `LinearCombinationChebyshevSumTable<TPrecision>` from the observation sequence and the largest degrees per numerator and denominator. Pass it to `Fit` with any configuration within those degree bounds. The table consumes the sequence once and retains a compact weighted design in QR form, so subsequent fits can select their columns without reading the observations again.

## Licence

[MIT](LICENSE)

## Author

[T. Yoshimura](https://github.com/tk-yoshimura)
