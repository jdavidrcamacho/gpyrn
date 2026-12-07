# Model description

For output \(i\), a Gaussian process regression network uses

\[
y_i(t) = \sum_{j=1}^{Q} W_{ij}(t) f_j(t) + \epsilon_i(t) + m_i(t),
\]

where the nodes \(f_j\) and weights \(W_{ij}\) have independent Gaussian
process priors. The observational term is Gaussian with variance equal to the
reported measurement variance plus the squared output jitter.

The implementation uses the mean-field updates of
[Nguyen & Bonilla (2013)](https://proceedings.mlr.press/v31/nguyen13b.html).
At prediction time it integrates each latent conditional GP over the fitted
variational marginal. For one node and weight, the product variance is

\[
E[W]^2 V[f] + V[W]\left(V[f] + E[f]^2\right).
\]

These contributions are summed over nodes. Output jitter is added once after
that sum, as in [Camacho, Faria & Viana
(2023)](https://doi.org/10.1093/mnras/stac3727).

Kernel amplitudes and noise parameters are standard deviations and therefore
enter covariance matrices quadratically. White noise contributes only to an
auto-covariance diagonal; it is zero in training-to-prediction
cross-covariances.

The harmonic-periodic kernels evaluate explicit finite Fourier feature sums.
This is algebraically equivalent to their trigonometric closed form but avoids
the removable singularities at integer multiples of the period.
