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

## Mean-field inference

Each node and weight has its own Gaussian factor with full covariance across
training times. A sweep updates nodes and then weights, using the latest
means of other factors. For each factor the prior trace is
\(\operatorname{tr}(K^{-1}S)\) with its own prior and posterior covariances.

Weight kernels are supplied in node-major order, with all outputs of the
first node first. Stored latent arrays group the nodes in row zero and the
weights for output \(i\) in row \(i+1\), using zero-based output indices.

The expected squared residual includes the full product variance above.
In particular, \(V[W]V[f]\) follows from the trace term in equation (8) of
the [supplement](https://proceedings.mlr.press/v31/nguyen13b-supp.pdf#page=4).
It drops out of the printed equation (9) and the main paper's equation (14).
Omitting it would overestimate the bound.

For prediction, let \(B=K^{-1}K_{X*}\). The latent predictive covariance is
\(K_{**}-K_{*X}B+B^T S B\). Both fitting and conditioning add \(10^{-6}I\)
to the training kernel. This regularization is separate from output jitter.

`calculate_elbo` returns the covariance diagonals for restarting inference.
The latest fit also retains `model.variational_covariance` with shape
`(P + 1, Q, N, N)`. Prediction uses it automatically when given the latest
means and diagonals. To reproduce the uncertainty on a fresh model, save
the means and full covariance together and pass the full array as `var`
to `predict_from_variational_parameters` with the same model parameters.
With only saved diagonals, prediction assumes zero covariance between times.

## Nonparametric inference

The experimental mixture has equally weighted Gaussian components. For
component \(k\), `var[k, 0]` is the variance \(v_k\) in \(v_k I\).
The optimizer jointly fits the means and log variances. For each output
and time, the expected squared residual is

\[
\left(y-m-\sum_j \mu_{W_j}\mu_{f_j}\right)^2
+ v_k\sum_j(\mu_{W_j}^2+\mu_{f_j}^2)+Qv_k^2.
\]

This per-observation form avoids counting weight means once more per output
in equation (22) of [Nguyen and Bonilla](https://proceedings.mlr.press/v31/nguyen13b.pdf#page=5).
Each observation uses its own noise variance. The Gaussian normalization
is included once per observation in each component before averaging.
The objective adds the entropy lower bound from equation (24) to the
average expected log joint, evaluating Gaussian overlaps in log space.
