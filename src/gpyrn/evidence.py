"""Bayesian evidence estimators."""

import random
from math import log, sqrt

import numpy as np
import scipy.stats
from scipy.special import logsumexp


# Taken from https://github.com/exord/bayev
def compute_perrakis_estimate(
    marginal_sample,
    lnlikefunc,
    lnpriorfunc,
    nsamples=1000,
    lnlikeargs=(),
    lnpriorargs=(),
    densityestimation="histogram",
    errorestimation=False,
    **kwargs,
):
    """Compute the Perrakis estimate of the Bayesian evidence.

    Args:
        marginal_sample: Marginal posterior sample with shape ``(n, k)``.
        lnlikefunc: Callable that evaluates log likelihoods.
        lnpriorfunc: Callable that evaluates log prior densities.
        nsamples: Number of reshuffled marginal samples to use.
        lnlikeargs: Extra positional arguments for ``lnlikefunc``.
        lnpriorargs: Extra positional arguments for ``lnpriorfunc``.
        densityestimation: Density estimator, one of ``"normal"``, ``"kde"``,
            or ``"histogram"``.
        errorestimation: Whether to estimate the evidence uncertainty.
        **kwargs: Extra options forwarded to :func:`estimate_density`.

    Returns:
        The Perrakis evidence estimate, or ``(estimate, error)`` when
        ``errorestimation`` is true.

    References:
        Perrakis et al. (2014; arXiv:1311.0674).
    """

    def estimate(sample):
        draws = make_marginal_samples(sample, nsamples)
        log_density = np.zeros(len(draws))
        for column in draws.T:
            density = estimate_density(column, method=densityestimation, **kwargs)
            if np.any(density <= 0) or not np.isfinite(density).all():
                raise ValueError("Marginal densities must be positive and finite")
            log_density += np.log(density)
        prior = np.asarray(lnpriorfunc(draws, *lnpriorargs))
        likelihood = np.asarray(lnlikefunc(draws, *lnlikeargs))
        if any(x.shape not in ((), log_density.shape) for x in (prior, likelihood)):
            raise ValueError("Expected one log density per sample")
        return logsumexp(likelihood + prior - log_density) - log(len(draws))

    result = estimate(marginal_sample)
    if not errorestimation:
        return result
    if len(marginal_sample) < 2:
        raise ValueError("At least two samples required for error estimation")
    batches = np.array_split(
        marginal_sample, min(10, max(2, len(marginal_sample) // 2))
    )
    return result, np.std([estimate(batch) for batch in batches])


def estimate_density(x, method="histogram", **kwargs):
    """Estimate density at sample points.

    Args:
        x: One-dimensional sample.
        method: Estimator to use: ``"histogram"``, ``"kde"``, or ``"normal"``.
        **kwargs: Additional estimator options. ``nbins`` controls the number
            of bins for histogram estimation.

    Returns:
        Density estimates at the sample points.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty vector")
    if method in ("normal", "kde") and np.ptp(x) == 0:
        raise ValueError("Density estimation requires nonconstant samples")
    nbins = kwargs.pop("nbins", 100)
    if method == "normal":
        # Approximate each parameter distribution by a normal.
        return scipy.stats.norm.pdf(x, loc=x.mean(), scale=sqrt(x.var()))
    if method == "kde":
        # Approximate each parameter distribution using a gaussian kernel estimation
        return scipy.stats.gaussian_kde(x)(x)
    if method == "histogram":
        # Approximate each parameter distribution based on the histogram
        density, bin_edges = np.histogram(x, nbins, density=True)
        # Find to which bin each element corresponds
        return density[np.searchsorted(bin_edges[1:-1], x, side="right")]
    raise ValueError(f"Unknown density method: {method}")


def make_marginal_samples(joint_samples, nsamples=None):
    """Reshuffle joint posterior samples into marginal samples.

    Args:
        joint_samples: Joint posterior samples with shape ``(n, k)``.
        nsamples: Number of samples to return. If ``None`` or larger than the
            available sample, all samples are used.

    Returns:
        Marginal samples with each parameter independently shuffled.
    """
    joint_samples = np.asarray(joint_samples)
    if joint_samples.ndim != 2 or not joint_samples.size:
        raise ValueError("Expected a nonempty sample matrix")
    if nsamples is None or nsamples > len(joint_samples):
        nsamples = len(joint_samples)
    if nsamples < 1:
        raise ValueError("nsamples must be positive")
    marginal_samples = joint_samples[-nsamples:, :].copy()
    number_parameters = marginal_samples.shape[-1]
    # Reshuffle joint posterior samples to obtain _marginal_ posterior samples
    for parameter_index in range(number_parameters):
        random.shuffle(marginal_samples[:, parameter_index])
    return marginal_samples


def compute_harmonic_mean(
    lnlike_post, posterior_sample=None, lnlikefunc=None, lnlikeargs=(), **kwargs
):
    """Compute the harmonic-mean estimate of the marginal likelihood.

    Args:
        lnlike_post: Log likelihoods evaluated on posterior samples. Pass an
            empty sequence to compute them from ``posterior_sample``.
        posterior_sample: Posterior sample used when ``lnlike_post`` is empty.
        lnlikefunc: Function used to compute log likelihoods.
        lnlikeargs: Extra positional arguments for ``lnlikefunc``.
        **kwargs: Optional ``size`` value controlling the subsample size.

    Returns:
        Harmonic-mean evidence estimate.

    References:
        Kass & Raftery (1995), JASA 90(430), 773-795.
    """
    evaluate = len(lnlike_post) == 0
    if evaluate and (posterior_sample is None or lnlikefunc is None):
        raise ValueError("Provide log likelihoods or samples and a likelihood function")
    sample = np.asarray(posterior_sample if evaluate else lnlike_post)
    size = kwargs.pop("size", len(sample))
    if not 0 < size <= len(sample):
        raise ValueError("Invalid subsample size")
    if size < len(sample):
        sample = sample[np.random.choice(len(sample), size=size, replace=False)]
    values = np.asarray(
        lnlikefunc(sample, *lnlikeargs) if evaluate else sample, dtype=float
    )
    if values.shape != (size,):
        raise ValueError("Expected one log likelihood per sample")
    return log(size) - logsumexp(-values)


def run_harmonic_mean_mc(log_likelihood, nmc, samplesize):
    """Run repeated harmonic-mean estimates on random subsamples."""
    hme = np.zeros(nmc)
    for i in range(nmc):
        hme[i] = compute_harmonic_mean(log_likelihood, size=samplesize)
    return hme


def compute_chib_jeliazkov_estimate(
    posterior_sample,
    lnlikefunc,
    lnpriorfunc,
    param_post,
    nsamples,
    qprob=None,
    lnlikeargs=(),
    lnpriorargs=(),
    lnlike_post=None,
    lnprior_post=None,
):
    """Compute the Chib-Jeliazkov estimate of Bayesian evidence.

    Args:
        posterior_sample: Posterior sample with shape ``(n, k)``.
        lnlikefunc: Function that evaluates log likelihoods.
        lnpriorfunc: Function that evaluates log prior densities.
        param_post: One-dimensional posterior parameter sample used to select
            the fixed point.
        nsamples: Number of proposals to draw.
        qprob: Symmetric random-walk proposal centered at the fixed point,
            with callable pdf and rvs methods.
            When omitted, a multivariate Gaussian proposal is fitted.
        lnlikeargs: Extra positional arguments for ``lnlikefunc``.
        lnpriorargs: Extra positional arguments for ``lnpriorfunc``.
        lnlike_post: Optional precomputed posterior log likelihoods.
        lnprior_post: Optional precomputed posterior log priors.

    Returns:
        Natural logarithm of the estimated Bayesian evidence.

    Raises:
        AttributeError: If ``qprob`` lacks ``pdf`` or ``rvs``.
        TypeError: If ``qprob.pdf`` or ``qprob.rvs`` is not callable.

    References:
        Chib & Jeliazkov (2001), Journal of the American Statistical
        Association, 96(453).
    """
    # Find fixed point on which to estimate posterior ordinate.
    posterior_sample = np.asarray(posterior_sample)
    if posterior_sample.ndim != 2 or not posterior_sample.size or nsamples < 1:
        raise ValueError("Provide a sample matrix and positive proposal count")
    if lnlike_post is None:
        lnlike_post = lnlikefunc(posterior_sample, *lnlikeargs)
    if lnprior_post is None:
        lnprior_post = lnpriorfunc(posterior_sample, *lnpriorargs)
    lnlike_post, lnprior_post = np.asarray(lnlike_post), np.asarray(lnprior_post)
    if (
        lnlike_post.shape != (len(posterior_sample),)
        or lnprior_post.shape != lnlike_post.shape
    ):
        raise ValueError("Expected one log likelihood and prior per sample")
    fp, lnpost0 = get_fixed_point(
        posterior_sample, param_post, lnlike_post, lnprior_post
    )
    # If proposal distribution is not given, define as multivariate Gaussian.
    if qprob is None:
        # Get covariance from posterior sample
        k = np.cov(posterior_sample.T)
        qprob = scipy.stats.multivariate_normal(mean=fp, cov=k, allow_singular=True)
    else:
        # Check that qprob has the necessary attributes
        for method in ("pdf", "rvs"):
            try:
                att = getattr(qprob, method)
            except AttributeError:
                raise AttributeError("qprob does not have method '{}'".format(method))
            if not callable(att):
                raise TypeError("{} method of qprob is not callable".format(method))
    # Compute proposal density in posterior sample
    if hasattr(qprob, "logpdf"):
        q_post = qprob.logpdf(posterior_sample)
    else:
        with np.errstate(divide="ignore"):
            q_post = np.log(qprob.pdf(posterior_sample))
    q_post = np.asarray(q_post).reshape(len(posterior_sample))
    # Compute Metropolis ratio with respect to fixed point over posterior sample
    lnalpha_post = metropolis_ratio(lnprior_post + lnlike_post, lnpost0)
    # Sample from the proposal distribution with respect to fixed point
    proposal_sample = np.asarray(qprob.rvs(nsamples)).reshape(
        nsamples, posterior_sample.shape[1]
    )
    lnprior_prop = np.asarray(
        lnpriorfunc(proposal_sample, *lnpriorargs), dtype=float
    ).reshape(nsamples)
    if np.all(lnprior_prop == -np.inf):
        raise ValueError(
            "All proposal samples have zero prior probability. Increase nsamples."
        )
    # Now compute likelihood only on the samples where prior != 0.
    lnlike_prop = np.full_like(lnprior_prop, -np.inf)
    ind = lnprior_prop != -np.inf
    lnlike_prop[ind] = lnlikefunc(proposal_sample[ind, :], *lnlikeargs)
    # Get Metropolis ratio with respect to fixed point over proposal sample
    lnalpha_prop = metropolis_ratio(lnpost0, lnprior_prop + lnlike_prop)
    # Compute estimate of posterior ordinate (see Eq. 9 from reference)
    num = logsumexp(lnalpha_post + q_post) - log(len(posterior_sample))
    den = logsumexp(lnalpha_prop) - log(len(proposal_sample))
    lnpostord = num - den
    # Return log(Evidence) estimation
    return lnpost0 - lnpostord


def metropolis_ratio(lnpost0, lnpost1):
    """Compute the log Metropolis ratio for two states.

    Args:
        lnpost0: Log posterior for the initial state.
        lnpost1: Log posterior for the proposal state.

    Returns:
        The log Metropolis ratio.

    Raises:
        ValueError: If iterable inputs have different lengths.
    """
    start, end = np.asarray(lnpost0), np.asarray(lnpost1)
    if start.ndim and end.ndim and start.shape != end.shape:
        raise ValueError("lnpost0 and lnpost1 have different shapes.")
    return np.minimum(end - start, 0.0)


def get_fixed_point(
    posterior_samples, param_post, lnlike, lnprior, lnlikeargs=(), lnpriorargs=()
):
    """Find the posterior point used as the fixed point for evidence estimates.

    Args:
        posterior_samples: Posterior samples with shape ``(n, k)``.
        param_post: One-dimensional parameter sample used to choose the median
            fixed point.
        lnlike: Callable or precomputed log-likelihood array.
        lnprior: Callable or precomputed log-prior array.
        lnlikeargs: Extra positional arguments for callable ``lnlike``.
        lnpriorargs: Extra positional arguments for callable ``lnprior``.

    Returns:
        The fixed point and its log posterior value.

    Raises:
        IndexError: If precomputed arrays do not match ``posterior_samples``.
    """
    if param_post is not None:
        # Use median of param_post as fixed point.
        param_post = np.asarray(param_post)
        if param_post.shape != (len(posterior_samples),):
            raise ValueError("Expected one fixed-point coordinate per sample")
        param0 = np.median(param_post)
        # Find argument closest to median.
        ind0 = np.argmin(np.abs(param_post - param0))
        fixed_point = posterior_samples[ind0, :]
        # Compute log(likelihood) at fixed_point
        if hasattr(lnlike, "__iter__"):
            if len(lnlike) != len(posterior_samples):
                raise IndexError(
                    "Number of elements in lnlike array and in "
                    "posterior sample must match."
                )
            lnlike0 = lnlike[ind0]
        else:
            # Evaluate lnlike function at fixed point.
            lnlike0 = lnlike(fixed_point, *lnlikeargs)
        # Compute log(prior) at fixed_point
        if hasattr(lnprior, "__iter__"):
            if len(lnprior) != len(posterior_samples):
                raise IndexError(
                    "Number of elements in lnprior array and in "
                    "posterior sample must match."
                )
            lnprior0 = lnprior[ind0]
        else:
            # Evaluate lnlike function at fixed point.
            lnprior0 = lnprior(fixed_point, *lnpriorargs)
        return fixed_point, lnlike0 + lnprior0
    raise NotImplementedError
