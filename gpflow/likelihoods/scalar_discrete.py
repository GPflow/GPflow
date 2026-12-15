# Copyright 2017-2020 The GPflow Contributors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Callable

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from check_shapes import check_shapes, inherit_check_shapes

from .. import logdensities
from ..base import AnyNDArray, MeanAndVariance, Parameter, TensorType
from ..config import default_float
from ..utilities import positive, to_default_int
from .base import ScalarLikelihood
from .utils import inv_probit


class Poisson(ScalarLikelihood):
    r"""
    Poisson likelihood for use with count data, where the rate is given by the (transformed) GP.

    let g(.) be the inverse-link function, then this likelihood represents

    p(yᵢ | fᵢ) = Poisson(yᵢ | g(fᵢ) * binsize)

    Note:binsize
    For use in a Log Gaussian Cox process (doubly stochastic model) where the
    rate function of an inhomogeneous Poisson process is given by a GP.  The
    intractable likelihood can be approximated via a Riemann sum (with bins
    of size 'binsize') and using this Poisson likelihood.
    """

    def __init__(
        self,
        invlink: Callable[[tf.Tensor], tf.Tensor] = tf.exp,
        binsize: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.invlink = invlink
        self.binsize: AnyNDArray = np.array(binsize, dtype=default_float())

    @inherit_check_shapes
    def _scalar_log_prob(self, X: TensorType, F: TensorType, Y: TensorType) -> tf.Tensor:
        return logdensities.poisson(Y, self.invlink(F) * self.binsize)

    @inherit_check_shapes
    def _conditional_variance(self, X: TensorType, F: TensorType) -> tf.Tensor:
        return self.invlink(F) * self.binsize

    @inherit_check_shapes
    def _conditional_mean(self, X: TensorType, F: TensorType) -> tf.Tensor:
        return self.invlink(F) * self.binsize

    @inherit_check_shapes
    def _variational_expectations(
        self, X: TensorType, Fmu: TensorType, Fvar: TensorType, Y: TensorType
    ) -> tf.Tensor:
        if self.invlink is tf.exp:
            return tf.reduce_sum(
                Y * Fmu
                - tf.exp(Fmu + Fvar / 2) * self.binsize
                - tf.math.lgamma(Y + 1)
                + Y * tf.math.log(self.binsize),
                axis=-1,
            )
        return super()._variational_expectations(X, Fmu, Fvar, Y)


class Bernoulli(ScalarLikelihood):
    def __init__(
        self, invlink: Callable[[tf.Tensor], tf.Tensor] = inv_probit, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.invlink = invlink

    @inherit_check_shapes
    def _scalar_log_prob(self, X: TensorType, F: TensorType, Y: TensorType) -> tf.Tensor:
        return logdensities.bernoulli(Y, self.invlink(F))

    @inherit_check_shapes
    def _predict_mean_and_var(
        self, X: TensorType, Fmu: TensorType, Fvar: TensorType
    ) -> MeanAndVariance:
        if self.invlink is inv_probit:
            p = inv_probit(Fmu / tf.sqrt(1 + Fvar))
            return p, p - tf.square(p)
        else:
            # for other invlink, use quadrature
            return super()._predict_mean_and_var(X, Fmu, Fvar)

    @inherit_check_shapes
    def _predict_log_density(
        self, X: TensorType, Fmu: TensorType, Fvar: TensorType, Y: TensorType
    ) -> tf.Tensor:
        p = self.predict_mean_and_var(X, Fmu, Fvar)[0]
        return tf.reduce_sum(logdensities.bernoulli(Y, p), axis=-1)

    @inherit_check_shapes
    def _conditional_mean(self, X: TensorType, F: TensorType) -> tf.Tensor:
        return self.invlink(F)

    @inherit_check_shapes
    def _conditional_variance(self, X: TensorType, F: TensorType) -> tf.Tensor:
        p = self.conditional_mean(X, F)
        return p - (p ** 2)


def _log1mexp(x: tf.Tensor) -> tf.Tensor:
    """
    Compute ``log(1 - exp(x))`` accurately for ``x < 0`` (Maechler, 2012), masking both
    branches of ``tf.where`` so automatic differentiation never evaluates invalid inputs.
    """
    neg_log_2 = tf.cast(-np.log(2.0), x.dtype)
    use_log1p = x < neg_log_2
    x_left = tf.where(use_log1p, x, tf.cast(-1.0, x.dtype))
    x_right = tf.where(use_log1p, tf.cast(-0.5, x.dtype), x)
    return tf.where(
        use_log1p,
        tf.math.log1p(-tf.math.exp(x_left)),
        tf.math.log(-tf.math.expm1(x_right)),
    )


class Ordinal(ScalarLikelihood):
    """
    A likelihood for doing ordinal regression.

    The data are integer values from 0 to k, and the user must specify (k-1)
    'bin edges' which define the points at which the labels switch. Let the bin
    edges be [a₀, a₁, ... aₖ₋₁], then the likelihood is

    p(Y=0|F) = ɸ((a₀ - F) / σ)
    p(Y=1|F) = ɸ((a₁ - F) / σ) - ɸ((a₀ - F) / σ)
    p(Y=2|F) = ɸ((a₂ - F) / σ) - ɸ((a₁ - F) / σ)
    ...
    p(Y=K|F) = 1 - ɸ((aₖ₋₁ - F) / σ)

    where ɸ is the cumulative density function of a Gaussian (the inverse probit
    function) and σ is a parameter to be learned.

    A reference is :cite:t:`chu2005gaussian`.
    """

    @check_shapes(
        "bin_edges: [num_bins_minus_1]",
    )
    def __init__(self, bin_edges: AnyNDArray, **kwargs: Any) -> None:
        """
        bin_edges is a numpy array specifying at which function value the
        output label should switch. If the possible Y values are 0...K, then
        the size of bin_edges should be (K-1).
        """
        super().__init__(**kwargs)
        self.bin_edges = bin_edges
        self.num_bins = bin_edges.size + 1
        self.sigma = Parameter(1.0, transform=positive())

    @inherit_check_shapes
    def _scalar_log_prob(self, X: TensorType, F: TensorType, Y: TensorType) -> tf.Tensor:
        Y = to_default_int(Y)
        scaled_F = F / self.sigma
        dtype = scaled_F.dtype
        scaled_bins = tf.cast(self.bin_edges, dtype) / self.sigma
        zero_pad = tf.zeros((1,), dtype=dtype)
        padded_upper = tf.concat([scaled_bins, zero_pad], axis=0)
        padded_lower = tf.concat([zero_pad, scaled_bins], axis=0)
        z_upper = tf.gather(padded_upper, Y) - scaled_F
        z_lower = tf.gather(padded_lower, Y) - scaled_F

        normal = tfp.distributions.Normal(tf.cast(0.0, dtype), tf.cast(1.0, dtype))
        is_first = tf.equal(Y, 0)
        is_last = tf.equal(Y, self.num_bins - 1)
        is_interior = tf.logical_and(tf.logical_not(is_first), tf.logical_not(is_last))

        log_p_first = normal.log_cdf(z_upper)
        log_p_last = normal.log_cdf(-z_lower)

        # Use Phi(b) - Phi(a) = Phi(-a) - Phi(-b) when both bounds are positive so both
        # log_cdf evaluations stay in the left tail where log_cdf is well-conditioned.
        flip = z_lower > tf.cast(0.0, dtype)
        hi = tf.where(flip, -z_lower, z_upper)
        lo = tf.where(flip, -z_upper, z_lower)
        delta = tf.where(is_interior, normal.log_cdf(lo) - normal.log_cdf(hi), tf.cast(-1.0, dtype))
        log_p_interior = normal.log_cdf(hi) + _log1mexp(delta)

        return tf.where(
            is_first,
            tf.where(is_last, tf.zeros_like(z_upper), log_p_first),
            tf.where(is_last, log_p_last, log_p_interior),
        )

    @check_shapes(
        "F: [batch..., latent_dim]",
        "return: [batch_and_latent_dim, num_bins]",
    )
    def _make_phi(self, F: TensorType) -> tf.Tensor:
        """
        A helper function for making predictions. Constructs a probability
        matrix where each row output the probability of the corresponding
        label, and the rows match the entries of F.

        Note that a matrix of F values is flattened.
        """
        scaled_F = tf.reshape(F, (-1, 1)) / self.sigma
        dtype = scaled_F.dtype
        scaled_bins = tf.cast(self.bin_edges, dtype) / self.sigma
        normal = tfp.distributions.Normal(tf.cast(0.0, dtype), tf.cast(1.0, dtype))
        cdf = normal.cdf(scaled_bins - scaled_F)
        batch_size = tf.shape(scaled_F)[0]
        zeros = tf.zeros((batch_size, 1), dtype=dtype)
        ones = tf.ones((batch_size, 1), dtype=dtype)
        return tf.concat([cdf, ones], axis=1) - tf.concat([zeros, cdf], axis=1)

    @inherit_check_shapes
    def _conditional_mean(self, X: TensorType, F: TensorType) -> tf.Tensor:
        phi = self._make_phi(F)
        Ys = tf.reshape(tf.cast(tf.range(self.num_bins), phi.dtype), (-1, 1))
        return tf.reshape(tf.linalg.matmul(phi, Ys), tf.shape(F))

    @inherit_check_shapes
    def _conditional_variance(self, X: TensorType, F: TensorType) -> tf.Tensor:
        phi = self._make_phi(F)
        Ys = tf.reshape(tf.cast(tf.range(self.num_bins), phi.dtype), (-1, 1))
        E_y = phi @ Ys
        return tf.reshape(
            tf.reduce_sum(phi * tf.square(tf.transpose(Ys) - E_y), axis=-1),
            tf.shape(F),
        )
