"""Hybrid SIR + neural-network transmission model (universal differential equation).

Continuous model (time t in weeks):
    dS/dt = -beta(t) S I
    dI/dt =  beta(t) S I - gamma I
    beta(t) = beta0 * exp( g( f_theta(z(t)) ) ),   g(u) = c * tanh(u / c)
    z(t) = [ S(t), (log I(t) + 9)/3, sin(2 pi w(t)/52.18), cos(2 pi w(t)/52.18) ]
Observation (weekly admissions):
    mu_k = eta * X_k + b,   X_k = incidence in week k
    Y_k ~ NegBin(mean mu_k, size phi)

Discretisation: positivity-preserving exponential Euler with 7 daily sub-steps
per week:
    inc   = S (1 - exp(-beta I dt))
    S'    = S - inc
    I'    = I exp(-gamma dt) + inc
With mechanistic=True the network output is switched off (f == 0) which gives
the purely mechanistic SIR ablation used in the paper.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", False)

GAMMA = 7.0 / 3.0      # recovery rate per week (mean infectious period 3 days)
SUBSTEPS = 7
CLIP = 2.0             # beta multiplier bounded in [e^-2, e^2]
HIDDEN = 16
# Model-development switches (chosen on the 2024-25 tuning season only):
#   FEATURES = "state"    -> z = [S, (log I + 9)/3, sin, cos]   (state + seasonal phase)
#   FEATURES = "seasonal" -> z = [0, 0, sin, cos]               (seasonal phase only)
#   LAM_F                 -> weight of the penalty on the NN output
import os
FEATURES = os.environ.get("HYB_FEATURES", "state")
LAM_F = float(os.environ.get("HYB_LAMF", "0.01"))
#   SHARE_NN = 1 -> one network f_theta shared by all jurisdictions (per restart),
#                   jurisdiction-specific mechanistic parameters
SHARE_NN = os.environ.get("HYB_SHARE", "0") == "1"


def init_mlp(key, sizes=(4, HIDDEN, HIDDEN, 1)):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, (m, n) in zip(keys, zip(sizes[:-1], sizes[1:])):
        w = jax.random.normal(k, (m, n)) * jnp.sqrt(1.0 / m)
        params.append((w, jnp.zeros(n)))
    w, b = params[-1]
    params[-1] = (w * 0.01, b)          # start (almost) mechanistic
    return params


def mlp(params, z):
    h = z
    for w, b in params[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = params[-1]
    return (h @ w + b)[..., 0]


def init_params(key, y):
    """Data-informed initial values for one location; y: (T,) with NaNs allowed."""
    k1, k2 = jax.random.split(key)
    ymax = jnp.nanmax(y)
    ymin = jnp.nanmin(y)
    jit = jax.random.normal(k2, (3,)) * 0.2
    return {
        "a_S0": jnp.array(0.5) + jit[0],                 # S0 = sigmoid(a_S0)
        "log_I0": jnp.log(1e-4) + jit[1],
        "log_beta0": jnp.log(GAMMA * 1.3) + 0.1 * jit[2],
        "log_eta": jnp.log(ymax + 1.0) + jnp.log(10.0),
        "log_b": jnp.log(0.5 * ymin + 1.0),
        "log_phi": jnp.log(20.0),
        "nn": init_mlp(k1),
    }


def simulate(p, woy, mechanistic=False, eps=None):
    """Expected weekly admissions for weeks with week-of-year values woy (T,).

    eps (T,) is an optional additive perturbation of log beta (constant within
    each week); it is zero during training and a Gaussian random walk during
    the forecast period (stochastic forecast closure).
    """
    if eps is None:
        eps = jnp.zeros_like(woy)
    S0 = jax.nn.sigmoid(p["a_S0"])
    I0 = jnp.exp(jnp.clip(p["log_I0"], -25.0, -1.0))
    beta0 = jnp.exp(jnp.clip(p["log_beta0"], jnp.log(0.5), jnp.log(30.0)))
    dt = 1.0 / SUBSTEPS

    def week(carry, we):
        w, e = we
        def day(c, _):
            S, I = c
            st = 1.0 if FEATURES == "state" else 0.0
            z = jnp.stack([st * S, st * (jnp.log(I + 1e-12) + 9.0) / 3.0,
                           jnp.sin(2 * jnp.pi * w / 52.18), jnp.cos(2 * jnp.pi * w / 52.18)])
            f = 0.0 if mechanistic else CLIP * jnp.tanh(mlp(p["nn"], z) / CLIP)
            beta = beta0 * jnp.exp(f + e)
            inc = S * (1.0 - jnp.exp(-beta * I * dt))
            I_new = jnp.clip(I * jnp.exp(-GAMMA * dt) + inc, 1e-12, 1.0)
            # discrete reproduction number: I_new > I  <=>  Rn > 1 (exactly)
            Rn = inc / (I * (1.0 - jnp.exp(-GAMMA * dt)))
            return (S - inc, I_new), (inc, f, Rn)

        (S, I), (inc, f, Rn) = jax.lax.scan(day, carry, None, length=SUBSTEPS)
        return (S, I), (inc.sum(), f.mean(), Rn.mean())

    _, (X, F, Reff) = jax.lax.scan(week, (S0, I0), (woy, eps))
    mu = jnp.exp(jnp.clip(p["log_eta"], -5.0, 25.0)) * X + jnp.exp(jnp.clip(p["log_b"], -10.0, 15.0))
    # Reff: weekly mean of the discrete reproduction number R_n (see paper, Prop. 2)
    return mu, F, Reff


def nb_logpmf(y, mu, phi):
    return (jax.scipy.special.gammaln(y + phi) - jax.scipy.special.gammaln(phi)
            - jax.scipy.special.gammaln(y + 1.0) + phi * jnp.log(phi / (phi + mu))
            + y * jnp.log(mu / (phi + mu) + 1e-30))


def loss_fn(p, y, mask, woy, mechanistic, lam_w=1e-4, lam_f=None):
    lam_f = LAM_F if lam_f is None else lam_f
    mu, F, _ = simulate(p, woy, mechanistic)
    phi = jnp.exp(jnp.clip(p["log_phi"], -3.0, 10.0))
    yz = jnp.where(mask, y, 0.0)
    nll = -jnp.sum(jnp.where(mask, nb_logpmf(yz, mu, phi), 0.0)) / jnp.maximum(mask.sum(), 1)
    l2 = sum(jnp.sum(w ** 2) for w, _ in p["nn"])
    return nll + lam_w * l2 + lam_f * jnp.mean(F ** 2)


@partial(jax.jit, static_argnames=("mechanistic", "steps"))
def fit_batch(keys, Y, woy, mechanistic=False, steps=2000):
    """Fit a batch of independent models. keys: (B,2), Y: (B,T), woy: (T,)."""
    mask = ~jnp.isnan(Y)
    params = jax.vmap(init_params)(keys, Y)
    sched = optax.exponential_decay(0.03, steps, 0.1)
    # skip any update whose gradient is non-finite (robustness to rare overflow)
    opt = optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(10.0), optax.adam(sched)), 10 ** 6)
    state = jax.vmap(opt.init)(params)
    grad = jax.vmap(jax.value_and_grad(loss_fn), in_axes=(0, 0, 0, None, None))

    def step(carry, _):
        params, state = carry
        l, g = grad(params, Y, mask, woy, mechanistic)
        upd, state = jax.vmap(opt.update)(g, state, params)
        return (optax.apply_updates(params, upd), state), l

    (params, _), losses = jax.lax.scan(step, (params, state), None, length=steps)
    final = jax.vmap(loss_fn, in_axes=(0, 0, 0, None, None))(params, Y, mask, woy, mechanistic)
    return params, losses.at[-1].set(final)


@partial(jax.jit, static_argnames=("steps",))
def fit_pooled(keys, Y, woy, steps=2000):
    """Fit S restarts of the pooled model: shared network, per-location mechanistics.

    keys: (S,2); Y: (L,T). Returns parameters flattened to (L*S, ...) in
    location-major order (index l*S + s), and losses with the final per-location
    penalised NLL in losses[-1] (shape (L*S,)).
    """
    L = Y.shape[0]
    S = keys.shape[0]
    mask = ~jnp.isnan(Y)

    def init_one(k):
        kl = jax.random.split(k, L)
        P = jax.vmap(init_params)(kl, Y)
        nn = jax.tree_util.tree_map(lambda a: a[0], P["nn"])
        P = {k2: v for k2, v in P.items() if k2 != "nn"}
        return {"loc": P, "nn": nn}

    def per_loc(q):
        f = lambda pl, y, m: loss_fn({**pl, "nn": q["nn"]}, y, m, woy, False)
        return jax.vmap(f)(q["loc"], Y, mask)

    pooled = lambda q: jnp.mean(per_loc(q))
    params = jax.vmap(init_one)(keys)
    sched = optax.exponential_decay(0.03, steps, 0.1)
    opt = optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(10.0), optax.adam(sched)), 10 ** 6)
    state = jax.vmap(opt.init)(params)
    grad = jax.vmap(jax.value_and_grad(pooled))

    def step(carry, _):
        params, state = carry
        l, g = grad(params)
        upd, state = jax.vmap(opt.update)(g, state, params)
        return (optax.apply_updates(params, upd), state), l

    (params, _), losses = jax.lax.scan(step, (params, state), None, length=steps)
    final = jax.vmap(per_loc)(params)                      # (S, L)
    flat = {k: v.T.reshape(-1) for k, v in params["loc"].items()}     # (L*S,)
    flat["nn"] = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a[None], (L,) + a.shape).reshape((L * S,) + a.shape[1:]), params["nn"])
    return flat, final.T.reshape(1, -1)


@partial(jax.jit, static_argnames=("mechanistic",))
def predict_batch(params, woy_all, mechanistic=False):
    mu, F, R = jax.vmap(simulate, in_axes=(0, None, None))(params, woy_all, mechanistic)
    return mu, F, R, jnp.exp(jnp.clip(params["log_phi"], -3.0, 10.0))


@partial(jax.jit, static_argnames=("mechanistic", "n_train", "n_paths"))
def predict_paths(params, woy_all, key, sigma, n_train, mechanistic=False, n_paths=50):
    """Sample expected-admission paths under the stochastic forecast closure.

    log beta receives eps_k = sum_{j<=k} xi_j, xi_j ~ N(0, sigma^2), for the
    forecast weeks k >= n_train (eps = 0 on the training weeks).
    Returns mu: (B, n_paths, T_all) and phi: (B,).
    """
    B = params["log_phi"].shape[0]
    T = woy_all.shape[0]
    xi = jax.random.normal(key, (B, n_paths, T)) * sigma
    xi = jnp.where(jnp.arange(T) >= n_train, xi, 0.0)
    eps = jnp.cumsum(xi, axis=-1)
    sim = lambda p, e: simulate(p, woy_all, mechanistic, e)[0]
    mu = jax.vmap(lambda p, E: jax.vmap(lambda e: sim(p, e))(E))(params, eps)
    return mu, jnp.exp(jnp.clip(params["log_phi"], -3.0, 10.0))


def member_weights(final_loss, n_obs):
    """Likelihood weights for random-restart members of one location.

    final_loss is the per-observation penalised NLL; the weight of member m is
    proportional to exp(-n_obs * (L_m - min_j L_j)), i.e. the (penalised)
    likelihood ratio to the best restart, so that restarts trapped in poor
    local optima receive negligible weight.
    """
    L = np.asarray(final_loss, dtype=float)
    ok = np.isfinite(L)
    if not ok.any():                      # no usable restart: uniform weights
        return np.full(L.shape, 1.0 / L.size)
    w = np.where(ok, np.exp(-n_obs * (np.where(ok, L, 0.0) - L[ok].min())), 0.0)
    return w / w.sum()


def nb_quantiles(mu, phi, quantiles, weights=None, n_samples=8000, rng=None):
    """Quantiles of a mixture of negative binomials (gamma-Poisson sampling).

    mu: (M, H) means of M mixture components (members x paths); phi: (M,);
    weights: (M,) mixture weights (default uniform).
    Returns an (H, Q) array of predictive quantiles.
    """
    rng = rng or np.random.default_rng(0)
    mu = np.clip(np.nan_to_num(mu, nan=0.0, posinf=1e7), 1e-6, 1e7)   # numerical guard
    M, H = mu.shape
    p = np.full(M, 1.0 / M) if weights is None else weights
    idx = rng.choice(M, size=n_samples, p=p)
    ph = phi[idx][:, None]
    lam = np.minimum(rng.gamma(shape=ph, scale=mu[idx] / ph), 1e8)
    draws = rng.poisson(lam)                                         # (n_samples, H)
    return np.quantile(draws, quantiles, axis=0).T
