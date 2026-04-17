# BayesFlow / NPE theory notes — 2026-04-17

---

**Q: Can you describe the loss function for the summary network, the inference network, and how they are combined? Where do I define those in the code?**

There is only one loss — the **negative log-likelihood of the true parameters under the normalizing flow**:

```
L = -E[ log q_φ(θ | f_ψ(x)) ]
```

where `f_ψ` is the summary network and `q_φ` is the CouplingFlow. Both sets of parameters (ψ and φ) are optimized jointly by backpropagating this single loss. The summary network has no separate loss — it learns entirely through gradients arriving from the flow.

The CouplingFlow implements this by learning an invertible mapping from a standard normal base distribution to the posterior. At each training step it evaluates how probable the true θ is under the current flow, given the summary embedding of the observation. The `transform="affine"` argument specifies that each coupling layer applies a scale-and-shift transformation.

Where things are defined:

| What | Where |
|---|---|
| Summary network architecture | `summary_network.py` — `SummaryEncoderDense` / `SummaryEncoderGap` |
| Inference network architecture | `occ_model.py` — `bf.networks.CouplingFlow(depth=cf_depth, transform="affine")` |
| How inputs are routed to each network | `occ_model.py` — the `adapter` block |
| The NLL loss itself | **Inside BayesFlow** — never written explicitly |
| Training hyperparameters | `occ_model.py` — `workflow.fit_offline(...)` |
| θ standardization before the flow | `occ_model.py` — `standardize="inference_variables"` in `bf.BasicWorkflow` |

The `standardize` option rescales θ to zero-mean/unit-variance before passing it to the flow, making the flow's job easier. It doesn't change the mathematical loss, just the parameterization.

---

**Q: Okay but what is the likelihood function then?**

This is the key point of simulation-based inference — **there is no likelihood function being evaluated**.

The traditional Bayesian formula is:

```
p(θ|x) ∝ p(x|θ) · p(θ)
```

In MCMC you'd need to evaluate `p(x|θ)` — the probability of observing the planet histogram `x` given parameters `θ` — as a number at every step. For your simulator that's intractable: you can't write down a closed-form expression for the probability of getting exactly those planet counts given those population parameters.

**What NPE does instead**: it draws paired samples (θ, x) from the joint distribution by running the simulator, and trains the flow to directly approximate `p(θ|x)` from those pairs — without ever evaluating `p(x|θ)` as a number.

The NLL loss `-E[log q_φ(θ | f_ψ(x))]` is the log of the **approximate posterior** `q_φ`, not the likelihood. Minimizing it pushes `q_φ` to assign high probability to the true θ that generated x.

**The confusing naming**: `likelihood_fn` in the BayesFlow setup is not evaluating `p(x|θ)`. It's running `ExoplanetSimulator` to *sample* from it. BayesFlow calls it `likelihood_fn` because it plays the role of the sampling step in the generative model, not because it returns a probability.

---

**Q: I am confused. There must be some equation that is being minimized — a chi squared or KL divergence or something. How is a NLL not a likelihood? It's in the name.**

You're right to push back. Here is the precise answer.

**What is actually being minimized** is the expected KL divergence between the true posterior and the flow's approximation:

```
L = E_{x ~ p(x)} [ KL( p(θ|x) || q_φ(θ|x) ) ]
```

averaged over all possible observations x. Minimizing this forces `q_φ` to match the true posterior. You can show mathematically that this is equivalent to:

```
L = -E_{(θ,x) ~ p(θ)p(x|θ)} [ log q_φ(θ | f_ψ(x)) ]
```

The "N" in NLL refers to the log-density of `q_φ` evaluated at the **true θ** — not the likelihood of the data. It asks: *how much probability does the flow currently assign to the true parameters, given this observation?*

The expectation over `p(θ)p(x|θ)` is approximated by drawing mini-batches from the simulator. The gradient never needs to pass through the simulator, only through the flow and summary network.

---

**Q: Can you explain again in simpler terms?**

**What you're trying to do**

You have a planet histogram and you want to know: given this histogram, what are the likely values of w0 (or mu_se, etc.)? That's the posterior — a probability distribution over parameters, given data.

**What the flow learns**

The CouplingFlow takes an observation as input and outputs a probability distribution over parameters. After training, you feed it a real observation and it tells you which parameter values are plausible.

**The loss**

During training you have pairs of (true parameters, simulated observation) from your simulator. At each step you ask the flow: *given this observation, how much probability do you assign to the true parameters that generated it?*

If the flow is good, it assigns high probability to the true parameters. If it assigns low probability, the loss is large and the network updates. The loss is: **−log(probability the flow assigns to the true answer)**.

**Why you never need an explicit likelihood**

Traditional Bayesian methods (MCMC) need to evaluate "how probable is this exact observed histogram under these parameters?" — which is impossible to write down analytically for your simulator.

Here you sidestep that entirely. You only ask "does the flow put high probability on the right parameters?" — and you can evaluate that cheaply because the flow is just a neural network you control. The simulator's only job is to produce realistic (parameter, observation) training pairs.

---

**Q: Okay can you link these ideas to the math though?**

**The three probability distributions**

- `p(θ)` — the **prior**. Your distribution over parameters before seeing data. In code: `prior_fn()` — e.g. w0 ~ Uniform(0.05, 0.95).
- `p(x|θ)` — the **likelihood** (forward model). Given parameters, what observations might you see? In code: `ExoplanetSimulator`. You can sample from it but can't evaluate it as a formula.
- `p(θ|x)` — the **posterior**. Given an observation, what parameters probably generated it? Connected by Bayes: `p(θ|x) ∝ p(x|θ) · p(θ)`. Computing this requires evaluating `p(x|θ)`, which you can't do.

**The flow**

- `q_φ(θ|x)` — the **CouplingFlow**. A neural network approximation to the true posterior `p(θ|x)`. After training, `q_φ ≈ p(θ|x)`.

**The loss**

You want `q_φ` to match `p(θ|x)`. Measure mismatch with KL divergence, average over all observations:

```
L = E_{x} [ KL( p(θ|x) || q_φ(θ|x) ) ]
```

Expanding and dropping terms that don't depend on φ:

```
L = -E_{θ ~ p(θ), x ~ p(x|θ)} [ log q_φ(θ | x) ]
```

That expectation is exactly what your simulator produces. You never need `p(x|θ)` as a formula — it's absorbed into the expectation, estimated by Monte Carlo with simulator draws.

| Intuitive idea | Math |
|---|---|
| "True parameters" | θ drawn from `p(θ)` via `prior_fn()` |
| "Simulated observation" | x drawn from `p(x|θ)` via `ExoplanetSimulator` |
| "The guesser" | `q_φ(θ|x)` — the CouplingFlow |
| "How much probability does the guesser assign to the true answer?" | `log q_φ(θ|x)` |
| "Force the guesser to be right" | Minimize `-E[log q_φ(θ|x)]` |
| "Guesser matches truth" | `q_φ(θ|x) → p(θ|x)`, KL → 0 |

---

**Q: What exactly am I using BayesFlow for? My simulator and summary network don't involve BayesFlow. Could I write the rest without it?**

**What you wrote yourself**: `ExoplanetSimulator`, `SummaryEncoderDense/Gap`, `prior_fn`, `meta_fn`, `likelihood_fn`. None of this touches BayesFlow.

**What BayesFlow provides**:

| Component | What it does | Easy to replace? |
|---|---|---|
| `bf.make_simulator` | Chains prior/meta/likelihood into one object | Yes — just a Python function |
| `bf.adapters.Adapter` | Concatenates inputs, renames keys, converts dtypes | Yes — just numpy ops |
| `bf.networks.CouplingFlow` | The normalizing flow — implements bijective layers and computes `log q_φ(θ|x)` | No — non-trivial |
| `bf.BasicWorkflow` | Wires summary net + flow together, runs training loop | Moderate — standard Keras |
| `workflow.sample(...)` | Draws posterior samples by running the flow backwards | No — requires the flow inverse |

The irreplaceable part is `CouplingFlow`. The training loop is essentially:

```python
for batch in dataloader:
    summary = summary_net(batch["summary_variables"])
    with tf.GradientTape() as tape:
        loss = -tf.reduce_mean(flow.log_prob(theta, condition=summary))
    grads = tape.gradient(loss, trainable_vars)
    optimizer.apply_gradients(zip(grads, trainable_vars))
```

Speed would not be impacted — BayesFlow uses Keras under the hood for all heavy computation.

---

**Q: How difficult is it to write a coupling flow? Could it be done with Keras?**

It's about 100 lines of Keras. The key insight: a **triangular transformation** makes the log-determinant of the Jacobian trivially cheap.

For a 2-parameter example:

```
Split θ into [θ_1, θ_2]

Forward:
    scale, shift = neural_net(θ_1, summary_embedding)
    θ_2' = θ_2 * exp(scale) + shift      # transform only θ_2
    θ_1' = θ_1                            # leave θ_1 alone
    log|det J| = sum(scale)               # trivial because Jacobian is diagonal

Inverse:
    θ_2 = (θ_2' - shift) / exp(scale)    # exact, closed-form
    θ_1 = θ_1'
```

A complete Keras implementation:

```python
import numpy as np
import keras
import tensorflow as tf


class AffineCouplingLayer(keras.Layer):
    def __init__(self, n_params, cond_dim, hidden=64):
        super().__init__()
        self.d1 = n_params // 2
        self.d2 = n_params - self.d1
        self.net = keras.Sequential([
            keras.layers.Dense(hidden, activation="relu"),
            keras.layers.Dense(hidden, activation="relu"),
            keras.layers.Dense(self.d2 * 2),  # outputs scale AND shift
        ])

    def call(self, theta, condition, inverse=False):
        theta_1 = theta[:, : self.d1]
        theta_2 = theta[:, self.d1 :]
        out = self.net(tf.concat([theta_1, condition], axis=-1))
        log_scale, shift = out[:, : self.d2], out[:, self.d2 :]

        if not inverse:
            theta_2_new = theta_2 * tf.exp(log_scale) + shift
            log_det = tf.reduce_sum(log_scale, axis=-1)
            return tf.concat([theta_1, theta_2_new], axis=-1), log_det
        else:
            theta_2_new = (theta_2 - shift) * tf.exp(-log_scale)
            return tf.concat([theta_1, theta_2_new], axis=-1)


class CouplingFlow(keras.Model):
    def __init__(self, n_params, cond_dim, depth=4, hidden=64):
        super().__init__()
        self.n_params = n_params
        self.coupling_layers = [
            AffineCouplingLayer(n_params, cond_dim, hidden) for _ in range(depth)
        ]

    def log_prob(self, theta, condition):
        """Forward: evaluate log q(theta | condition). Used in training."""
        x = theta
        total_log_det = 0.0
        for i, layer in enumerate(self.coupling_layers):
            if i % 2 == 1:
                x = tf.concat([x[:, self.n_params // 2:], x[:, : self.n_params // 2]], axis=-1)
            x, log_det = layer(x, condition)
            total_log_det += log_det
        log_p_z = -0.5 * tf.reduce_sum(x**2, axis=-1) - 0.5 * self.n_params * np.log(2 * np.pi)
        return log_p_z + total_log_det

    def sample(self, condition, n_samples):
        """Reverse: draw samples from q(theta | condition)."""
        z = tf.random.normal([n_samples, self.n_params])
        x = z
        for i, layer in enumerate(reversed(self.coupling_layers)):
            depth = len(self.coupling_layers)
            if (depth - 1 - i) % 2 == 1:
                x = tf.concat([x[:, self.n_params // 2:], x[:, : self.n_params // 2]], axis=-1)
            x = layer(x, condition, inverse=True)
        return x
```

BayesFlow adds: handling of 1-parameter models, tanh on scale to prevent explosion, spline transforms as an alternative to affine, and training loop plumbing. The math is identical.

---

**Q: Doesn't KL divergence have another factor of p(x)?**

Yes. The full expansion:

```
L = ∫ p(x) ∫ p(θ|x) · [ log p(θ|x) - log q(θ|x) ] dθ dx
```

Split into two terms:

```
L = ∫∫ p(x) p(θ|x) · log p(θ|x) dθ dx  —  ∫∫ p(x) p(θ|x) · log q(θ|x) dθ dx
```

The first term has no q in it — it's the entropy of the true posterior, a constant with respect to training. Dropping it:

```
L ≡ -∫∫ p(x) p(θ|x) · log q(θ|x) dθ dx
```

Now: `p(x) · p(θ|x) = p(θ, x) = p(θ) · p(x|θ)`. So:

```
L = -E_{θ ~ p(θ),  x ~ p(x|θ)} [ log q(θ|x) ]
```

The `p(θ|x)` factor hasn't disappeared — it got rewritten as the joint `p(θ, x)`, which factors as `p(θ) · p(x|θ)`. That's the form you can estimate by sampling from the simulator.

---

**Q: Where is the p(θ|x) factor in `loss = -tf.reduce_mean(flow.log_prob(theta_batch, summary_batch))`?**

`flow.log_prob` computes `log q(θ|x)` for each pair in the batch. The `p(θ|x)` factor is implicit in **where the batch comes from** — the (θ, x) pairs are drawn from the simulator, which samples from `p(θ) p(x|θ) = p(θ, x)`. The expectation over `p(θ, x)` is approximated by `tf.reduce_mean` over the batch.

```
-E_{(θ,x) ~ p(θ)p(x|θ)} [ log q(θ|x) ]
        ↑                         ↑
  tf.reduce_mean          flow.log_prob(theta_batch, summary_batch)
  over the batch,
  where each (θ,x)
  came from the simulator
```

The `p(θ|x)` factor doesn't appear as a multiplier anywhere in the code. It showed up in the KL formula as the distribution to average over, and that average is done by Monte Carlo — draw samples from `p(θ, x)` and average. That's the batch.
