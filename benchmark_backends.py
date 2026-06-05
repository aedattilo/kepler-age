"""
Benchmark summary network forward pass and training step speed.

Run once per backend to compare:

    KERAS_BACKEND=tensorflow python benchmark_backends.py
    KERAS_BACKEND=jax         python benchmark_backends.py

Output is printed to stdout for easy comparison.
"""

import os
import sys
import time

import numpy as np

# Must be set before keras import
backend = os.environ.get("KERAS_BACKEND", "tensorflow")
os.environ["KERAS_BACKEND"] = backend

import keras  # noqa: E402

N_PERIOD = 15
N_RADIUS = 15
N_RP_BINS = 16
COMP_SHAPE = (N_PERIOD, N_RADIUS)
COMP_SIZE = N_PERIOD * N_RADIUS

N_WARMUP = 5
N_TIMED = 50
BATCH_SIZES = [32, 256, 1024]


def _make_inputs(batch, planet_size, seed=0):
    rng = np.random.default_rng(seed)
    total = planet_size + 2 * COMP_SIZE + 2
    data = rng.uniform(0.0, 1.0, size=(batch, total)).astype(np.float32)
    data[:, :planet_size] = np.abs(np.round(rng.uniform(0, 10, (batch, planet_size))))
    data[:, -2] = rng.integers(1000, 90000, size=batch)
    data[:, -1] = rng.integers(0, 3000, size=batch)
    data[:, planet_size : planet_size + 2 * COMP_SIZE] = rng.uniform(
        0.01, 1.0, size=(batch, 2 * COMP_SIZE)
    )
    return data.astype(np.float32)


def _load_rp_bin_edges():
    import json
    with open(os.path.join(os.path.dirname(__file__), "model_configs.json")) as f:
        cfg = json.load(f)
    return np.array(cfg["rp_bin_edges"]["fine"])


def _time_forward(net, inputs, n_warmup, n_timed):
    for _ in range(n_warmup):
        _ = net(inputs, training=False)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        _ = net(inputs, training=False)
    return (time.perf_counter() - t0) / n_timed * 1000  # ms/call


def main():
    if backend == "jax":
        from summary_network_jax import SummaryEncoderDense
    else:
        from summary_network import SummaryEncoderDense

    rp_bin_edges = _load_rp_bin_edges()
    comp_rad_bins = np.linspace(0.5, 4.5, N_RADIUS + 1)

    net = SummaryEncoderDense(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=comp_rad_bins,
        planet_shape=N_RP_BINS,
        comp_shape=COMP_SHAPE,
        output_dim=64,
    )

    print(f"\n{'='*55}")
    print(f"  Backend: {backend}")
    print(f"  Network: SummaryEncoderDense (output_dim=64)")
    print(f"  Warmup:  {N_WARMUP} calls  |  Timed: {N_TIMED} calls")
    print(f"{'='*55}")
    print(f"  {'Batch':>8}  {'ms/call':>10}  {'samples/s':>12}")
    print(f"  {'-'*36}")

    for batch in BATCH_SIZES:
        x = _make_inputs(batch, N_RP_BINS)
        # Build on first batch
        if batch == BATCH_SIZES[0]:
            net(x)
        ms = _time_forward(net, x, N_WARMUP, N_TIMED)
        throughput = batch / (ms / 1000)
        print(f"  {batch:>8}  {ms:>10.2f}  {throughput:>12,.0f}")

    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
