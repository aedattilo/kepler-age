"""
Backend-agnostic summary networks for BayesFlow NPE.

Identical architectures to summary_network.py but uses keras.ops instead of
tf.* ops, making it compatible with JAX, PyTorch, and TensorFlow backends.

Set KERAS_BACKEND=jax before importing for JAX-accelerated training:

    export KERAS_BACKEND=jax
    python train_jax.py ...

Key differences from summary_network.py:
  - No tensorflow import
  - All tensor ops use keras.ops (backend-agnostic)
  - resample_to_bins computes interpolation indices as static numpy arrays at
    call time (avoids dynamic shape tracing — important for JAX JIT)
  - Reshape uses -1 instead of a dynamic batch_size tensor
  - Smooth kernel stored as np.ndarray; applied via keras.ops.conv
"""

import numpy as np
import keras
import bayesflow as bf


def _resample_to_bins(comp, comp_bin_edges, target_bin_edges):
    """
    Log-space linear interpolation from comp bins to target bins.

    comp: (batch, n_comp_bins)
    returns: (batch, n_target_bins)

    All index computation is done in static numpy so JAX can trace through
    the gather without needing to recompute indices each call.
    """
    comp = keras.ops.cast(comp, "float32")

    comp_centers = (0.5 * (comp_bin_edges[:-1] + comp_bin_edges[1:])).astype(np.float32)
    target_centers = (0.5 * (target_bin_edges[:-1] + target_bin_edges[1:])).astype(
        np.float32
    )

    comp_log = np.log(comp_centers)
    target_log = np.log(target_centers)

    n_bins = float(len(comp_log))
    t = (target_log - comp_log[0]) / (comp_log[-1] - comp_log[0]) * (n_bins - 1)

    n_comp = len(comp_centers)
    idx_left = np.clip(np.floor(t).astype(np.int32), 0, n_comp - 1)
    idx_right = np.clip(idx_left + 1, 0, n_comp - 1)
    w = (t - np.floor(t)).reshape(1, -1).astype(np.float32)  # (1, n_target_bins)

    y_left = keras.ops.take(comp, idx_left, axis=1)
    y_right = keras.ops.take(comp, idx_right, axis=1)
    return (1.0 - w) * y_left + w * y_right


@keras.saving.register_keras_serializable(package="BayesFlow")
class SummaryEncoder(bf.networks.SummaryNetwork):

    def __init__(
        self,
        planet_rad_bins,
        comp_rad_bins,
        planet_shape,
        comp_shape,
        output_dim=64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.planet_rad_bins = np.array(planet_rad_bins)
        self.comp_rad_bins = np.array(comp_rad_bins)

        self.planet_shape = planet_shape
        self.comp_shape = tuple(comp_shape)

        self.planet_size = int(np.prod(self.planet_shape))
        self.comp_size = int(np.prod(self.comp_shape))

        self.output_dim = output_dim

        self._build_layers()

    def _build_layers(self):
        self.planet_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
        ]
        self.planet_pool = keras.layers.Flatten()

        self.idem_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]
        self.idem_pool = keras.layers.Flatten()

        self.rate_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]
        self.rate_pool = keras.layers.Flatten()

        self.comp_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]
        self.comp_pool = keras.layers.Flatten()

        self.corrected_rate_layers = [
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]
        self.nstar_layers = [
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]
        self.nplanet_layers = [
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]

        # Fixed Gaussian smoothing kernel (non-trainable, stored as numpy)
        _k = np.arange(5, dtype=np.float32) - 2.0
        _gauss = np.exp(-0.5 * _k**2)
        _gauss /= _gauss.sum()
        self._smooth_kernel = _gauss.reshape(5, 1, 1).astype(np.float32)

        self.combined = keras.layers.Concatenate()
        self.final_mlp = [
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(self.output_dim, activation="tanh"),
        ]

    def call(self, summary_variables, training=True, **kwargs):
        n_period = float(self.comp_shape[0])

        x_planets_raw = keras.ops.abs(summary_variables[:, : self.planet_size])
        x_planets = keras.ops.log1p(x_planets_raw)

        i_end = self.planet_size + self.comp_size
        x_comp_flat = summary_variables[:, self.planet_size : i_end]
        x_comp = keras.ops.reshape(x_comp_flat, (-1,) + self.comp_shape + (1,))
        comp_r = keras.ops.squeeze(keras.ops.sum(x_comp, axis=1) / n_period, axis=-1)
        comp_r_resampled = _resample_to_bins(
            comp_r, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_expanded = keras.ops.expand_dims(comp_r_resampled, -1)

        j_end = i_end + self.comp_size
        x_comp_err_flat = summary_variables[:, i_end:j_end]
        x_comp_err = keras.ops.reshape(x_comp_err_flat, (-1,) + self.comp_shape + (1,))
        comp_r_err = keras.ops.squeeze(
            keras.ops.sum(x_comp_err, axis=1) / n_period, axis=-1
        )
        comp_r_err_resampled = _resample_to_bins(
            comp_r_err, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_err_expanded = keras.ops.expand_dims(comp_r_err_resampled, -1)

        n_stars_raw = (
            keras.ops.cast(summary_variables[:, j_end : j_end + 1], "float32") + 1.0
        )
        n_stars = keras.ops.log(n_stars_raw + 1.0)

        n_planets = keras.ops.cast(
            summary_variables[:, j_end + 1 : j_end + 2], "float32"
        )
        n_planets = keras.ops.log(n_planets + 1.0)

        x_planets = keras.ops.expand_dims(x_planets, -1)
        x_planets_raw = keras.ops.expand_dims(x_planets_raw, -1)
        idem = keras.ops.log1p(x_planets_raw / (comp_expanded + 1e-6))
        planets_anscombe = 2.0 * keras.ops.sqrt(x_planets_raw + 0.375)
        planets_uncertainty = 1.0 / keras.ops.sqrt(x_planets_raw + 1.0)
        planets_smooth = keras.ops.conv(
            x_planets_raw, self._smooth_kernel, strides=1, padding="same"
        )
        planets_residual = x_planets_raw - planets_smooth
        planets = keras.ops.concatenate(
            [
                planets_anscombe,
                x_planets,
                planets_uncertainty,
                planets_smooth,
                planets_residual,
            ],
            axis=-1,
        )

        for layer in self.planet_conv:
            planets = layer(planets)
        planet_summary = self.planet_pool(planets)

        for layer in self.idem_conv:
            idem = layer(idem)
        idem_summary = self.idem_pool(idem)

        n_stars_expand = keras.ops.expand_dims(n_stars_raw, -1)
        rate_per_star = x_planets_raw / (n_stars_expand + 1.0)
        rate_per_star = keras.ops.log1p(rate_per_star * 1e4)
        for layer in self.rate_conv:
            rate_per_star = layer(rate_per_star)
        rate_summary = self.rate_pool(rate_per_star)

        # Completeness-corrected total rate: sum(counts / completeness) / n_stars
        # This gives the network a direct estimate of occ_rate
        corrected_rate = keras.ops.sum(
            x_planets_raw[..., 0] / (comp_r_resampled + 1e-6), axis=-1, keepdims=True
        ) / (n_stars_raw + 1.0)
        corrected_rate = keras.ops.log1p(corrected_rate)
        for layer in self.corrected_rate_layers:
            corrected_rate = layer(corrected_rate)

        comp = keras.ops.concatenate([comp_expanded, comp_err_expanded], axis=-1)
        for layer in self.comp_conv:
            comp = layer(comp)
        comp_summary = self.comp_pool(comp)

        for layer in self.nstar_layers:
            n_stars = layer(n_stars)
        for layer in self.nplanet_layers:
            n_planets = layer(n_planets)

        combined = self.combined(
            [
                planet_summary,
                comp_summary,
                idem_summary,
                rate_summary,
                corrected_rate,
                n_stars,
                n_planets,
            ]
        )

        x = combined
        for layer in self.final_mlp:
            x = layer(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "planet_rad_bins": self.planet_rad_bins.tolist(),
                "comp_rad_bins": self.comp_rad_bins.tolist(),
                "planet_shape": self.planet_shape,
                "comp_shape": self.comp_shape,
                "output_dim": self.output_dim,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@keras.saving.register_keras_serializable(package="BayesFlow")
class SummaryEncoderDense(bf.networks.SummaryNetwork):
    """
    Dense-layer version of SummaryEncoder. Backend-agnostic (keras.ops only).
    Architecturally identical to summary_network.SummaryEncoderDense.
    """

    def __init__(
        self,
        planet_rad_bins,
        comp_rad_bins,
        planet_shape,
        comp_shape,
        output_dim=64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.planet_rad_bins = np.array(planet_rad_bins)
        self.comp_rad_bins = np.array(comp_rad_bins)
        self.planet_shape = planet_shape
        self.comp_shape = tuple(comp_shape)
        self.planet_size = int(np.prod(self.planet_shape))
        self.comp_size = int(np.prod(self.comp_shape))
        self.output_dim = output_dim
        self._build_layers()

    def _build_layers(self):
        self.planet_net = [
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
        ]
        self.comp_net = [
            keras.layers.Flatten(),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
        ]
        self.corrected_rate_layers = [
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]
        self.combined = keras.layers.Concatenate()
        self.layer_norm = keras.layers.LayerNormalization()
        self.final_mlp = [
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(self.output_dim, activation="tanh"),
        ]

    def call(self, summary_variables, training=True, **kwargs):
        n_period = float(self.comp_shape[0])

        x_planets_raw = keras.ops.abs(summary_variables[:, : self.planet_size])

        i_end = self.planet_size + self.comp_size
        x_comp_flat = summary_variables[:, self.planet_size : i_end]
        x_comp = keras.ops.reshape(x_comp_flat, (-1,) + self.comp_shape + (1,))
        comp_r = keras.ops.squeeze(keras.ops.sum(x_comp, axis=1) / n_period, axis=-1)
        comp_r_resampled = _resample_to_bins(
            comp_r, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_expanded = keras.ops.expand_dims(comp_r_resampled, -1)

        j_end = i_end + self.comp_size
        x_comp_err_flat = summary_variables[:, i_end:j_end]
        x_comp_err = keras.ops.reshape(x_comp_err_flat, (-1,) + self.comp_shape + (1,))
        comp_r_err = keras.ops.squeeze(
            keras.ops.sum(x_comp_err, axis=1) / n_period, axis=-1
        )
        comp_r_err_resampled = _resample_to_bins(
            comp_r_err, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_err_expanded = keras.ops.expand_dims(comp_r_err_resampled, -1)

        n_stars_raw = keras.ops.cast(summary_variables[:, j_end : j_end + 1], "float32")
        n_stars = keras.ops.log(n_stars_raw + 1.0)

        n_planets = keras.ops.cast(
            summary_variables[:, j_end + 1 : j_end + 2], "float32"
        )
        n_planets = keras.ops.log(n_planets + 1.0)

        x_planets_raw = keras.ops.expand_dims(x_planets_raw, -1)
        n_stars_expanded = keras.ops.reshape(n_stars_raw, (-1, 1, 1))
        x_rate = x_planets_raw / (n_stars_expanded + 1.0)
        planets_anscombe = 2.0 * keras.ops.sqrt(x_planets_raw + 0.375)
        idem = keras.ops.log1p(x_rate / (comp_expanded + 1e-6))
        planets = keras.ops.concatenate(
            [planets_anscombe, keras.ops.log1p(x_rate), idem], axis=-1
        )

        for layer in self.planet_net:
            planets = layer(planets)
        planet_summary = planets

        # Completeness-corrected total rate: sum(counts / completeness) / n_stars
        corrected_rate = keras.ops.sum(
            x_planets_raw[..., 0] / (comp_r_resampled + 1e-6), axis=-1, keepdims=True
        ) / (n_stars_raw + 1.0)
        corrected_rate = keras.ops.log1p(corrected_rate)
        for layer in self.corrected_rate_layers:
            corrected_rate = layer(corrected_rate)

        comp = keras.ops.concatenate([comp_expanded, comp_err_expanded], axis=-1)
        for layer in self.comp_net:
            comp = layer(comp)
        comp_summary = comp

        combined = self.combined(
            [planet_summary, comp_summary, corrected_rate, n_stars, n_planets]
        )
        x = self.layer_norm(combined)
        for layer in self.final_mlp:
            x = layer(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "planet_rad_bins": self.planet_rad_bins.tolist(),
                "comp_rad_bins": self.comp_rad_bins.tolist(),
                "planet_shape": self.planet_shape,
                "comp_shape": self.comp_shape,
                "output_dim": self.output_dim,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@keras.saving.register_keras_serializable(package="BayesFlow")
class SummaryEncoderGap(bf.networks.SummaryNetwork):
    """
    Lightweight summary network for the 1-parameter gap model.
    Backend-agnostic (keras.ops only).
    Architecturally identical to summary_network.SummaryEncoderGap.
    """

    def __init__(
        self,
        planet_rad_bins,
        comp_rad_bins,
        planet_shape,
        comp_shape,
        output_dim=16,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.planet_rad_bins = np.array(planet_rad_bins)
        self.comp_rad_bins = np.array(comp_rad_bins)
        self.planet_shape = planet_shape
        self.comp_shape = tuple(comp_shape)
        self.planet_size = int(np.prod(self.planet_shape))
        self.comp_size = int(np.prod(self.comp_shape))
        self.output_dim = output_dim
        self._build_layers()

    def _build_layers(self):
        self.layer_norm = keras.layers.LayerNormalization()
        self.mlp = [
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(self.output_dim, activation="tanh"),
        ]

    def call(self, summary_variables, training=True, **kwargs):
        n_period = float(self.comp_shape[0])

        x_planets_raw = keras.ops.cast(
            keras.ops.abs(summary_variables[:, : self.planet_size]), "float32"
        )

        i_end = self.planet_size + self.comp_size
        x_comp_flat = summary_variables[:, self.planet_size : i_end]
        x_comp = keras.ops.reshape(x_comp_flat, (-1,) + self.comp_shape + (1,))
        comp_r = keras.ops.squeeze(keras.ops.sum(x_comp, axis=1) / n_period, axis=-1)
        comp_r = _resample_to_bins(comp_r, self.comp_rad_bins, self.planet_rad_bins)

        j_end = i_end + self.comp_size
        n_stars_raw = keras.ops.cast(
            summary_variables[:, j_end : j_end + 1] + 1, "float32"
        )
        n_stars = keras.ops.log(n_stars_raw + 1.0)

        n_planets = keras.ops.log(
            keras.ops.cast(summary_variables[:, j_end + 1 : j_end + 2] + 1, "float32")
            + 1.0
        )

        x_rate = x_planets_raw / (n_stars_raw + 1e-6)
        idem = keras.ops.log1p(x_rate / (comp_r + 1e-6))
        anscombe = 2.0 * keras.ops.sqrt(x_planets_raw + 0.375)

        x = keras.ops.concatenate([idem, anscombe, comp_r, n_stars, n_planets], axis=-1)
        x = self.layer_norm(x)
        for layer in self.mlp:
            x = layer(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "planet_rad_bins": self.planet_rad_bins.tolist(),
                "comp_rad_bins": self.comp_rad_bins.tolist(),
                "planet_shape": self.planet_shape,
                "comp_shape": self.comp_shape,
                "output_dim": self.output_dim,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
