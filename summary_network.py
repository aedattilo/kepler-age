import numpy as np
import keras
import tensorflow as tf
import bayesflow as bf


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

    def resample_to_bins(self, comp, comp_bin_edges, target_bin_edges):
        """
        Log-space linear interpolation from comp bins to target bins.

        comp: (batch, n_comp_bins)
        returns: (batch, n_target_bins)
        """

        comp = tf.cast(comp, tf.float32)

        # --- Compute bin centers ---
        comp_centers = 0.5 * (comp_bin_edges[:-1] + comp_bin_edges[1:])
        target_centers = 0.5 * (target_bin_edges[:-1] + target_bin_edges[1:])

        # --- Convert to log space ---
        comp_log = tf.math.log(tf.convert_to_tensor(comp_centers, tf.float32))
        target_log = tf.math.log(tf.convert_to_tensor(target_centers, tf.float32))

        # --- Normalize to [0, n_comp_bins - 1] index space ---
        n_bins = tf.cast(tf.shape(comp_log)[0], tf.float32)

        t = (target_log - comp_log[0]) / (comp_log[-1] - comp_log[0])
        t = t * (n_bins - 1)

        # --- Get integer neighbors ---
        idx_left = tf.floor(t)
        idx_right = idx_left + 1

        idx_left = tf.cast(idx_left, tf.int32)
        idx_right = tf.cast(idx_right, tf.int32)

        idx_left = tf.clip_by_value(idx_left, 0, tf.shape(comp)[1] - 1)
        idx_right = tf.clip_by_value(idx_right, 0, tf.shape(comp)[1] - 1)

        # --- Interpolation weights ---
        w = t - tf.floor(t)
        w = tf.reshape(w, (1, -1))  # for broadcasting

        # --- Gather values ---
        y_left = tf.gather(comp, idx_left, axis=1)
        y_right = tf.gather(comp, idx_right, axis=1)

        # --- Linear interpolation ---
        comp_interp = (1.0 - w) * y_left + w * y_right

        return comp_interp

    def _build_layers(self):

        # -------- Planet encoder (Conv1D) --------

        self.planet_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
            keras.layers.Conv1D(8, 3, padding="same", activation="mish"),
        ]

        self.planet_pool = keras.layers.Flatten()
        # self.planet_dense = keras.layers.Dense(8,activation="relu")

        self.idem_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]

        self.idem_pool = keras.layers.Flatten()

        # -------- Per-star rate encoder (Conv1D) --------
        # counts / n_stars gives per-star detection rate per bin,
        # directly proportional to occ_rate * intrinsic_shape * completeness.
        # Dividing out n_stars upfront lets the network isolate occ_rate.

        self.rate_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]

        self.rate_pool = keras.layers.Flatten()

        # -------- Completeness encoder (Conv2D) --------

        self.comp_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]

        self.comp_pool = keras.layers.Flatten()
        # self.comp_dense = keras.layers.Dense(8,activation="relu")

        self.nstar_layers = [
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]

        self.nplanet_layers = [
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]

        # -------- Fixed Gaussian smoothing kernel (sigma=1 bin, non-trainable) --------

        _k = np.arange(5, dtype=np.float32) - 2.0
        _gauss = np.exp(-0.5 * _k**2)
        _gauss /= _gauss.sum()
        self.smooth_kernel = tf.constant(_gauss.reshape(5, 1, 1), dtype=tf.float32)

        # -------- Final summary --------

        self.combined = keras.layers.Concatenate()

        self.final_mlp = [
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(self.output_dim, activation="tanh"),
        ]

    def call(self, summary_variables, training=True, **kwargs):

        batch_size = tf.shape(summary_variables)[0]

        # -------------------------
        # Slice inputs
        # -------------------------

        # Planets
        x_planets_raw = tf.math.abs(summary_variables[:, : self.planet_size])
        x_planets = tf.math.log1p(x_planets_raw)

        # Completeness
        i_end = self.planet_size + self.comp_size
        x_comp_flat = summary_variables[:, self.planet_size : i_end]
        x_comp = tf.reshape(x_comp_flat, (batch_size,) + self.comp_shape + (1,))

        # Collapse completeness along one axis (radius projection)
        n_period_bins = tf.cast(tf.shape(x_comp)[1], tf.float32)
        comp_r = (
            tf.reduce_sum(x_comp, axis=1) / n_period_bins
        )  # (batch, n_radius_bins, 1)
        comp_r = tf.squeeze(comp_r, axis=-1)  # (batch, n_radius_bins)
        comp_r_resampled = self.resample_to_bins(
            comp_r, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_expanded = tf.expand_dims(comp_r_resampled, -1)  # (batch, n_bins, 1)

        # Completeness err
        j_end = i_end + self.comp_size
        x_comp_err_flat = summary_variables[:, i_end:j_end]
        x_comp_err = tf.reshape(x_comp_err_flat, (batch_size,) + self.comp_shape + (1,))

        # Collapse completeness along one axis (radius projection)
        comp_r_err = (
            tf.reduce_sum(x_comp_err, axis=1) / n_period_bins
        )  # (batch, n_radius_bins, 1)
        comp_r_err = tf.squeeze(comp_r_err, axis=-1)  # (batch, n_radius_bins)
        comp_r_err_resampled = self.resample_to_bins(
            comp_r_err, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_err_expanded = tf.expand_dims(
            comp_r_err_resampled, -1
        )  # (batch, n_bins, 1)

        # n_stars (keep raw value for per-star rate, then log-transform)
        n_stars_raw = tf.cast(summary_variables[:, j_end : j_end + 1], tf.float32) + 1.0
        n_stars = tf.math.log(n_stars_raw + 1.0)  # important normalization

        # n_planets (total detected planets — tells network how much to trust histogram shape)
        n_planets = summary_variables[:, j_end + 1 : j_end + 2]
        n_planets = tf.cast(n_planets, tf.float32)
        n_planets = tf.math.log(n_planets + 1.0)

        # -------------------------
        # Planet encoder (Conv1D)
        # -------------------------

        x_planets = tf.expand_dims(x_planets, -1)
        x_planets_raw = tf.expand_dims(x_planets_raw, -1)
        # Efficiency-corrected log rate: log1p(counts / completeness)
        idem = tf.math.log1p(x_planets_raw / (comp_expanded + 1e-6))
        # Anscombe from raw counts stabilizes Poisson variance to ~1
        planets_anscombe = 2.0 * tf.math.sqrt(x_planets_raw + 0.375)
        # Per-bin Poisson uncertainty: low for high-count bins, ~1 for empty bins
        planets_uncertainty = 1.0 / tf.math.sqrt(x_planets_raw + 1.0)
        # Smooth + residual decomposition in log-radius space
        planets_smooth = tf.nn.conv1d(
            x_planets_raw, self.smooth_kernel, stride=1, padding="SAME"
        )
        planets_residual = x_planets_raw - planets_smooth
        planets = tf.concat(
            [
                planets_anscombe,
                x_planets,
                planets_uncertainty,
                planets_smooth,
                planets_residual,
            ],
            axis=-1,
        )  # (batch, n_bins, 5)

        for layer in self.planet_conv:
            planets = layer(planets)
        planet_summary = self.planet_pool(planets)
        # planet_summary = self.planet_dense(planet_summary)

        for layer in self.idem_conv:
            idem = layer(idem)
        idem_summary = self.idem_pool(idem)

        # -------------------------
        # Per-star rate encoder (Conv1D)
        # -------------------------
        # counts_per_bin / n_stars ∝ occ_rate * intrinsic_shape * completeness
        # Scale by 1e4 then log1p to put in a good dynamic range

        n_stars_expand = tf.expand_dims(n_stars_raw, -1)  # (batch, 1, 1)
        rate_per_star = x_planets_raw / (n_stars_expand + 1.0)
        rate_per_star = tf.math.log1p(rate_per_star * 1e4)

        for layer in self.rate_conv:
            rate_per_star = layer(rate_per_star)
        rate_summary = self.rate_pool(rate_per_star)

        # -------------------------
        # Completeness encoder (Conv2D)
        # -------------------------

        # x_comp = tf.reshape(
        #     x_comp_flat,
        #     (batch_size,) + self.comp_shape + (1,)
        # )
        # print(x_planets.shape, comp_expanded.shape, comp_err_expanded.shape)
        comp = tf.concat(
            [comp_expanded, comp_err_expanded], axis=-1
        )  # (batch, n_bins, 1)

        for layer in self.comp_conv:
            comp = layer(comp)

        comp_summary = self.comp_pool(comp)
        # comp_summary = self.comp_dense(comp_summary)

        # -------------------------
        # Context encoder (Dense)
        # -------------------------

        # context_embed = tf.cast(context_mask, tf.float32)

        # context_summary = context_embed
        # for layer in self.context_layers:
        #     context_summary = layer(context_summary)

        # -------------------------
        # Combine EVERYTHING (including n_stars)
        # -------------------------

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
                n_stars,
                n_planets,
            ]
        )

        # -------------------------
        # Final MLP
        # -------------------------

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
    Dense-layer version of SummaryEncoder.

    Replaces all Conv1D encoders with fully-connected layers. Better suited
    to the current 1D radius-only histogram (16 bins) where position is
    informative and the input is too small to benefit from translation
    equivariance. Shares identical input processing, normalization, and
    output structure with SummaryEncoder.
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

    # Inherited unchanged from SummaryEncoder
    def resample_to_bins(self, comp, comp_bin_edges, target_bin_edges):
        comp = tf.cast(comp, tf.float32)
        comp_centers = 0.5 * (comp_bin_edges[:-1] + comp_bin_edges[1:])
        target_centers = 0.5 * (target_bin_edges[:-1] + target_bin_edges[1:])
        comp_log = tf.math.log(tf.convert_to_tensor(comp_centers, tf.float32))
        target_log = tf.math.log(tf.convert_to_tensor(target_centers, tf.float32))
        n_bins = tf.cast(tf.shape(comp_log)[0], tf.float32)
        t = (target_log - comp_log[0]) / (comp_log[-1] - comp_log[0])
        t = t * (n_bins - 1)
        idx_left = tf.cast(tf.floor(t), tf.int32)
        idx_right = idx_left + 1
        idx_left = tf.clip_by_value(idx_left, 0, tf.shape(comp)[1] - 1)
        idx_right = tf.clip_by_value(idx_right, 0, tf.shape(comp)[1] - 1)
        w = tf.reshape(t - tf.floor(t), (1, -1))
        y_left = tf.gather(comp, idx_left, axis=1)
        y_right = tf.gather(comp, idx_right, axis=1)
        return (1.0 - w) * y_left + w * y_right

    def _build_layers(self):

        # -------- Planet shape encoder (Dense) --------
        # channels: anscombe, idem (comp-corrected log rate)
        # These channels carry shape information (w0, mu_se, mu_sn, sigmas).

        self.planet_net = [
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
        ]

        # -------- Per-star rate encoder (Dense) --------
        # Dedicated branch for counts/n_stars per bin.
        # Directly proportional to occ_rate × intrinsic_shape × completeness;
        # having its own encoder prevents shape channels from drowning out
        # the overall-rate signal.

        self.rate_net = [
            keras.layers.Flatten(),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
        ]

        # -------- Completeness encoder (Dense): 2 channels × 16 bins = 32 inputs --------

        self.comp_net = [
            keras.layers.Flatten(),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
        ]

        # -------- Scalar encoders --------

        self.nstar_layers = [
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]

        self.nplanet_layers = [
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
        ]

        # -------- Final summary --------

        self.combined = keras.layers.Concatenate()
        self.layer_norm = keras.layers.LayerNormalization()

        self.final_mlp = [
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(self.output_dim, activation="tanh"),
        ]

    def call(self, summary_variables, training=True, **kwargs):

        batch_size = tf.shape(summary_variables)[0]

        # -------------------------
        # Slice inputs
        # -------------------------

        x_planets_raw = tf.math.abs(summary_variables[:, : self.planet_size])

        i_end = self.planet_size + self.comp_size
        x_comp_flat = summary_variables[:, self.planet_size : i_end]
        x_comp = tf.reshape(x_comp_flat, (batch_size,) + self.comp_shape + (1,))

        n_period_bins = tf.cast(tf.shape(x_comp)[1], tf.float32)
        comp_r = tf.reduce_sum(x_comp, axis=1) / n_period_bins
        comp_r = tf.squeeze(comp_r, axis=-1)
        comp_r_resampled = self.resample_to_bins(
            comp_r, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_expanded = tf.expand_dims(comp_r_resampled, -1)

        j_end = i_end + self.comp_size
        x_comp_err_flat = summary_variables[:, i_end:j_end]
        x_comp_err = tf.reshape(x_comp_err_flat, (batch_size,) + self.comp_shape + (1,))

        comp_r_err = tf.reduce_sum(x_comp_err, axis=1) / n_period_bins
        comp_r_err = tf.squeeze(comp_r_err, axis=-1)
        comp_r_err_resampled = self.resample_to_bins(
            comp_r_err, self.comp_rad_bins, self.planet_rad_bins
        )
        comp_err_expanded = tf.expand_dims(comp_r_err_resampled, -1)

        n_stars_raw = tf.cast(
            summary_variables[:, j_end : j_end + 1], tf.float32
        )  # (batch, 1) raw count, used for rate normalization
        n_stars = tf.math.log(n_stars_raw + 1.0)

        n_planets = summary_variables[:, j_end + 1 : j_end + 2]
        n_planets = tf.cast(n_planets, tf.float32)
        n_planets = tf.math.log(n_planets + 1.0)

        # -------------------------
        # Planet shape encoder (Dense)
        # -------------------------

        x_planets_raw = tf.expand_dims(x_planets_raw, -1)  # (batch, n_bins, 1)
        n_stars_expanded = tf.reshape(n_stars_raw, (-1, 1, 1))
        x_rate = x_planets_raw / (n_stars_expanded + 1.0)  # planets per star per bin
        planets_anscombe = 2.0 * tf.math.sqrt(
            x_planets_raw + 0.375
        )  # anscombe transform
        idem = tf.math.log1p(
            x_rate / (comp_expanded + 1e-6)
        )  # completeness-corrected log rate
        planets = tf.concat(
            [planets_anscombe, idem],
            axis=-1,
        )  # (batch, n_bins, 2) — shape channels

        for layer in self.planet_net:
            planets = layer(planets)
        planet_summary = planets

        # -------------------------
        # Per-star rate encoder (Dense)
        # -------------------------
        # Dedicated branch: log1p(counts/n_stars * 1e4) per bin.
        # Isolates the overall-rate signal (∝ occ_rate) from shape.

        rate_per_star = tf.math.log1p(x_rate * 1e4)  # (batch, n_bins, 1)

        for layer in self.rate_net:
            rate_per_star = layer(rate_per_star)
        rate_summary = rate_per_star

        # -------------------------
        # Completeness encoder (Dense)
        # -------------------------

        comp = tf.concat([comp_expanded, comp_err_expanded], axis=-1)

        for layer in self.comp_net:
            comp = layer(comp)
        comp_summary = comp

        # -------------------------
        # Scalar encoders
        # -------------------------

        for layer in self.nstar_layers:
            n_stars = layer(n_stars)

        for layer in self.nplanet_layers:
            n_planets = layer(n_planets)

        # -------------------------
        # Combine
        # -------------------------

        combined = self.combined(
            [planet_summary, comp_summary, rate_summary, n_stars, n_planets]
        )

        # -------------------------
        # Final MLP
        # -------------------------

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
    Lightweight summary network for the 1-parameter gap model (w0).

    For a 2-bin histogram the sufficient statistic for w0 is the
    efficiency-corrected bin ratio. This network encodes a small set of
    hand-crafted sufficient statistics directly rather than running them
    through separate stream encoders, avoiding the overparameterization of
    SummaryEncoderDense on a 2-bin input.

    Features fed to the MLP (8 scalars):
        idem[0,1]      -- log1p(counts/n* / comp) per bin  (completeness-corrected log rate)
        anscombe[0,1]  -- 2*sqrt(raw + 0.375)      per bin  (variance-stabilized counts)
        comp_r[0,1]    -- period-averaged completeness per bin  (data quality)
        n_stars         -- log(n* + 1)
        n_planets       -- log(n_planets + 1)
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

    def resample_to_bins(self, comp, comp_bin_edges, target_bin_edges):
        comp = tf.cast(comp, tf.float32)
        comp_centers = 0.5 * (comp_bin_edges[:-1] + comp_bin_edges[1:])
        target_centers = 0.5 * (target_bin_edges[:-1] + target_bin_edges[1:])
        comp_log = tf.math.log(tf.convert_to_tensor(comp_centers, tf.float32))
        target_log = tf.math.log(tf.convert_to_tensor(target_centers, tf.float32))
        n_bins = tf.cast(tf.shape(comp_log)[0], tf.float32)
        t = (target_log - comp_log[0]) / (comp_log[-1] - comp_log[0])
        t = t * (n_bins - 1)
        idx_left = tf.cast(tf.floor(t), tf.int32)
        idx_right = idx_left + 1
        idx_left = tf.clip_by_value(idx_left, 0, tf.shape(comp)[1] - 1)
        idx_right = tf.clip_by_value(idx_right, 0, tf.shape(comp)[1] - 1)
        w = tf.reshape(t - tf.floor(t), (1, -1))
        y_left = tf.gather(comp, idx_left, axis=1)
        y_right = tf.gather(comp, idx_right, axis=1)
        return (1.0 - w) * y_left + w * y_right

    def _build_layers(self):
        self.layer_norm = keras.layers.LayerNormalization()
        self.mlp = [
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(self.output_dim, activation="tanh"),
        ]

    def call(self, summary_variables, training=True, **kwargs):
        batch_size = tf.shape(summary_variables)[0]

        # ---- Slice raw inputs ----
        x_planets_raw = tf.cast(
            tf.math.abs(summary_variables[:, : self.planet_size]), tf.float32
        )  # (batch, 2)

        i_end = self.planet_size + self.comp_size
        x_comp_flat = summary_variables[:, self.planet_size : i_end]
        x_comp = tf.reshape(x_comp_flat, (batch_size,) + self.comp_shape + (1,))

        n_period_bins = tf.cast(tf.shape(x_comp)[1], tf.float32)
        comp_r = tf.squeeze(tf.reduce_sum(x_comp, axis=1) / n_period_bins, axis=-1)
        comp_r = self.resample_to_bins(comp_r, self.comp_rad_bins, self.planet_rad_bins)
        # (batch, 2)

        j_end = i_end + self.comp_size
        n_stars_raw = tf.cast(
            summary_variables[:, j_end : j_end + 1] + 1, tf.float32
        )  # (batch, 1)
        n_stars = tf.math.log(n_stars_raw + 1.0)

        n_planets = tf.math.log(
            tf.cast(
                summary_variables[:, j_end + 1 : j_end + 2] + 1,
                tf.float32,
            )
            + 1.0
        )

        # ---- Sufficient statistics ----
        x_rate = x_planets_raw / (n_stars_raw + 1e-6)  # (batch, 2)
        idem = tf.math.log1p(x_rate / (comp_r + 1e-6))  # corrected log rate per bin
        anscombe = 2.0 * tf.math.sqrt(x_planets_raw + 0.375)

        # ---- Concatenate and encode ----
        x = tf.concat([idem, anscombe, comp_r, n_stars, n_planets], axis=-1)
        # (batch, 2+2+2+1+1 = 8)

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
