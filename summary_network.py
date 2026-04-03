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
        context_shape,
        output_dim=64,
        **kwargs
    ):

        super().__init__(**kwargs)
        self.planet_rad_bins = planet_rad_bins
        self.comp_rad_bins = comp_rad_bins

        self.planet_shape = planet_shape
        self.comp_shape = tuple(comp_shape)
        self.context_shape = context_shape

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
        # self.idem_dense = keras.layers.Dense(8,activation="relu")

        # -------- Completeness encoder (Conv2D) --------

        self.comp_conv = [
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(8, 3, padding="same", activation="relu"),
        ]

        self.comp_pool = keras.layers.Flatten()
        # self.comp_dense = keras.layers.Dense(8,activation="relu")

        # -------- Context encoder (Dense) --------

        self.context_layers = [
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
        ]

        self.nstar_layers = [
            keras.layers.Dense(4, activation="relu"),
        ]

        self.nplanet_layers = [
            keras.layers.Dense(4, activation="relu"),
        ]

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
        x_planets = tf.math.abs(summary_variables[:, : self.planet_size])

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

        # n_stars
        n_stars = summary_variables[:, j_end : j_end + 1] + 1
        n_stars = tf.cast(n_stars, tf.float32)
        n_stars = tf.math.log(n_stars + 1.0)  # important normalization

        # n_planets (total detected planets — tells network how much to trust histogram shape)
        n_planets = summary_variables[:, j_end + 1 : j_end + 2]
        n_planets = tf.cast(n_planets, tf.float32)
        n_planets = tf.math.log(n_planets + 1.0)

        # -------------------------
        # Planet encoder (Conv1D)
        # -------------------------

        x_planets = tf.expand_dims(x_planets, -1)
        idem = tf.math.log1p(x_planets / (comp_expanded + 1e-6))
        # Anscombe transform: stabilizes Poisson variance to ~1 regardless of count level
        planets_anscombe = 2.0 * tf.math.sqrt(x_planets + 0.375)
        planets = tf.concat(
            [planets_anscombe, x_planets], axis=-1
        )  # (batch, n_bins, 2)

        for layer in self.planet_conv:
            planets = layer(planets)
        planet_summary = self.planet_pool(planets)
        # planet_summary = self.planet_dense(planet_summary)

        for layer in self.idem_conv:
            idem = layer(idem)
        idem_summary = self.idem_pool(idem)
        # idem_summary = self.idem_dense(idem_summary)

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
            [planet_summary, comp_summary, idem_summary, n_stars, n_planets]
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
                "planet_rad_bins": self.planet_rad_bins,
                "comp_rad_bins": self.comp_rad_bins,
                "planet_shape": self.planet_shape,
                "comp_shape": self.comp_shape,
                "context_shape": self.context_shape,
                "output_dim": self.output_dim,
            }
        )

        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
