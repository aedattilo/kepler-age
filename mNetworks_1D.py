import keras
import tensorflow as tf
import bayesflow as bf
import numpy as np

@keras.saving.register_keras_serializable(package="BayesFlow")
class SummaryEncoder(bf.networks.SummaryNetwork):

    def __init__(self,
                 planet_shape,
                 comp_shape,
                 n_stars_max,
                 planet_embed_dim=16,
                 comp_embed_dim=32,
                 context_embed_dim=8,
                 output_dim=64,
                 **kwargs):

        super().__init__(**kwargs)

        self.planet_shape = planet_shape
        self.comp_shape = tuple(comp_shape)
        self.n_stars_max = n_stars_max

        self.planet_size = int(np.prod(self.planet_shape))
        self.comp_size = int(np.prod(self.comp_shape))

        self.planet_embed_dim = planet_embed_dim
        self.comp_embed_dim = comp_embed_dim
        self.context_embed_dim = context_embed_dim
        self.output_dim = output_dim

        self._build_layers()

    def _build_layers(self):

        # -------- Planet encoder (Conv1D) --------

        self.planet_conv = [
            keras.layers.Conv1D(16, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(16, 3, padding="same", activation="relu")
        ]

        self.planet_pool = keras.layers.GlobalAveragePooling1D()

        self.planet_dense = keras.layers.Dense(
            self.planet_embed_dim,
            activation="relu"
        )

        # -------- Completeness encoder (Conv2D) --------

        self.comp_conv = [
            keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
            keras.layers.Conv2D(16, 3, padding="same", activation="relu")
        ]

        self.comp_pool = keras.layers.GlobalAveragePooling2D()

        self.comp_dense = keras.layers.Dense(
            self.comp_embed_dim,
            activation="relu"
        )

        # -------- Context encoder (Dense) --------

        # self.context_layers = [
        #     keras.layers.Dense(32, activation="relu"),
        #     keras.layers.Dense(self.context_embed_dim, activation="relu")
        # ]
        self.context_layers = [
            keras.layers.Conv1D(16, 3, padding="same", activation="relu"),
            keras.layers.Conv1D(16, 3, padding="same", activation="relu")
        ]

        self.context_pool = keras.layers.GlobalAveragePooling1D()

        self.context_dense = keras.layers.Dense(
            self.context_embed_dim,
            activation="relu"
        )

        # -------- Final summary --------

        self.combined = keras.layers.Concatenate()

        self.summary_stats = keras.layers.Dense(
            self.output_dim,
            activation="tanh"
        )

    def call(self, summary_variables, training=True, **kwargs):

        batch_size = tf.shape(summary_variables)[0]

        # -------- Planets --------

        x_planets = summary_variables[:, :self.planet_size]

        x_planets = tf.expand_dims(x_planets, -1)

        for layer in self.planet_conv:
            x_planets = layer(x_planets)

        planet_summary = self.planet_pool(x_planets)
        planet_summary = self.planet_dense(planet_summary)

        # -------- Completeness map --------

        i_end = self.planet_size + self.comp_size

        x_comp_flat = summary_variables[:, self.planet_size:i_end]

        x_comp = tf.reshape(
            x_comp_flat,
            (batch_size,) + self.comp_shape + (1,)
        )

        for layer in self.comp_conv:
            x_comp = layer(x_comp)

        comp_summary = self.comp_pool(x_comp)
        comp_summary = self.comp_dense(comp_summary)

        # -------- Context mask --------
        context_mask = summary_variables[:, i_end:-1]
        context_mask = tf.cast(context_mask, tf.float32)

        context_embed = tf.expand_dims(context_mask, -1)

        for layer in self.context_layers:
            context_embed = layer(context_embed)

        context_summary = self.context_pool(context_embed)
        context_summary = self.context_dense(context_summary)

        # -------- Combine summaries --------

        combined = self.combined([
            planet_summary,
            comp_summary,
            context_summary
        ])

        return self.summary_stats(combined)

    def get_config(self):
        config = super().get_config()

        config.update({
            "planet_shape": self.planet_shape,
            "comp_shape": self.comp_shape,
            "n_stars_max": self.n_stars_max,
            "planet_embed_dim": self.planet_embed_dim,
            "comp_embed_dim": self.comp_embed_dim,
            "context_embed_dim": self.context_embed_dim,
            "output_dim": self.output_dim
        })

        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)