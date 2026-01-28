import keras
import bayesflow as bf
import numpy as np

@keras.saving.register_keras_serializable(package="BayesFlow")
class MarginalizedFC_1D(bf.networks.SummaryNetwork):
    def __init__(self, planet_shape, star_shape, dropout_rate=0.1, hidden_dim=16, output_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.planet_shape = tuple(planet_shape)
        self.star_shape = tuple(star_shape)
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.planet_size = int(np.prod(self.planet_shape))
        self.n_rp, self.n_age_planet, self.n_teff_planet = self.planet_shape
        self.n_age_star, self.n_teff_star = self.star_shape

        self._build_layers()

    def _build_layers(self):
        """Builds all the internal layers. This is called by __init__ and build()."""

        # 5 pathways for 1D
        self.pathways_1d = []
        for _ in range(5):
            self.pathways_1d.append([
                keras.layers.Dense(self.hidden_dim * 2, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim, activation='relu')
            ])

        # Combination layers
        self.combined = keras.layers.Concatenate()
        # self.combined_dense1 = keras.layers.Dense(64, activation='tanh')
        # self.combined_dropout = keras.layers.Dropout(self.dropout_rate)
        self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

    def build(self, input_shape):
        """Build method ensures the model can be properly reconstructed."""
        super().build(input_shape)

    def call(self, summary_variables, **kwargs):
        batch_size = summary_variables.shape[0]
        training = kwargs.get("stage") == "training"

        x_planets_flat = summary_variables[:, :self.planet_size]
        x_stars_flat = summary_variables[:, self.planet_size:]

        x_planets = keras.ops.reshape(x_planets_flat, (batch_size,) + self.planet_shape)
        x_stars = keras.ops.reshape(x_stars_flat, (batch_size,) + self.star_shape)

        # 1D marginals
        marginals_1d = [
            keras.ops.sum(x_planets, axis=(2, 3)),
            keras.ops.sum(x_planets, axis=(1, 3)),
            keras.ops.sum(x_planets, axis=(1, 2)),
            keras.ops.sum(x_stars, axis=2),
            keras.ops.sum(x_stars, axis=1)
        ]

        # Process all distributions
        features = []

        for i, marginal in enumerate(marginals_1d):
            feat = marginal
            for layer in self.pathways_1d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)
        # print(len(features))

        combined = self.combined(features)
        # combined = self.combined_dense1(combined)
        # combined = self.combined_dropout(combined, training=training)
        return self.summary_stats(combined)

    def get_config(self):
        """Return configuration for Keras serialization."""
        config = super().get_config()
        config.update({
            "planet_shape": self.planet_shape,
            "star_shape": self.star_shape,
            "dropout_rate": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the network from its config."""
        return cls(**config)

@keras.saving.register_keras_serializable(package="BayesFlow")
class MarginalizedFC_1D2D(bf.networks.SummaryNetwork):
    def __init__(self, planet_shape, star_shape, dropout_rate=0.1, hidden_dim=16, output_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.planet_shape = tuple(planet_shape)
        self.star_shape = tuple(star_shape)
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.planet_size = int(np.prod(self.planet_shape))
        self.n_rp, self.n_age_planet, self.n_teff_planet = self.planet_shape
        self.n_age_star, self.n_teff_star = self.star_shape

        self._build_layers()

    def _build_layers(self):
        """Builds all the internal layers. This is called by __init__ and build()."""

        # 5 pathways for 1D
        self.pathways_1d = []
        for _ in range(5):
            self.pathways_1d.append([
                keras.layers.Dense(self.hidden_dim * 2, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim, activation='relu')
            ])

        # 4 pathways for 2D
        self.pathways_2d = []
        for _ in range(4):
            self.pathways_2d.append([
                keras.layers.Dense(self.hidden_dim * 4, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim * 2, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim, activation='relu')
            ])

        # Combination layers
        self.combined = keras.layers.Concatenate()
        # self.combined_dense1 = keras.layers.Dense(64, activation='tanh')
        # self.combined_dropout = keras.layers.Dropout(self.dropout_rate)
        self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

    def build(self, input_shape):
        """Build method ensures the model can be properly reconstructed."""
        super().build(input_shape)

    def call(self, summary_variables, **kwargs):
        batch_size = summary_variables.shape[0]
        training = kwargs.get("stage") == "training"

        x_planets_flat = summary_variables[:, :self.planet_size]
        x_stars_flat = summary_variables[:, self.planet_size:]

        x_planets = keras.ops.reshape(x_planets_flat, (batch_size,) + self.planet_shape)
        x_stars = keras.ops.reshape(x_stars_flat, (batch_size,) + self.star_shape)

        # 1D marginals
        marginals_1d = [
            keras.ops.sum(x_planets, axis=(2, 3)),
            keras.ops.sum(x_planets, axis=(1, 3)),
            keras.ops.sum(x_planets, axis=(1, 2)),
            keras.ops.sum(x_stars, axis=2),
            keras.ops.sum(x_stars, axis=1)
        ]

        # 2D marginals
        marginals_2d = [
            keras.ops.reshape(keras.ops.sum(x_planets, axis=3), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=2), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=1), (batch_size, -1)),
            keras.ops.reshape(x_stars, (batch_size, -1))
        ]

        # Process all distributions
        features = []

        for i, marginal in enumerate(marginals_1d):
            feat = marginal
            for layer in self.pathways_1d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        for i, marginal in enumerate(marginals_2d):
            feat = marginal
            for layer in self.pathways_2d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        combined = self.combined(features)
        # combined = self.combined_dense1(combined)
        # combined = self.combined_dropout(combined, training=training)
        return self.summary_stats(combined)

    def get_config(self):
        """Return configuration for Keras serialization."""
        config = super().get_config()
        config.update({
            "planet_shape": self.planet_shape,
            "star_shape": self.star_shape,
            "dropout_rate": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the network from its config."""
        return cls(**config)

@keras.saving.register_keras_serializable(package="BayesFlow")
class MarginalizedFC_1D2D3D(bf.networks.SummaryNetwork):
    def __init__(self, planet_shape, star_shape, dropout_rate=0.1, hidden_dim=16, output_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.planet_shape = tuple(planet_shape)
        self.star_shape = tuple(star_shape)
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.planet_size = int(np.prod(self.planet_shape))
        self.n_rp, self.n_age_planet, self.n_teff_planet = self.planet_shape
        self.n_age_star, self.n_teff_star = self.star_shape

        self._build_layers()

    def _build_layers(self):
        """Builds all the internal layers. This is called by __init__ and build()."""

        # 5 pathways for 1D
        self.pathways_1d = []
        for _ in range(5):
            self.pathways_1d.append([
                keras.layers.Dense(self.hidden_dim * 2, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim, activation='relu')
            ])

        # 4 pathways for 2D
        self.pathways_2d = []
        for _ in range(4):
            self.pathways_2d.append([
                keras.layers.Dense(self.hidden_dim * 4, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim * 2, activation='relu'),
                keras.layers.Dropout(self.dropout_rate),
                keras.layers.Dense(self.hidden_dim, activation='relu')
            ])

        # 1 pathway for 3D (full planet histogram)
        self.pathway_3d = [
            keras.layers.Dense(self.hidden_dim * 8, activation='relu'),
            keras.layers.Dropout(self.dropout_rate),
            keras.layers.Dense(self.hidden_dim * 4, activation='relu'),
            keras.layers.Dropout(self.dropout_rate),
            keras.layers.Dense(self.hidden_dim * 2, activation='relu'),
            keras.layers.Dropout(self.dropout_rate),
            keras.layers.Dense(self.hidden_dim, activation='relu')
        ]

        # Combination layers
        self.combined = keras.layers.Concatenate()
        # self.combined_dense1 = keras.layers.Dense(64, activation='tanh')
        # self.combined_dropout = keras.layers.Dropout(self.dropout_rate)
        self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

    def build(self, input_shape):
        """Build method ensures the model can be properly reconstructed."""
        super().build(input_shape)

    def call(self, summary_variables, **kwargs):
        batch_size = summary_variables.shape[0]
        training = kwargs.get("stage") == "training"

        x_planets_flat = summary_variables[:, :self.planet_size]
        x_stars_flat = summary_variables[:, self.planet_size:]

        x_planets = keras.ops.reshape(x_planets_flat, (batch_size,) + self.planet_shape)
        x_stars = keras.ops.reshape(x_stars_flat, (batch_size,) + self.star_shape)

        # 1D marginals
        marginals_1d = [
            keras.ops.sum(x_planets, axis=(2, 3)),
            keras.ops.sum(x_planets, axis=(1, 3)),
            keras.ops.sum(x_planets, axis=(1, 2)),
            keras.ops.sum(x_stars, axis=2),
            keras.ops.sum(x_stars, axis=1)
        ]

        # 2D marginals
        marginals_2d = [
            keras.ops.reshape(keras.ops.sum(x_planets, axis=3), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=2), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=1), (batch_size, -1)),
            keras.ops.reshape(x_stars, (batch_size, -1))
        ]

        # 3D marginal (full planet histogram, flattened)
        marginal_3d = x_planets_flat

        # Process all distributions
        features = []

        for i, marginal in enumerate(marginals_1d):
            feat = marginal
            for layer in self.pathways_1d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        for i, marginal in enumerate(marginals_2d):
            feat = marginal
            for layer in self.pathways_2d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        feat = marginal_3d
        for layer in self.pathway_3d:
            feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
        features.append(feat)

        combined = self.combined(features)
        # combined = self.combined_dense1(combined)
        # combined = self.combined_dropout(combined, training=training)
        return self.summary_stats(combined)

    def get_config(self):
        """Return configuration for Keras serialization."""
        config = super().get_config()
        config.update({
            "planet_shape": self.planet_shape,
            "star_shape": self.star_shape,
            "dropout_rate": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the network from its config."""
        return cls(**config)

############################################

@keras.saving.register_keras_serializable(package="BayesFlow")
class SimpleMarginalizedFC_1D(bf.networks.SummaryNetwork):
    def __init__(self, planet_shape, star_shape, dropout_rate=0.1, hidden_dim=16, output_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.planet_shape = tuple(planet_shape)
        self.star_shape = tuple(star_shape)
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.planet_size = int(np.prod(self.planet_shape))
        self.n_rp, self.n_age_planet, self.n_teff_planet = self.planet_shape
        self.n_age_star, self.n_teff_star = self.star_shape

        self._build_layers()

    def _build_layers(self):
        """Builds all the internal layers. This is called by __init__ and build()."""

        # 5 pathways for 1D
        self.pathways_1d = []
        for _ in range(5):
            self.pathways_1d.append([
                keras.layers.Dense(self.hidden_dim // 2, activation='relu'),
            ])

        # Combination layers
        self.combined = keras.layers.Concatenate()
        self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

    def build(self, input_shape):
        """Build method ensures the model can be properly reconstructed."""
        super().build(input_shape)

    def call(self, summary_variables, **kwargs):
        batch_size = summary_variables.shape[0]
        training = kwargs.get("stage") == "training"

        x_planets_flat = summary_variables[:, :self.planet_size]
        x_stars_flat = summary_variables[:, self.planet_size:]

        x_planets = keras.ops.reshape(x_planets_flat, (batch_size,) + self.planet_shape)
        x_stars = keras.ops.reshape(x_stars_flat, (batch_size,) + self.star_shape)

        # 1D marginals
        marginals_1d = [
            keras.ops.sum(x_planets, axis=(2, 3)),
            keras.ops.sum(x_planets, axis=(1, 3)),
            keras.ops.sum(x_planets, axis=(1, 2)),
            keras.ops.sum(x_stars, axis=2),
            keras.ops.sum(x_stars, axis=1)
        ]

        # Process all distributions
        features = []

        for i, marginal in enumerate(marginals_1d):
            feat = marginal
            for layer in self.pathways_1d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        combined = self.combined(features)
        return self.summary_stats(combined)

    def get_config(self):
        """Return configuration for Keras serialization."""
        config = super().get_config()
        config.update({
            "planet_shape": self.planet_shape,
            "star_shape": self.star_shape,
            "dropout_rate": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the network from its config."""
        return cls(**config)

@keras.saving.register_keras_serializable(package="BayesFlow")
class SimpleMarginalizedFC_1D2D(bf.networks.SummaryNetwork):
    def __init__(self, planet_shape, star_shape, dropout_rate=0.1, hidden_dim=16, output_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.planet_shape = tuple(planet_shape)
        self.star_shape = tuple(star_shape)
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.planet_size = int(np.prod(self.planet_shape))
        self.n_rp, self.n_age_planet, self.n_teff_planet = self.planet_shape
        self.n_age_star, self.n_teff_star = self.star_shape

        self._build_layers()

    def _build_layers(self):
        """Builds all the internal layers. This is called by __init__ and build()."""

        # 5 pathways for 1D
        self.pathways_1d = []
        for _ in range(5):
            self.pathways_1d.append([
                keras.layers.Dense(self.hidden_dim // 2, activation='relu'),
            ])

        # 4 pathways for 2D
        self.pathways_2d = []
        for _ in range(4):
            self.pathways_2d.append([
                keras.layers.Dense(self.hidden_dim, activation='relu'),
            ])

        # Combination layers
        self.combined = keras.layers.Concatenate()
        self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

    def build(self, input_shape):
        """Build method ensures the model can be properly reconstructed."""
        super().build(input_shape)

    def call(self, summary_variables, **kwargs):
        batch_size = summary_variables.shape[0]
        training = kwargs.get("stage") == "training"

        x_planets_flat = summary_variables[:, :self.planet_size]
        x_stars_flat = summary_variables[:, self.planet_size:]

        x_planets = keras.ops.reshape(x_planets_flat, (batch_size,) + self.planet_shape)
        x_stars = keras.ops.reshape(x_stars_flat, (batch_size,) + self.star_shape)

        # 1D marginals
        marginals_1d = [
            keras.ops.sum(x_planets, axis=(2, 3)),
            keras.ops.sum(x_planets, axis=(1, 3)),
            keras.ops.sum(x_planets, axis=(1, 2)),
            keras.ops.sum(x_stars, axis=2),
            keras.ops.sum(x_stars, axis=1)
        ]

        # 2D marginals
        marginals_2d = [
            keras.ops.reshape(keras.ops.sum(x_planets, axis=3), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=2), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=1), (batch_size, -1)),
            keras.ops.reshape(x_stars, (batch_size, -1))
        ]

        # Process all distributions
        features = []

        for i, marginal in enumerate(marginals_1d):
            feat = marginal
            for layer in self.pathways_1d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        for i, marginal in enumerate(marginals_2d):
            feat = marginal
            for layer in self.pathways_2d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        combined = self.combined(features)
        return self.summary_stats(combined)

    def get_config(self):
        """Return configuration for Keras serialization."""
        config = super().get_config()
        config.update({
            "planet_shape": self.planet_shape,
            "star_shape": self.star_shape,
            "dropout_rate": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the network from its config."""
        return cls(**config)

@keras.saving.register_keras_serializable(package="BayesFlow")
class SimpleMarginalizedFC_1D2D3D(bf.networks.SummaryNetwork):
    def __init__(self, planet_shape, star_shape, dropout_rate=0.1, hidden_dim=16, output_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.planet_shape = tuple(planet_shape)
        self.star_shape = tuple(star_shape)
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.planet_size = int(np.prod(self.planet_shape))
        self.n_rp, self.n_age_planet, self.n_teff_planet = self.planet_shape
        self.n_age_star, self.n_teff_star = self.star_shape

        self._build_layers()

    def _build_layers(self):
        """Builds all the internal layers. This is called by __init__ and build()."""

        # 5 pathways for 1D
        self.pathways_1d = []
        for _ in range(5):
            self.pathways_1d.append([
                keras.layers.Dense(self.hidden_dim // 2, activation='relu'),
            ])

        # 4 pathways for 2D
        self.pathways_2d = []
        for _ in range(4):
            self.pathways_2d.append([
                keras.layers.Dense(self.hidden_dim, activation='relu'),
            ])

        # 1 pathway for 3D (full planet histogram)
        self.pathway_3d = [
            keras.layers.Dense(self.hidden_dim * 2, activation='relu')
        ]

        # Combination layers
        self.combined = keras.layers.Concatenate()
        self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

    def build(self, input_shape):
        """Build method ensures the model can be properly reconstructed."""
        super().build(input_shape)

    def call(self, summary_variables, **kwargs):
        batch_size = summary_variables.shape[0]
        training = kwargs.get("stage") == "training"

        x_planets_flat = summary_variables[:, :self.planet_size]
        x_stars_flat = summary_variables[:, self.planet_size:]

        x_planets = keras.ops.reshape(x_planets_flat, (batch_size,) + self.planet_shape)
        x_stars = keras.ops.reshape(x_stars_flat, (batch_size,) + self.star_shape)

        # 1D marginals
        marginals_1d = [
            keras.ops.sum(x_planets, axis=(2, 3)),
            keras.ops.sum(x_planets, axis=(1, 3)),
            keras.ops.sum(x_planets, axis=(1, 2)),
            keras.ops.sum(x_stars, axis=2),
            keras.ops.sum(x_stars, axis=1)
        ]

        # 2D marginals
        marginals_2d = [
            keras.ops.reshape(keras.ops.sum(x_planets, axis=3), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=2), (batch_size, -1)),
            keras.ops.reshape(keras.ops.sum(x_planets, axis=1), (batch_size, -1)),
            keras.ops.reshape(x_stars, (batch_size, -1))
        ]

        # 3D marginal (full planet histogram, flattened)
        marginal_3d = x_planets_flat

        # Process all distributions
        features = []

        for i, marginal in enumerate(marginals_1d):
            feat = marginal
            for layer in self.pathways_1d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        for i, marginal in enumerate(marginals_2d):
            feat = marginal
            for layer in self.pathways_2d[i]:
                feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
            features.append(feat)

        feat = marginal_3d
        for layer in self.pathway_3d:
            feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
        features.append(feat)

        combined = self.combined(features)
        return self.summary_stats(combined)

    def get_config(self):
        """Return configuration for Keras serialization."""
        config = super().get_config()
        config.update({
            "planet_shape": self.planet_shape,
            "star_shape": self.star_shape,
            "dropout_rate": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the network from its config."""
        return cls(**config)