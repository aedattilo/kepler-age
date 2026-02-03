import keras
import bayesflow as bf
import numpy as np

@keras.saving.register_keras_serializable(package="BayesFlow")
class SimpleMarginalizedFC_1D(bf.networks.SummaryNetwork):
	def __init__(self,
				planet_shape,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	def _build_layers(self):
		"""Builds all the internal layers. This is called by __init__ and build()."""

		# 5 pathways for 1D
		self.pathways_1d = []
		for _ in range(3):
			self.pathways_1d.append([
				keras.layers.Dense(self.hidden_dim, activation='relu')
			])

		# Combination layers
		self.combined = keras.layers.Concatenate()
		self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

	def call(self, summary_variables, training=True, **kwargs):
		# batch_size = summary_variables.shape[0]
		batch_size = keras.ops.shape(summary_variables)[0]
		# training = kwargs.get("stage") == "training"

		x_planets_flat = summary_variables[:, :self.planet_size]
		x_comp_flat = summary_variables[:, self.planet_size:]

		x_planets = keras.ops.reshape(x_planets_flat,
										(batch_size, self.planet_shape)
								)
		x_comp = keras.ops.reshape(x_comp_flat,
										(batch_size, *self.comp_shape)
								)

		# 1D marginals
		marginals_1d = [
			x_planets,
			keras.ops.sum(x_comp, axis=2),
			keras.ops.sum(x_comp, axis=1)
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
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"comp_shape": self.comp_shape,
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
	def __init__(self,
				planet_shape,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	def _build_layers(self):
		"""Builds all the internal layers. This is called by __init__ and build()."""

		# 5 pathways for 1D
		self.pathways_1d = []
		for _ in range(3):
			self.pathways_1d.append([
				keras.layers.Dense(self.hidden_dim, activation='relu')
			])

				# 1 pathway for 3D (full planet histogram)
		self.pathways_2d = [
			keras.layers.Dense(self.hidden_dim, activation='relu'),
			keras.layers.Dropout(self.dropout_rate),
			keras.layers.Dense(self.hidden_dim, activation='relu')
		]

		# Combination layers
		self.combined = keras.layers.Concatenate()
		self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

	def call(self, summary_variables, training=True, **kwargs):
		# batch_size = summary_variables.shape[0]
		batch_size = keras.ops.shape(summary_variables)[0]
		# training = kwargs.get("stage") == "training"

		x_planets_flat = summary_variables[:, :self.planet_size]
		x_comp_flat = summary_variables[:, self.planet_size:]

		x_planets = keras.ops.reshape(x_planets_flat,
										(batch_size, self.planet_shape)
								)
		x_comp = keras.ops.reshape(x_comp_flat,
										(batch_size, *self.comp_shape)
								)

		# 1D marginals
		marginals_1d = [
			x_planets,
			keras.ops.sum(x_comp, axis=2),
			keras.ops.sum(x_comp, axis=1)
		]

		# 2D marginals
		marginals_2d = x_comp_flat

		# Process all distributions
		features = []

		for i, marginal in enumerate(marginals_1d):
			feat = marginal
			for layer in self.pathways_1d[i]:
				feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
			features.append(feat)

		feat = marginals_2d
		for layer in self.pathways_2d:
			feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
		features.append(feat)

		combined = self.combined(features)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"comp_shape": self.comp_shape,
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
class MarginalizedFC_1D(bf.networks.SummaryNetwork):
	def __init__(self,
				planet_shape,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	def _build_layers(self):
		"""Builds all the internal layers. This is called by __init__ and build()."""

		# 5 pathways for 1D
		self.pathways_1d = []
		for _ in range(3):
			self.pathways_1d.append([
				keras.layers.Dense(self.hidden_dim, activation='relu'),
				keras.layers.Dropout(self.dropout_rate),
				keras.layers.Dense(self.hidden_dim, activation='relu')
			])

		# Combination layers
		self.combined = keras.layers.Concatenate()
		self.combined_dense1 = keras.layers.Dense(self.output_dim, activation='tanh')
		self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

	def call(self, summary_variables, training=True, **kwargs):
		# batch_size = summary_variables.shape[0]
		batch_size = keras.ops.shape(summary_variables)[0]
		# training = kwargs.get("stage") == "training"

		x_planets_flat = summary_variables[:, :self.planet_size]
		x_comp_flat = summary_variables[:, self.planet_size:]

		x_planets = keras.ops.reshape(x_planets_flat,
										(batch_size, self.planet_shape)
								)
		x_comp = keras.ops.reshape(x_comp_flat,
										(batch_size, *self.comp_shape)
								)

		# 1D marginals
		marginals_1d = [
			x_planets,
			keras.ops.sum(x_comp, axis=2),
			keras.ops.sum(x_comp, axis=1)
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
		combined = self.combined_dense1(combined)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"comp_shape": self.comp_shape,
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
	def __init__(self,
				planet_shape,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	def _build_layers(self):
		"""Builds all the internal layers. This is called by __init__ and build()."""

		# 5 pathways for 1D
		self.pathways_1d = []
		for _ in range(3):
			self.pathways_1d.append([
				keras.layers.Dense(self.hidden_dim, activation='relu'),
				keras.layers.Dropout(self.dropout_rate),
				keras.layers.Dense(self.hidden_dim, activation='relu')
			])

				# 1 pathway for 3D (full planet histogram)
		self.pathways_2d = [
			keras.layers.Dense(self.hidden_dim, activation='relu'),
			keras.layers.Dropout(self.dropout_rate),
			keras.layers.Dense(self.hidden_dim, activation='relu')
		]

		# Combination layers
		self.combined = keras.layers.Concatenate()
		self.combined_dense1 = keras.layers.Dense(self.output_dim, activation='tanh')
		self.summary_stats = keras.layers.Dense(self.output_dim, activation='tanh')

	def call(self, summary_variables, training=True, **kwargs):
		# batch_size = summary_variables.shape[0]
		batch_size = keras.ops.shape(summary_variables)[0]
		# training = kwargs.get("stage") == "training"

		x_planets_flat = summary_variables[:, :self.planet_size]
		x_comp_flat = summary_variables[:, self.planet_size:]

		x_planets = keras.ops.reshape(x_planets_flat,
										(batch_size, self.planet_shape)
								)
		x_comp = keras.ops.reshape(x_comp_flat,
										(batch_size, *self.comp_shape)
								)

		# 1D marginals
		marginals_1d = [
			x_planets,
			keras.ops.sum(x_comp, axis=2),
			keras.ops.sum(x_comp, axis=1)
		]

		# 2D marginals
		marginals_2d = x_comp_flat

		# Process all distributions
		features = []

		for i, marginal in enumerate(marginals_1d):
			feat = marginal
			for layer in self.pathways_1d[i]:
				feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
			features.append(feat)

		feat = marginals_2d
		for layer in self.pathways_2d:
			feat = layer(feat, training=training) if isinstance(layer, keras.layers.Dropout) else layer(feat)
		features.append(feat)

		combined = self.combined(features)
		combined = self.combined_dense1(combined)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"comp_shape": self.comp_shape,
			"dropout_rate": self.dropout_rate,
			"hidden_dim": self.hidden_dim,
			"output_dim": self.output_dim,
		})
		return config

	@classmethod
	def from_config(cls, config):
		"""Rebuild the network from its config."""
		return cls(**config)

