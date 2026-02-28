import keras
import tensorflow as tf
import bayesflow as bf
import numpy as np

@keras.saving.register_keras_serializable(package="BayesFlow")
class SimpleMarginalizedFC_1D(bf.networks.SummaryNetwork):
	def __init__(self,
				planet_shape,
				rad_bins,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.rad_bins = rad_bins
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	@staticmethod
	def compute_bimodal_metrics_tf(hist, bin_edges, valley):
		"""
		Vectorized bimodal statistics computed inside a Keras model.

		Parameters
		----------
		hist : tf.Tensor
			Shape (batch_size, n_bins)
			Radius histogram counts.

		bin_edges : array-like
			Length n_bins + 1

		valley : float
			Radius valley separating super-Earths and sub-Neptunes.

		Returns
		-------
		tf.Tensor
			Shape (batch_size, 6)

			[mu_se, var_se,
			 mu_sn, var_sn,
			 frac_se, frac_sn]
		"""

		hist = tf.cast(hist, tf.float32)
		bin_edges = tf.convert_to_tensor(bin_edges, dtype=tf.float32)
		bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])  # (n_bins,)

		# Expand for broadcasting
		centers = tf.expand_dims(bin_centers, axis=0)  # (1, n_bins)

		se_mask = tf.cast(bin_centers < valley, tf.float32)
		se_mask = tf.expand_dims(se_mask, 0)
		sn_mask = tf.cast(bin_centers >= valley, tf.float32)
		sn_mask = tf.expand_dims(sn_mask, 0)

		se_counts = hist * se_mask
		sn_counts = hist * sn_mask

		# Totals
		se_total = tf.reduce_sum(se_counts, axis=1, keepdims=True)
		sn_total = tf.reduce_sum(sn_counts, axis=1, keepdims=True)
		total = tf.reduce_sum(hist, axis=1, keepdims=True)

		eps = 1e-8  # numerical stability

		mu_se = tf.reduce_sum(se_counts * centers, axis=1, keepdims=True) \
				/ (se_total + eps)

		mu_sn = tf.reduce_sum(sn_counts * centers, axis=1, keepdims=True) \
				/ (sn_total + eps)

		var_se = tf.reduce_sum(
						se_counts * tf.square(centers - mu_se),
						axis=1,
						keepdims=True
					) / (se_total + eps)

		var_sn = tf.reduce_sum(
						sn_counts * tf.square(centers - mu_sn),
						axis=1,
						keepdims=True
					) / (sn_total + eps)

		frac_se = se_total / (total + eps)
		frac_sn = sn_total / (total + eps)

		return tf.concat([mu_se, var_se,
						mu_sn, var_sn,
						frac_se, frac_sn
						], axis=1)


	def _build_layers(self):
		"""Builds all the internal layers. This is called by __init__ and build()."""

		# 5 pathways for 1D
		self.pathways_1d = []
		for _ in range(3):
			self.pathways_1d.append([
				keras.layers.Dense(self.hidden_dim, activation='relu')
			])

		self.bimodal_encoder = tf.keras.Sequential([
		    tf.keras.layers.Dense(16, activation="swish"),
		    tf.keras.layers.Dense(16, activation="swish")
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

		# radius_hist = summary_variables[:, :self.n_radius_bins]
		# print(self.rad_bins)
		# print(x_planets_flat)

		bimodal_metrics = self.compute_bimodal_metrics_tf(
			x_planets_flat,
			self.rad_bins,
			valley=1.8
		)
		# print(bimodal_metrics)
		# print(bimodal_metrics.shape)

		bimodal_features = self.bimodal_encoder(bimodal_metrics)
		# print(bimodal_features)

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

		features.append(bimodal_features)

		combined = self.combined(features)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"rad_bins": self.rad_bins.tolist(),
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
				rad_bins,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.rad_bins = rad_bins
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	@staticmethod
	def compute_bimodal_metrics_tf(hist, bin_edges, valley):
		"""
		Vectorized bimodal statistics computed inside a Keras model.

		Parameters
		----------
		hist : tf.Tensor
			Shape (batch_size, n_bins)
			Radius histogram counts.

		bin_edges : array-like
			Length n_bins + 1

		valley : float
			Radius valley separating super-Earths and sub-Neptunes.

		Returns
		-------
		tf.Tensor
			Shape (batch_size, 6)

			[mu_se, var_se,
			 mu_sn, var_sn,
			 frac_se, frac_sn]
		"""

		hist = tf.cast(hist, tf.float32)
		bin_edges = tf.convert_to_tensor(bin_edges, dtype=tf.float32)
		bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])  # (n_bins,)

		# Expand for broadcasting
		centers = tf.expand_dims(bin_centers, axis=0)  # (1, n_bins)

		se_mask = tf.cast(bin_centers < valley, tf.float32)
		se_mask = tf.expand_dims(se_mask, 0)
		sn_mask = tf.cast(bin_centers >= valley, tf.float32)
		sn_mask = tf.expand_dims(sn_mask, 0)

		se_counts = hist * se_mask
		sn_counts = hist * sn_mask

		# Totals
		se_total = tf.reduce_sum(se_counts, axis=1, keepdims=True)
		sn_total = tf.reduce_sum(sn_counts, axis=1, keepdims=True)
		total = tf.reduce_sum(hist, axis=1, keepdims=True)

		eps = 1e-8  # numerical stability

		mu_se = tf.reduce_sum(se_counts * centers, axis=1, keepdims=True) \
				/ (se_total + eps)

		mu_sn = tf.reduce_sum(sn_counts * centers, axis=1, keepdims=True) \
				/ (sn_total + eps)

		var_se = tf.reduce_sum(
			se_counts * tf.square(centers - mu_se),
			axis=1,
			keepdims=True
		) / (se_total + eps)

		var_sn = tf.reduce_sum(
			sn_counts * tf.square(centers - mu_sn),
			axis=1,
			keepdims=True
		) / (sn_total + eps)

		frac_se = se_total / (total + eps)
		frac_sn = sn_total / (total + eps)

		return tf.concat([mu_se, var_se,
						mu_sn, var_sn,
						frac_se, frac_sn
						], axis=1)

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

		self.bimodal_encoder = tf.keras.Sequential([
		    tf.keras.layers.Dense(16, activation="swish"),
		    tf.keras.layers.Dense(16, activation="swish")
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

		bimodal_metrics = self.compute_bimodal_metrics_tf(
			x_planets_flat,
			self.rad_bins,
			valley=1.8
		)
		# print(bimodal_metrics)
		# print(bimodal_metrics.shape)

		bimodal_features = self.bimodal_encoder(bimodal_metrics)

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

		features.append(bimodal_features)

		combined = self.combined(features)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"rad_bins": self.rad_bins.tolist(),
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
				rad_bins,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.rad_bins = rad_bins
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	@staticmethod
	def compute_bimodal_metrics_tf(hist, bin_edges, valley):
		"""
		Vectorized bimodal statistics computed inside a Keras model.

		Parameters
		----------
		hist : tf.Tensor
			Shape (batch_size, n_bins)
			Radius histogram counts.

		bin_edges : array-like
			Length n_bins + 1

		valley : float
			Radius valley separating super-Earths and sub-Neptunes.

		Returns
		-------
		tf.Tensor
			Shape (batch_size, 6)

			[mu_se, var_se,
			 mu_sn, var_sn,
			 frac_se, frac_sn]
		"""

		hist = tf.cast(hist, tf.float32)
		bin_edges = tf.convert_to_tensor(bin_edges, dtype=tf.float32)
		bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])  # (n_bins,)

		# Expand for broadcasting
		centers = tf.expand_dims(bin_centers, axis=0)  # (1, n_bins)

		se_mask = tf.cast(bin_centers < valley, tf.float32)
		se_mask = tf.expand_dims(se_mask, 0)
		sn_mask = tf.cast(bin_centers >= valley, tf.float32)
		sn_mask = tf.expand_dims(sn_mask, 0)

		se_counts = hist * se_mask
		sn_counts = hist * sn_mask

		# Totals
		se_total = tf.reduce_sum(se_counts, axis=1, keepdims=True)
		sn_total = tf.reduce_sum(sn_counts, axis=1, keepdims=True)
		total = tf.reduce_sum(hist, axis=1, keepdims=True)

		eps = 1e-8  # numerical stability

		mu_se = tf.reduce_sum(se_counts * centers, axis=1, keepdims=True) \
				/ (se_total + eps)

		mu_sn = tf.reduce_sum(sn_counts * centers, axis=1, keepdims=True) \
				/ (sn_total + eps)

		var_se = tf.reduce_sum(
			se_counts * tf.square(centers - mu_se),
			axis=1,
			keepdims=True
		) / (se_total + eps)

		var_sn = tf.reduce_sum(
			sn_counts * tf.square(centers - mu_sn),
			axis=1,
			keepdims=True
		) / (sn_total + eps)

		frac_se = se_total / (total + eps)
		frac_sn = sn_total / (total + eps)

		return tf.concat([mu_se, var_se,
						mu_sn, var_sn,
						frac_se, frac_sn
						], axis=1)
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

		self.bimodal_encoder = tf.keras.Sequential([
		    tf.keras.layers.Dense(16, activation="swish"),
		    tf.keras.layers.Dense(16, activation="swish")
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

		bimodal_metrics = self.compute_bimodal_metrics_tf(
			x_planets_flat,
			self.rad_bins,
			valley=1.8
		)
		# print(bimodal_metrics)
		# print(bimodal_metrics.shape)

		bimodal_features = self.bimodal_encoder(bimodal_metrics)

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

		features.append(bimodal_features)

		combined = self.combined(features)
		combined = self.combined_dense1(combined)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"rad_bins": self.rad_bins.tolist(),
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
				rad_bins,
				comp_shape,
				dropout_rate=0.1,
				hidden_dim=16,
				output_dim=32,
				**kwargs):

		super().__init__(**kwargs)
		self.planet_shape = planet_shape
		self.rad_bins = rad_bins
		self.comp_shape = tuple(comp_shape)
		self.dropout_rate = dropout_rate
		self.hidden_dim = hidden_dim
		self.output_dim = output_dim

		self.planet_size = int(np.prod(self.planet_shape))
		self.n_rp = self.planet_shape
		self.n_rad, self.n_per = self.comp_shape

		self._build_layers()

	@staticmethod
	def compute_bimodal_metrics_tf(hist, bin_edges, valley):
		"""
		Vectorized bimodal statistics computed inside a Keras model.

		Parameters
		----------
		hist : tf.Tensor
			Shape (batch_size, n_bins)
			Radius histogram counts.

		bin_edges : array-like
			Length n_bins + 1

		valley : float
			Radius valley separating super-Earths and sub-Neptunes.

		Returns
		-------
		tf.Tensor
			Shape (batch_size, 6)

			[mu_se, var_se,
			 mu_sn, var_sn,
			 frac_se, frac_sn]
		"""

		hist = tf.cast(hist, tf.float32)
		bin_edges = tf.convert_to_tensor(bin_edges, dtype=tf.float32)
		bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])  # (n_bins,)

		# Expand for broadcasting
		centers = tf.expand_dims(bin_centers, axis=0)  # (1, n_bins)

		se_mask = tf.cast(bin_centers < valley, tf.float32)
		se_mask = tf.expand_dims(se_mask, 0)
		sn_mask = tf.cast(bin_centers >= valley, tf.float32)
		sn_mask = tf.expand_dims(sn_mask, 0)

		se_counts = hist * se_mask
		sn_counts = hist * sn_mask

		# Totals
		se_total = tf.reduce_sum(se_counts, axis=1, keepdims=True)
		sn_total = tf.reduce_sum(sn_counts, axis=1, keepdims=True)
		total = tf.reduce_sum(hist, axis=1, keepdims=True)

		eps = 1e-8  # numerical stability

		mu_se = tf.reduce_sum(se_counts * centers, axis=1, keepdims=True) \
				/ (se_total + eps)

		mu_sn = tf.reduce_sum(sn_counts * centers, axis=1, keepdims=True) \
				/ (sn_total + eps)

		var_se = tf.reduce_sum(
			se_counts * tf.square(centers - mu_se),
			axis=1,
			keepdims=True
		) / (se_total + eps)

		var_sn = tf.reduce_sum(
			sn_counts * tf.square(centers - mu_sn),
			axis=1,
			keepdims=True
		) / (sn_total + eps)

		frac_se = se_total / (total + eps)
		frac_sn = sn_total / (total + eps)

		return tf.concat([mu_se, var_se,
						mu_sn, var_sn,
						frac_se, frac_sn
						], axis=1)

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

		self.bimodal_encoder = tf.keras.Sequential([
		    tf.keras.layers.Dense(16, activation="swish"),
		    tf.keras.layers.Dense(16, activation="swish")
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

		bimodal_metrics = self.compute_bimodal_metrics_tf(
			x_planets_flat,
			self.rad_bins,
			valley=1.8
		)
		# print(bimodal_metrics)
		# print(bimodal_metrics.shape)

		bimodal_features = self.bimodal_encoder(bimodal_metrics)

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

		features.append(bimodal_features)

		combined = self.combined(features)
		combined = self.combined_dense1(combined)
		return self.summary_stats(combined)

	def get_config(self):
		"""Return configuration for Keras serialization."""
		config = super().get_config()
		config.update({
			"planet_shape": self.planet_shape,
			"rad_bins": self.rad_bins.tolist(),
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

