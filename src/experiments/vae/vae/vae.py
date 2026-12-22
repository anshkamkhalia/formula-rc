import tensorflow as tf
import numpy as np

class VAE(tf.keras.Model):

    def __init__(self, latent_dim=64, img_shape=(120, 160, 3), n_domains=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_shape = img_shape
        self.n_domains = n_domains # 0 = sim, 1 = real

        self.encoder = self.build_encoder()
        self.mu = tf.keras.layers.Dense(latent_dim)
        self.logvar = tf.keras.layers.Dense(latent_dim)
        self.decoder = self.build_decoder()

    def build_encoder(self):
        inputs = tf.keras.Input(shape=self.img_shape)

        x = tf.keras.layers.Conv2D(32, (3, 3), strides=2, padding="same")(inputs) # (60, 80, 32)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation(tf.keras.activations.swish)(x)

        x = tf.keras.layers.Conv2D(64, (5, 5), strides=2, padding="same")(x) # (30, 40, 64)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation(tf.keras.activations.swish)(x)

        x = tf.keras.layers.Conv2D(128, (3, 3), strides=1, padding="same")(x) # (30, 40, 128)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation(tf.keras.activations.swish)(x)

        self.feat_shape = tuple(x.shape[1:])
        out = tf.keras.layers.Flatten()(x)

        return tf.keras.Model(inputs, out, name="encoder_backbone")

    def build_decoder(self):
        # latent + one-hot domain label
        latent_inputs = tf.keras.Input(shape=(self.latent_dim + self.n_domains,))
        x = tf.keras.layers.Dense(int(np.prod(self.feat_shape)), activation="swish")(latent_inputs)
        x = tf.keras.layers.Reshape(self.feat_shape)(x)

        x = tf.keras.layers.Conv2DTranspose(128, 3, strides=2, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("swish")(x)

        x = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("swish")(x)

        x = tf.keras.layers.Conv2DTranspose(32, 3, strides=1, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("swish")(x)

        x = tf.keras.layers.Conv2D(3, 3, strides=1, padding="same")(x)
        outputs = tf.keras.layers.Activation("sigmoid")(x)

        return tf.keras.Model(latent_inputs, outputs, name="decoder")

    def encode(self, x, training=False):
        h = self.encoder(x, training=training)
        mu = self.mu(h)
        logvar = tf.clip_by_value(self.logvar(h), -10.0, 10.0)
        return mu, logvar

    def decode(self, z, domain, training=False):
        d = tf.one_hot(tf.cast(domain, tf.int32), self.n_domains)
        return self.decoder(tf.concat([z, d], axis=-1), training=training)

    def call(self, inputs, training=False):
        x, domain = inputs
        mu, logvar = self.encode(x, training=training)
        z = mu + tf.math.exp(0.5 * logvar) * tf.random.normal(tf.shape(mu))
        recon = self.decode(z, domain, training=training)
        return recon, mu, logvar