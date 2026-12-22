import tensorflow as tf

def build_driver(timesteps=6, input_shape=(6, 64)):

    vision_input = tf.keras.Input(shape=input_shape)
    speed_input = tf.keras.Input(shape=(timesteps,), name="speeds")

    speed_features = tf.keras.layers.Dense(32, activation="relu")(speed_input)

    # convolve over time, latent dims are the channels
    x = tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu")(vision_input)
    encoder_out = tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu")(x)

    flattened = tf.keras.layers.Flatten()(encoder_out)

    flattened = tf.keras.layers.Flatten()(encoder_out)

    merged_features = tf.keras.layers.Concatenate()([flattened, speed_features]) # concatenate

    x = tf.keras.layers.Dense(256, activation="relu")(merged_features)
    x = tf.keras.layers.Dense(64, activation="relu")(x)

    # steering distribution
    steering_mu = tf.keras.layers.Dense(1, activation="tanh", name="steering_mu")(x)
    steering_std_raw = tf.keras.layers.Dense(1, activation=None, name="steering_std_raw")(x)

    # throttle distribution
    throttle_mu = tf.keras.layers.Dense(1, activation="sigmoid", name="throttle_mu")(x)
    throttle_std_raw = tf.keras.layers.Dense(1, activation=None, name="throttle_std_raw")(x)

    # critic dense
    x = tf.keras.layers.Dense(64, activation="relu")(merged_features)
    x = tf.keras.layers.Dense(32, activation="relu")(x)

    # value for ppo
    value = tf.keras.layers.Dense(1, activation=None, name="value")(x)

    return tf.keras.Model(
        [vision_input, speed_input],
        [steering_mu, steering_std_raw, throttle_mu, throttle_std_raw, value]
    )