# input shape of 128x160 (resize from 120x160)
# u net encoder

import tensorflow as tf

def down_block(x):
    x = tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", strides=2, padding="same",
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return x

def up_block(x):
    x = tf.keras.layers.Conv2DTranspose(
        64, (3, 3), activation="relu", strides=2, padding="same",
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return x

def build_lane_net(input_shape=(128, 160, 3)):
    inputs = tf.keras.Input(shape=input_shape)

    # one downsample to (64, 80)
    down1 = down_block(inputs)

    # bottleneck conv (no further shrink)    
    bottleneck = tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu", padding="same"
    )(down1)
    bottleneck = tf.keras.layers.BatchNormalization()(bottleneck)

    # skip connection at (64, 80)
    skip1 = tf.keras.layers.Concatenate()([bottleneck, down1])

    # upsample back
    up1 = up_block(skip1)

    # skip connection at (128, 160)
    skip2 = tf.keras.layers.Concatenate()([up1, inputs])

    # classification head
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(skip2)
    out_map = tf.keras.layers.Conv2D(1, (1, 1), activation=None, padding="same")(x)

    return tf.keras.Model(inputs=inputs, outputs=out_map)