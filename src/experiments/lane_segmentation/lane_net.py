# uses shape 480x360 (keras needs 360x480x3)

import tensorflow as tf

def conv_block(x, filters, dilation=1):
    for _ in range(2):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same",
                          dilation_rate=dilation, use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
    return x

def up_block(x, skip, filters):
    x = tf.keras.layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    x = tf.keras.layers.Concatenate()([x, skip])
    return conv_block(x, filters)

def build_lane_net(shape=(360, 480, 3)):
    inputs = tf.keras.Input(shape=shape)

    # encoder
    s1 = conv_block(inputs, 32) # 360x480
    x = tf.keras.layers.MaxPooling2D()(s1)
    
    s2 = conv_block(x, 64) # 180x240
    x = tf.keras.layers.MaxPooling2D()(s2)

    s3 = conv_block(x, 128) # 90x120
    x = tf.keras.layers.MaxPooling2D()(s3) # 45x60

    # bottleneck (dilated convs see more of the road for context)
    x = conv_block(x, 256)
    x = conv_block(x, 256, dilation=2)
    x = tf.keras.layers.Dropout(0.3)(x)

    # decoder with skip connections
    x = up_block(x, s3, 128) # 90x120
    x = up_block(x, s2, 64) # 180x240
    x = up_block(x, s1, 32) # 360x480

    # 1-channel binary mask
    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, outputs, name="lane_net")