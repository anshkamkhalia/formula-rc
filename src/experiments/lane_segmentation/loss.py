import tensorflow as tf

def bce_dice_loss(y_true, y_pred, bce_weight=0.5, dice_weight=0.5, smooth=1e-6):

    # calculate bce portion
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=y_pred)
    bce = tf.reduce_mean(bce)

    # soft dice loss
    probs = tf.math.sigmoid(y_pred)
    axes = tuple(range(1, len(probs.shape)))

    intersection = tf.reduce_sum(probs * y_true, axis=axes)
    cardin = tf.reduce_sum(probs + y_true, axis=axes)
    dice_score = (2.0 * intersection + smooth) / (cardin + smooth)
    dice_loss = 1.0 - tf.reduce_mean(dice_score)

    return bce_weight * bce + dice_weight * dice_loss