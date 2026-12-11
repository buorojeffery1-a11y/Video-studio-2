#!/usr/bin/env python3
"""P4-B4 controlled decoder-upscaling ablation.

Uses the unchanged P4-B training/data/loss pipeline. The only experimental
change is replacing the three Conv2DTranspose decoder upsamplers with
nearest-neighbour resize followed by a 3x3 Conv2D projection.
"""
from __future__ import annotations

import train_movi_scene_generator_p4b as base


def resize_conv_model():
    tf = base.tf
    inp = tf.keras.Input((base.SIZE, base.SIZE, base.INPUT_CHANNELS),
                         name="instance_layout_depth")

    def block(x, filters):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same",
                                   use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same",
                                   use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        return tf.keras.layers.Activation("relu")(x)

    def upsample(x, filters):
        x = tf.keras.layers.UpSampling2D(
            size=(2, 2), interpolation="nearest")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same",
                                   use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        return tf.keras.layers.Activation("relu")(x)

    c1 = block(inp, 16)
    p1 = tf.keras.layers.MaxPool2D()(c1)
    c2 = block(p1, 32)
    p2 = tf.keras.layers.MaxPool2D()(c2)
    c3 = block(p2, 64)
    p3 = tf.keras.layers.MaxPool2D()(c3)
    b = block(p3, 96)

    u3 = upsample(b, 64)
    u3 = block(tf.keras.layers.Concatenate()([u3, c3]), 64)
    u2 = upsample(u3, 32)
    u2 = block(tf.keras.layers.Concatenate()([u2, c2]), 32)
    u1 = upsample(u2, 16)
    u1 = block(tf.keras.layers.Concatenate()([u1, c1]), 16)
    out = tf.keras.layers.Conv2D(
        3, 1, activation="sigmoid", name="generated_rgb")(u1)
    return tf.keras.Model(inp, out, name="p4b4_resize_conv_unet")


def main():
    import os
    mode = os.environ.get("P4B4_UPSAMPLING", "resize_conv")
    if mode == "resize_conv":
        base.make_model = resize_conv_model
    elif mode != "transpose":
        raise ValueError("P4B4_UPSAMPLING must be resize_conv or transpose")
    base.main()


if __name__ == "__main__":
    main()
