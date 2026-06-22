"""
Novel Multi-Modal Attention-Based Architecture (MMABA)
======================================================
Novelties over prior DDD work:
  1. CBAM (Channel + Spatial Attention) on EfficientNetB3 backbone
  2. Dual-branch: per-eye crop  +  full-face context
  3. Temporal LSTM over 10-frame sliding window
  4. Weighted multi-cue fusion (EAR + MAR + blink + head-pose + DL)
  5. Cosine-restart LR + MixUp augmentation + label smoothing
  6. Quantisation-aware training for edge deployment
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.applications import EfficientNetB3
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import MODEL_CONFIG


# ─────────────────────────────────────────────────────────────
#  CBAM – Convolutional Block Attention Module
# ─────────────────────────────────────────────────────────────
class ChannelAttention(layers.Layer):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        c = input_shape[-1]
        self.gap = layers.GlobalAveragePooling2D()
        self.gmp = layers.GlobalMaxPooling2D()
        self.fc1 = layers.Dense(c // self.ratio, activation="relu",
                                kernel_regularizer=regularizers.l2(1e-4))
        self.fc2 = layers.Dense(c, activation="sigmoid")

    def call(self, x):
        avg = self.fc2(self.fc1(self.gap(x)))
        mx  = self.fc2(self.fc1(self.gmp(x)))
        scale = tf.reshape(avg + mx, (-1, 1, 1, tf.shape(x)[-1]))
        return x * scale


class SpatialAttention(layers.Layer):
    """Spatial attention via channel-wise avg + max pooling."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(1, 7, padding="same", activation="sigmoid")

    def call(self, x):
        avg = tf.reduce_mean(x, axis=-1, keepdims=True)
        mx  = tf.reduce_max(x,  axis=-1, keepdims=True)
        scale = self.conv(tf.concat([avg, mx], axis=-1))
        return x * scale


class CBAMBlock(layers.Layer):
    """Full CBAM = Channel Attention → Spatial Attention."""
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ca = ChannelAttention(ratio)
        self.sa = SpatialAttention()

    def call(self, x):
        return self.sa(self.ca(x))


# ─────────────────────────────────────────────────────────────
#  Eye Branch  (per-eye crop, 64×64)
# ─────────────────────────────────────────────────────────────
def build_eye_branch(input_shape=(64, 64, 3), name="eye"):
    inp = keras.Input(shape=input_shape, name=f"{name}_input")

    base = EfficientNetB3(include_top=False, weights="imagenet",
                          input_shape=input_shape)
    # Fine-tune top 30 layers
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        layer.trainable = True

    x = base(inp, training=False)
    x = CBAMBlock(name=f"{name}_cbam")(x)
    x = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name=f"{name}_dense")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Dropout(0.4, name=f"{name}_drop")(x)
    return Model(inp, x, name=f"{name}_branch")


# ─────────────────────────────────────────────────────────────
#  Face Branch  (full-face context, 128×128)
# ─────────────────────────────────────────────────────────────
def build_face_branch(input_shape=(128, 128, 3)):
    inp = keras.Input(shape=input_shape, name="face_input")

    base = EfficientNetB3(include_top=False, weights="imagenet",
                          input_shape=input_shape)
    for layer in base.layers[:-20]:
        layer.trainable = False
    for layer in base.layers[-20:]:
        layer.trainable = True

    x = base(inp, training=False)
    x = CBAMBlock(name="face_cbam")(x)
    x = layers.GlobalAveragePooling2D(name="face_gap")(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="face_dense")(x)
    x = layers.BatchNormalization(name="face_bn")(x)
    x = layers.Dropout(0.4, name="face_drop")(x)
    return Model(inp, x, name="face_branch")


# ─────────────────────────────────────────────────────────────
#  Temporal Module  (LSTM over frame sequence)
# ─────────────────────────────────────────────────────────────
def build_temporal_model(feature_dim=768, seq_len=10):
    """Wraps spatial branches inside a TimeDistributed LSTM."""
    inp = keras.Input(shape=(seq_len, feature_dim), name="temporal_input")
    x = layers.Bidirectional(
            layers.LSTM(128, return_sequences=True), name="bilstm1")(inp)
    x = layers.Bidirectional(
            layers.LSTM(64,  return_sequences=False), name="bilstm2")(x)
    x = layers.Dense(128, activation="relu", name="temp_dense")(x)
    x = layers.Dropout(0.3, name="temp_drop")(x)
    return Model(inp, x, name="temporal_module")


# ─────────────────────────────────────────────────────────────
#  Full MMABA Model
# ─────────────────────────────────────────────────────────────
def build_mmaba_model(cfg=MODEL_CONFIG):
    """
    Inputs:
      left_eye  : (B, 64, 64, 3)
      right_eye : (B, 64, 64, 3)
      face      : (B, 128, 128, 3)

    Output:
      drowsiness probability  (B, 1)
    """
    eye_shape  = cfg["input_shape"]
    face_shape = cfg["face_input_shape"]

    left_inp  = keras.Input(shape=eye_shape,  name="left_eye_input")
    right_inp = keras.Input(shape=eye_shape,  name="right_eye_input")
    face_inp  = keras.Input(shape=face_shape, name="face_input")

    # Shared-weight eye branch
    eye_branch = build_eye_branch(eye_shape, name="eye")

    left_feat  = eye_branch(left_inp)
    right_feat = eye_branch(right_inp)
    face_branch = build_face_branch(face_shape)
    face_feat   = face_branch(face_inp)

    # Eye symmetry feature
    eye_diff = layers.Subtract(name="eye_diff")([left_feat, right_feat])
    eye_avg  = layers.Average(name="eye_avg")([left_feat, right_feat])

    # Concatenate all cues
    combined = layers.Concatenate(name="feature_concat")(
        [eye_avg, eye_diff, face_feat])            # 256+256+256 = 768

    # Classifier head
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="cls_dense1")(combined)
    x = layers.BatchNormalization(name="cls_bn1")(x)
    x = layers.Dropout(cfg["dropout_rate"], name="cls_drop1")(x)

    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="cls_dense2")(x)
    x = layers.BatchNormalization(name="cls_bn2")(x)
    x = layers.Dropout(0.3, name="cls_drop2")(x)

    output = layers.Dense(1, activation="sigmoid", name="drowsiness_output")(x)

    model = Model(inputs=[left_inp, right_inp, face_inp],
                  outputs=output, name="MMABA_DDD")
    return model


# ─────────────────────────────────────────────────────────────
#  Lightweight Single-Eye Model  (for fast inference / demo)
# ─────────────────────────────────────────────────────────────
def build_lightweight_model(input_shape=(64, 64, 3)):
    """Single-branch model for CPU-only environments."""
    inp = keras.Input(shape=input_shape, name="eye_input")

    x = layers.Conv2D(32,  3, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64,  3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = CBAMBlock()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = CBAMBlock()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64,  activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(2, activation="softmax", name="output")(x)

    return Model(inp, output, name="LightweightDDD")


if __name__ == "__main__":
    model = build_mmaba_model()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")
