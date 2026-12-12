#!/usr/bin/env python3
"""P5-C: prompt-encoder FiLM conditioning for the frozen P4-C5 scene generator.

This is a constrained MOVi-A attribute-prompt experiment, not free-form language
understanding or general text-to-video. The P4-C5 graph and weights are reused.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

ROOT = Path(__file__).resolve().parents[2]
P5B_PATH = ROOT / "buoron/scripts/train_movi_scene_generator_p5b.py"
SPEC = importlib.util.spec_from_file_location("p5b_helpers", P5B_PATH)
p5b = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p5b)

SIZE = 96
BASE_CHANNELS = 25
WORDS = p5b.WORDS
EXPECTED_CHECKPOINT_SHA256 = "0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153"


@tf.keras.utils.register_keras_serializable(package="P5C")
class FiLM(tf.keras.layers.Layer):
    """Feature-wise linear modulation; zero initialization is an identity map."""

    def __init__(self, channels: int, **kwargs):
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.to_affine = tf.keras.layers.Dense(
            2 * self.channels,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            name="prompt_to_scale_shift",
        )

    def call(self, inputs):
        feature, prompt_embedding = inputs
        affine = self.to_affine(prompt_embedding)
        gamma, beta = tf.split(affine, 2, axis=-1)
        gamma = tf.reshape(gamma, (-1, 1, 1, self.channels))
        beta = tf.reshape(beta, (-1, 1, 1, self.channels))
        return feature * (1.0 + gamma) + beta

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels})
        return config


def verify_checkpoint(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(
            "P4-C5 checkpoint SHA-256 mismatch: "
            f"expected {EXPECTED_CHECKPOINT_SHA256}, got {digest}"
        )
    return digest


def build_p5c(checkpoint: Path):
    """Rebuild the P4-C5 U-Net with zero-start FiLM at four feature scales."""
    base = tf.keras.models.load_model(checkpoint, compile=False)
    if base.input_shape[-1] != BASE_CHANNELS:
        raise ValueError(f"Expected {BASE_CHANNELS} P4-C5 channels, got {base.input_shape}")

    # P4-C5 is a frozen reference: only the new prompt encoder and FiLM adapters train.
    for layer in base.layers:
        layer.trainable = False

    scene = tf.keras.Input((SIZE, SIZE, BASE_CHANNELS), name="scene_layout_appearance")
    prompt = tf.keras.Input((len(WORDS),), name="attribute_prompt_vector")
    prompt_embedding = tf.keras.layers.Dense(
        64, activation="gelu", name="prompt_encoder_dense_1"
    )(prompt)
    prompt_embedding = tf.keras.layers.Dense(
        64, activation="gelu", name="prompt_encoder_dense_2"
    )(prompt_embedding)

    def apply(name, value=None):
        layer = base.get_layer(name)
        return layer if value is None else layer(value)

    def block(value, first_conv, first_bn, first_act,
              second_conv, second_bn, second_act):
        value = apply(first_conv, value)
        value = apply(first_bn, value)
        value = apply(first_act, value)
        value = apply(second_conv, value)
        value = apply(second_bn, value)
        return apply(second_act, value)

    # Encoder: these are the original P4-C5 layers and retain their weights.
    c1 = block(scene, "conv2d", "batch_normalization", "activation",
               "conv2d_1", "batch_normalization_1", "activation_1")
    p1 = apply("max_pooling2d", c1)
    c2 = block(p1, "conv2d_2", "batch_normalization_2", "activation_2",
               "conv2d_3", "batch_normalization_3", "activation_3")
    p2 = apply("max_pooling2d_1", c2)
    c3 = block(p2, "conv2d_4", "batch_normalization_4", "activation_4",
               "conv2d_5", "batch_normalization_5", "activation_5")
    p3 = apply("max_pooling2d_2", c3)
    bottleneck = block(p3, "conv2d_6", "batch_normalization_6", "activation_6",
                       "conv2d_7", "batch_normalization_7", "activation_7")
    bottleneck = FiLM(96, name="film_bottleneck")([bottleneck, prompt_embedding])

    # Decoder: reuse the exact P4-C5 upsampling, skip, convolution and RGB layers.
    d3 = apply("conv2d_transpose", bottleneck)
    d3 = apply("concatenate")([d3, c3])
    d3 = block(d3, "conv2d_8", "batch_normalization_8", "activation_8",
               "conv2d_9", "batch_normalization_9", "activation_9")
    d3 = FiLM(64, name="film_decoder_24px")([d3, prompt_embedding])

    d2 = apply("conv2d_transpose_1", d3)
    d2 = apply("concatenate_1")([d2, c2])
    d2 = block(d2, "conv2d_10", "batch_normalization_10", "activation_10",
               "conv2d_11", "batch_normalization_11", "activation_11")
    d2 = FiLM(32, name="film_decoder_48px")([d2, prompt_embedding])

    d1 = apply("conv2d_transpose_2", d2)
    d1 = apply("concatenate_2")([d1, c1])
    d1 = block(d1, "conv2d_12", "batch_normalization_12", "activation_12",
               "conv2d_13", "batch_normalization_13", "activation_13")
    d1 = FiLM(16, name="film_decoder_96px")([d1, prompt_embedding])

    rgb = apply("generated_rgb", d1)
    model = tf.keras.Model([scene, prompt], rgb, name="p5c_prompt_film_unet")
    return base, model


def identity_check(base, model):
    rng = np.random.default_rng(20261212)
    scene = rng.random((2, SIZE, SIZE, BASE_CHANNELS), dtype=np.float32)
    prompts = np.zeros((2, len(WORDS)), dtype=np.float32)
    prompts[0, 0] = 1.0
    prompts[0, 4] = 1.0
    prompts[1, 3] = 1.0
    prompts[1, 6] = 1.0
    expected = base(scene, training=False).numpy()
    actual = model([scene, prompts], training=False).numpy()
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.isfinite(max_error) or max_error > 1e-5:
        raise AssertionError(
            f"Zero-initialized FiLM must reproduce P4-C5; max abs error={max_error}"
        )
    return max_error


def dataset_for(ds, batch_size: int, prompt_order=None, shuffle=False):
    samples = list(tfds.as_numpy(ds))
    vectors = [p5b.prompt(sample) for sample in samples]
    if prompt_order is not None:
        if sorted(prompt_order) != list(range(len(samples))):
            raise ValueError("prompt_order must be a permutation of clip indices")
        vectors = [vectors[i] for i in prompt_order]

    signature = (
        (
            tf.TensorSpec((SIZE, SIZE, BASE_CHANNELS), tf.float32),
            tf.TensorSpec((len(WORDS),), tf.float32),
        ),
        tf.TensorSpec((SIZE, SIZE, 3), tf.float32),
    )

    def generate():
        for sample, vector in zip(samples, vectors):
            for expanded_frame, target in p5b.clip_frames(sample, vector):
                # P5-B appends 15 spatial prompt maps to the 25-channel scene.
                # P5-C conditions through its separate 15-value FiLM input, so
                # retain only the original P4-C5 scene channels here.
                scene_frame = expanded_frame[..., :BASE_CHANNELS]
                if scene_frame.shape != (SIZE, SIZE, BASE_CHANNELS):
                    raise ValueError(
                        f"Expected P4-C5 scene shape {(SIZE, SIZE, BASE_CHANNELS)}, "
                        f"got {scene_frame.shape}"
                    )
                yield (scene_frame, vector), target

    dataset = tf.data.Dataset.from_generator(generate, output_signature=signature)
    if shuffle:
        dataset = dataset.shuffle(256, seed=20261212, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    return dataset.batch(batch_size).with_options(options).prefetch(1)


def score(model, dataset):
    mae_sum = psnr_sum = ssim_sum = 0.0
    frames = 0
    for (scene, prompt), target in dataset:
        prediction = model([scene, prompt], training=False)
        count = int(target.shape[0])
        mae_sum += float(tf.reduce_sum(tf.reduce_mean(tf.abs(target - prediction), [1, 2, 3])))
        psnr_sum += float(tf.reduce_sum(tf.image.psnr(target, prediction, max_val=1.0)))
        ssim_sum += float(tf.reduce_sum(tf.image.ssim(target, prediction, max_val=1.0, filter_size=7)))
        frames += count
    if not frames:
        raise ValueError("Evaluation dataset produced no frames")
    return {
        "frames": frames,
        "mae": mae_sum / frames,
        "psnr_db": psnr_sum / frames,
        "ssim": ssim_sum / frames,
    }


def score_baseline(base, dataset):
    """Evaluate the frozen P4-C5 renderer on the same held-out frames."""
    mae_sum = psnr_sum = ssim_sum = 0.0
    frames = 0
    for (scene, _prompt), target in dataset:
        prediction = base(scene, training=False)
        count = int(target.shape[0])
        mae_sum += float(tf.reduce_sum(tf.reduce_mean(tf.abs(target - prediction), [1, 2, 3])))
        psnr_sum += float(tf.reduce_sum(tf.image.psnr(target, prediction, max_val=1.0)))
        ssim_sum += float(tf.reduce_sum(tf.image.ssim(target, prediction, max_val=1.0, filter_size=7)))
        frames += count
    if not frames:
        raise ValueError("Baseline evaluation dataset produced no frames")
    return {"frames": frames, "mae": mae_sum / frames,
            "psnr_db": psnr_sum / frames, "ssim": ssim_sum / frames}


def random_derangements(n, count=9, seed=20261212):
    if n < 2:
        raise ValueError("At least two held-out clips are required for prompt shuffling")
    if n <= 4:
        return [list(p) for p in itertools.permutations(range(n))
                if all(i != p[i] for i in range(n))]
    rng = np.random.default_rng(seed)
    found = []
    seen = set()
    while len(found) < count:
        candidate = tuple(int(x) for x in rng.permutation(n))
        if all(i != candidate[i] for i in range(n)) and candidate not in seen:
            found.append(list(candidate))
            seen.add(candidate)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true",
                        help="Build the model and verify exact baseline identity; never trains.")
    parser.add_argument("--train", action="store_true",
                        help="Explicitly enable the CPU training pilot.")
    parser.add_argument("--train-clips", type=int, default=64)
    parser.add_argument("--validation-clips", type=int, default=8)
    parser.add_argument("--test-clips", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.verify_only and args.train:
        parser.error("--verify-only and --train cannot be used together")
    if not args.verify_only and not args.train:
        parser.error("Choose --verify-only or explicitly opt in with --train")
    if args.train and min(args.train_clips, args.validation_clips,
                          args.test_clips, args.epochs, args.batch_size) < 1:
        parser.error("training counts, epochs and batch size must be positive")

    digest = verify_checkpoint(args.checkpoint)
    tf.keras.utils.set_random_seed(20261212)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base, model = build_p5c(args.checkpoint)
    max_error = identity_check(base, model)
    print(json.dumps({
        "phase": "P5-C",
        "architecture": "prompt encoder + four-scale FiLM",
        "checkpoint_sha256": digest,
        "baseline_identity_max_abs_error": max_error,
        "baseline_layers_reused": len(base.layers),
        "new_trainable_conditioning": "two Dense prompt-encoder layers and four zero-start FiLM adapters",
        "training_started": False,
    }, indent=2), flush=True)

    if args.verify_only:
        result = {
            "phase": "P5-C",
            "status": "ARCHITECTURE_VERIFIED",
            "checkpoint_sha256": digest,
            "baseline_identity_max_abs_error": max_error,
            "training_started": False,
            "note": "Verification only. No dataset download, training, or checkpoint modification occurred.",
        }
        (args.output_dir / "p5c_verification.json").write_text(json.dumps(result, indent=2))
        return

    if args.test_clips < 2:
        parser.error("--test-clips must be at least 2 for a prompt-shuffle control")

    tv = tfds.load(
        "movi_a/128x128",
        split=f"train[:{args.train_clips + args.validation_clips}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )
    train_ds = tv.take(args.train_clips)
    val_ds = tv.skip(args.train_clips).take(args.validation_clips)
    test_ds = tfds.load(
        "movi_a/128x128",
        split=f"validation[:{args.test_clips}]",
        data_dir="gs://kubric-public/tfds",
        shuffle_files=False,
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=1e-5),
        loss=p5b.loss,
    )
    history = model.fit(
        dataset_for(train_ds, args.batch_size, shuffle=True),
        validation_data=dataset_for(val_ds, args.batch_size),
        steps_per_epoch=math.ceil(args.train_clips * 24 / args.batch_size),
        validation_steps=math.ceil(args.validation_clips * 24 / args.batch_size),
        epochs=args.epochs,
        verbose=2,
    )
    model.save(args.output_dir / "p5c_text_film.keras")

    matched = score(model, dataset_for(test_ds, args.batch_size))
    derangements = random_derangements(args.test_clips)
    shuffled_scores = [
        score(model, dataset_for(test_ds, args.batch_size, prompt_order=order))
        for order in derangements
    ]
    shuffled_mean = {
        key: float(np.mean([row[key] for row in shuffled_scores]))
        for key in ("mae", "psnr_db", "ssim")
    }
    baseline_score = score_baseline(base, dataset_for(test_ds, args.batch_size))
    trainable_parameter_count = int(sum(np.prod(weight.shape) for weight in model.trainable_weights))
    result = {
        "phase": "P5-C",
        "status": "COMPLETED",
        "dataset": "synthetic Kubric MOVi-A",
        "checkpoint_sha256": digest,
        "architecture": {
            "prompt_vocabulary": WORDS,
            "prompt_encoder": ["Dense(64, gelu)", "Dense(64, gelu)"],
            "conditioning": "FiLM scale/shift at 12x12, 24x24, 48x48 and 96x96 features",
            "fiLM_initialization": "zero affine weights and biases; exact P4-C5 identity before training",
        },
        "training": {
            "train_clips": args.train_clips,
            "validation_clips": args.validation_clips,
            "test_clips": args.test_clips,
            "epochs_completed": len(history.history.get("loss", [])),
            "learning_rate": 1e-5,
            "batch_size": args.batch_size,
            "trainable_parameter_count": trainable_parameter_count,
            "frozen_p4c5_layers": len(base.layers),
        },
        "evaluation": {
            "frozen_p4c5_baseline": baseline_score,
            "text_matched": matched,
            "text_shuffled_mean": shuffled_mean,
            "text_shuffled_each_derangement": shuffled_scores,
            "derangements": derangements,
        },
        "limitations": [
            "The prompt is a fixed MOVi-A attribute vocabulary, not unrestricted natural language.",
            "This experiment tests structured attribute prompts on synthetic scenes, not real photographs.",
            "It is a single-frame scene renderer, not a general-purpose text-to-video model.",
            "The frozen P4-C5 baseline remains the trusted reference; P5-C must pass matched-vs-shuffled and baseline comparisons before promotion.",
        ],
    }
    (args.output_dir / "p5c_results.json").write_text(json.dumps(result, indent=2))
    (args.output_dir / "P5C_RESULTS.md").write_text(
        "# P5-C FiLM Text-Conditioning Pilot\n\n" + json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
