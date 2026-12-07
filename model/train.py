"""Train MobileNetV2 transfer learning model from prepared image folders."""

import argparse
import json
from pathlib import Path

import tensorflow as tf

IMAGE_SIZE = (224, 224)
TARGET_CLASSES = {
    f"{fruit}_{stage}"
    for fruit in ("apple", "banana", "tomato")
    for stage in ("unripe", "ripe", "overripe")
}


def image_dataset(folder, batch_size, shuffle, seed=42):
    return tf.keras.utils.image_dataset_from_directory(
        folder,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
        shuffle=shuffle,
        seed=seed,
    ).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes):
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
        ],
        name="training_augmentation",
    )
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="fruit_features")(x)
    x = tf.keras.layers.Dropout(0.35, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classes")(x)
    model = tf.keras.Model(inputs, outputs, name="fruit_ripeness_mobilenetv2")
    return model, backbone


def train(
    data_dir,
    output_dir,
    epochs=5,
    fine_tune_epochs=3,
    batch_size=32,
    allow_partial=False,
):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    train_dir, val_dir = data_dir / "train", data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError("Expected train/ and val/ subfolders. Run model/preprocess.py first.")
    class_names = sorted(path.name for path in train_dir.iterdir() if path.is_dir())
    if len(class_names) < 2:
        raise ValueError("Training requires at least two class folders.")
    if not allow_partial:
        missing = sorted(TARGET_CLASSES - set(class_names))
        if missing:
            raise ValueError(
                "The dataset is missing requested classes: "
                + ", ".join(missing)
                + ". Add examples for all nine classes, or use --allow-partial for a demo model."
            )
    val_classes = sorted(path.name for path in val_dir.iterdir() if path.is_dir())
    if class_names != val_classes:
        raise ValueError("Training and validation folders must contain the same class folders.")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    train_data = image_dataset(train_dir, batch_size, shuffle=True)
    val_data = image_dataset(val_dir, batch_size, shuffle=False)
    model, backbone = build_model(len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    checkpoint = output_dir / "fruit_ripeness.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_accuracy", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.25, patience=2, min_lr=1e-6
        ),
    ]
    print("Stage 1: train classification head with the pretrained backbone frozen.")
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=epochs,
        callbacks=callbacks,
    )

    if fine_tune_epochs > 0:
        print("Stage 2: fine-tune the top MobileNetV2 layers.")
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_data,
            validation_data=val_data,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
        )
    model.save(checkpoint)
    print(f"Saved model: {checkpoint}")
    print(f"Saved class list: {output_dir / 'class_names.json'}")
    return model, class_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Train with available classes even if some requested fruit/stage labels are missing",
    )
    args = parser.parse_args()
    train(
        args.data_dir,
        args.output_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        allow_partial=args.allow_partial,
    )


if __name__ == "__main__":
    main()
