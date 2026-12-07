"""Evaluate a saved model and create a test-set confusion matrix image."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


def evaluate(data_dir, model_path, classes_path, output_dir, batch_size=32):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    model_path, classes_path = Path(model_path), Path(classes_path)
    class_names = json.loads(classes_path.read_text(encoding="utf-8"))
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
        class_names=class_names,
    )
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    model = tf.keras.models.load_model(model_path)
    y_true, y_pred = [], []
    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probabilities, axis=1).tolist())

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    accuracy = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(
        json.dumps({"accuracy": accuracy, "classes": class_names, "report": report}, indent=2),
        encoding="utf-8",
    )

    figure_size = max(7, len(class_names) * 0.8)
    fig, ax = plt.subplots(figsize=(figure_size, figure_size * 0.8))
    image = ax.imshow(matrix, cmap="YlGn", interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"Test confusion matrix · accuracy {accuracy:.1%}",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "#193b2a",
            )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Saved evaluation files in {output_dir}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed/test")
    parser.add_argument("--model", default="model/fruit_ripeness.keras")
    parser.add_argument("--classes", default="model/class_names.json")
    parser.add_argument("--output-dir", default="model/evaluation")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    evaluate(args.data_dir, args.model, args.classes, args.output_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
