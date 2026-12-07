# Orchard Eye · Fruit Ripeness Detection

A lightweight Flask demo that classifies one fruit image into a joint
fruit-and-ripeness label. The starter model uses MobileNetV2 pretrained on
ImageNet, a small classification head, and optional fine-tuning.

## What is included

- A responsive upload-and-preview interface with a confidence readout.
- A Flask POST /predict API and /health status endpoint.
- Image resizing, duplicate removal, and seeded 80/10/10 train/validation/test
  splitting.
- MobileNetV2 training with horizontal flips, small rotations, brightness
  changes, early stopping, checkpointing, learning-rate reduction, and
  fine-tuning.
- Held-out classification report, JSON metrics, and a confusion-matrix image.
- A Colab notebook at notebooks/fruit_ripeness_training.ipynb.

The default target labels are apple, banana, and tomato, each with unripe,
ripe, and overripe stages. The training script detects incomplete class
coverage and refuses to call a partial model complete.

## Dataset

The [Fruits Fresh and Rotten for Classification dataset on Kaggle](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
is a useful starting point for freshness examples. It labels apples, bananas,
and oranges as fresh or rotten; these two labels can be mapped to ripe and
overripe, but they cannot provide unripe images and do not include tomatoes.

For more stage labels, the [Fruit Ripeness Level dataset on Kaggle](https://www.kaggle.com/datasets/dudinurdiyansah/fruit-ripeness-level-dataset)
has multiple fruit types and unripe, ripe, and overripe folders, including
apples and bananas. It does not list tomatoes among its seven fruit types.
Tomato examples can be added from a separate labeled source, such as the
[tomato ripeness image dataset on Hugging Face](https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection),
which includes raw, half-ripe, ripe, and rotten crops. Folder names like
raw map to unripe, half_ripe to ripe, and rotten to overripe.

Combine image folders under one source directory. Accepted examples include:

```text
data/raw/
├── apple/
│   ├── unripe/
│   ├── ripe/
│   └── overripe/
├── banana/
│   ├── unripe/
│   ├── ripe/
│   └── overripe/
└── tomato/
    ├── unripe/
    ├── ripe/
    └── overripe/
```

Folder names can also be combined, such as RipeApple, rottenbananas, or
unripe tomato. Fresh maps to ripe; rotten, spoiled, and decayed map to
overripe. Add at least three usable images to every class so all three splits
can include an example. Include a non_fruit/ folder with unrelated images if
you want the model to learn an explicit non-fruit class.

## Setup and run locally

Use Python 3.10 or 3.11. From this project folder:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place labeled source images under data/raw/, then prepare the split:

```bash
python model/preprocess.py --source data/raw --output data/processed
```

Train and export the model files:

```bash
python model/train.py --data-dir data/processed --output-dir model
```

For a quick partial demo only, explicitly pass --allow-partial. The resulting
model can only predict classes present in its training folders:

```bash
python model/train.py --data-dir data/processed --output-dir model --allow-partial
```

Evaluate the held-out test images:

```bash
python model/evaluate.py \
  --data-dir data/processed/test \
  --model model/fruit_ripeness.keras \
  --classes model/class_names.json \
  --output-dir model/evaluation
```

Run the app:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The model is not bundled
because source datasets and trained weights are user-generated, large files.
Before training, the page still loads and /health reports that a model is
needed; /predict responds with HTTP 503 and setup guidance.

The Colab workflow in notebooks/fruit_ripeness_training.ipynb installs these
dependencies, uploads the project and dataset ZIPs, trains with GPU defaults
of five frozen-backbone epochs plus three fine-tuning epochs, evaluates the
test split, and downloads the two model files for local use.

## GitHub Pages

The site in docs/ is a static upload-and-preview interface. GitHub Pages only
serves static files; it cannot run the Flask API or TensorFlow model. The
published page therefore explains that predictions need a separately hosted
API. Local Flask predictions continue to work with the same interface.

After Pages is enabled for this project, its expected address is
https://geekgoku09.github.io/fruit-ripeness-detection/.

To connect a separately hosted Flask API, set FRUIT_API_BASE_URL in
docs/config.js to that API's HTTPS origin and configure FRONTEND_ORIGINS on the
API host to allow the Pages origin. Then push the update. Keep model files and
dataset images out of the public repository.

## API

POST /predict accepts a multipart form field named image. A prediction returns:

```json
{
  "fruit_type": "banana",
  "ripeness_stage": "ripe",
  "confidence": 0.91,
  "status": "prediction",
  "message": "Prediction complete."
}
```

Missing uploads and unreadable images return HTTP 400. Uploads over 12 MB
return HTTP 413. Images below the confidence threshold (default 0.55) return
ripeness_stage: "uncertain" and include a closest candidate. To change the
threshold, set CONFIDENCE_THRESHOLD before starting Flask. If training
includes non_fruit/ images, that label is returned as status: "not_fruit".
Without those examples, confidence rejection is only a basic uncertainty
check; a classifier may still be confidently wrong on an unrelated image.

## Accuracy and limitations

No model accuracy is reported here because no training dataset or trained
weights are included. Run the evaluation command to produce
model/evaluation/evaluation.json and model/evaluation/confusion_matrix.png.
The printed report includes precision, recall, and F1 for each class. Record
the held-out accuracy from that report after training; do not treat the
training or validation score as final test accuracy.

This is a single-image classifier, not a fruit detector: it works best with
one centered fruit and may fail on multiple objects, clutter, unusual
varieties, occlusion, poor lighting, or backgrounds unlike its training data.
Ripeness can be visually ambiguous and varies by cultivar. Confidence is not a
food-safety assessment. Validate the dataset splits and labels before relying
on results. The fresh/rotten Kaggle source alone does not cover the requested
nine classes.

