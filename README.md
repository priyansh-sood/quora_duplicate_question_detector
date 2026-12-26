# Duplicate Question Detector

Checks whether two English questions ask the same thing. It uses DistilBERT fine-tuned on Quora question pairs, with a Gradio web app.

## Results

Final model on the held-out test set (74,314 pairs, threshold 0.25):

| Accuracy | F1 | Precision | Recall | Log loss |
|---|---|---|---|---|
| 83.1% | 0.804 | 0.753 | 0.862 | 0.392 |

Model comparison on the validation set (58,069 pairs):

| Model | Threshold | F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.50 | 0.62 |
| DistilBERT, 50k training rows | 0.30 | 0.77 |
| DistilBERT, all training rows (epoch 1) | 0.50 | 0.78 |

The thresholds differ between rows, so part of the gap comes from threshold tuning.

## Dataset

404,351 question pairs labelled duplicate or not (36.9% duplicates), from the Quora question pairs data on Kaggle. The CSV is not included in this repository.

## Method

1. Dropped 3 rows with a missing question.
2. Split by connected groups of questions, so that no question appears in more than one of train (271,965), validation (58,069) and test (74,314).
3. Built a TF-IDF baseline.
4. Fine-tuned `distilbert-base-uncased` on raw question pairs for 3 epochs (batch size 32, learning rate 3e-5, max length 128).
5. Kept the checkpoint with the lowest validation log loss (epoch 1). Validation loss rose afterwards, a sign of overfitting.
6. Chose the threshold on the validation set and scored the test set.

## Run the app

Needs Python 3.10 or newer. The trained model (about 270 MB) is not in this repository. Train it with the notebook and put the saved files in `model/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860.

The app averages the scores for both question orders. It labels a pair "Duplicate" above 0.95, "Possibly duplicate" above 0.25 and "Different" otherwise. The 0.95 cut-off is an example and has not been validated. The test results above use one question order and the single 0.25 threshold.

## Limitations

- English only, trained on Quora-style questions.
- Can miss abbreviations: "what is machine learning" and "what is ml?" scored 0.006.
- Some labels in the dataset are debatable.

## Next steps

- Abbreviation handling.
- FastAPI endpoint.
- Semantic cache for chatbots, to reuse answers to repeated questions.

## Notebooks

- `train_distilbert_kaggle.ipynb`: final DistilBERT training and test evaluation.
- The other notebook: earlier Colab work (exploration and experiments).
