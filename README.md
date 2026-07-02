# Spam Detection

A machine learning project for classifying messages as `spam` or `not_spam`.

## Project Structure

```text
Spam-Detection/
|-- app/
|-- data/
|-- models/
|   |-- spam_model.pkl
|   `-- tfidf_vectorizer.pkl
|-- notebooks/
|   `-- EDA.ipynb
|-- src/
|   |-- predict.py
|   |-- preprocess.py
|   `-- test.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

## Model Assets

The prediction code expects these files:

```text
models/spam_model.pkl
models/tfidf_vectorizer.pkl
```

If they are missing, rerun the final save cell in `notebooks/EDA.ipynb`:

```python
import joblib

joblib.dump(model, "../models/spam_model.pkl")
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")
```

## Run A Prediction Test

```bash
python src/test.py
```

## Notes

The model in the notebook reached about `99.69%` test accuracy, but prediction quality depends on using the same preprocessing during training and inference. The reusable preprocessing now lives in `src/preprocess.py`.
