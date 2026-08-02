# Sentiment Analysis in Customer Support Chat

A sentiment classifier (Positive / Neutral / Negative) trained with
Logistic Regression + TF-IDF, served through a Flask app with a simple web
UI and a JSON API.

Tech used: Python, scikit-learn, pandas, numpy, Flask, matplotlib

## What it does

Takes a customer message and predicts whether it's Positive, Neutral, or
Negative, along with a confidence score. The idea is something like this
could be used to flag negative/frustrated customers for follow up.

Trained on the Twitter sentiment dataset (twitter_training.csv). The
dataset originally had 4 labels (it also has "Irrelevant"), I filtered
that one out during training since I only wanted a 3-class model.

## Files

- train_model.py - loads the data, trains the model, saves model.pkl and vectorizer.pkl
- app.py - Flask app, has both the web page and a /api/predict JSON route
- templates/index.html - the web page
- model.pkl / vectorizer.pkl - the trained model (already included, no need to retrain)

## Running it

```
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000

To retrain the model yourself:
```
python train_model.py
```

## API

```
POST /api/predict
{ "text": "This is unacceptable, I want a refund" }
```
returns the prediction plus a confidence score and probabilities for all
3 classes.

## Model performance

Tested on a held-out 20% split (~2000 conversations), overall accuracy is
about 65%. Negative and Positive messages are classified a bit better
than Neutral ones, which makes sense since neutral text tends to be more
ambiguous.
