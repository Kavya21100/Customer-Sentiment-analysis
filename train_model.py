import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# load dataset
df = pd.read_csv("twitter_training.csv", header=None)
df.columns = ["ID", "Topic", "Sentiment", "Text"]

df = df.dropna(subset=["Text"])

# dataset also has an "Irrelevant" label, dropping it since I only want Positive/Neutral/Negative
df = df[df["Sentiment"].isin(["Positive", "Neutral", "Negative"])]

# group messages into full conversations by ID
df_grouped = df.groupby("ID").agg({
    "Text": lambda x: " ".join(x),
    "Sentiment": lambda x: x.mode()[0]
}).reset_index()

X = df_grouped["Text"]
y = df_grouped["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# tf-idf vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# check accuracy
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# save model and vectorizer for use in app.py
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Saved model.pkl and vectorizer.pkl")
