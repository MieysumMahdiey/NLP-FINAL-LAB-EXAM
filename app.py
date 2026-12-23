import re
import string

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


@st.cache_resource
def load():
    for p in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(p, quiet=True)
    stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
    return joblib.load("model.joblib"), stop_words, WordNetLemmatizer()


model, stop_words, lemmatizer = load()


def preprocess(text):
    text = re.sub(r"http\S+|www\.\S+|\d+", " ", str(text).lower())
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(lemmatizer.lemmatize(t) for t in word_tokenize(text) if t not in stop_words)


st.title("Spotify Review Sentiment Classifier")
st.write("Enter a review to classify it as Negative, Neutral or Positive.")
review = st.text_area("Review", placeholder="I love the playlists but there are too many ads")

if st.button("Predict", type="primary"):
    clean = preprocess(review)
    if not clean:
        st.warning("Please enter some English text.")
    else:
        probs = model.predict_proba([clean])[0]
        label = model.classes_[probs.argmax()]
        show = {"Positive": st.success, "Neutral": st.info, "Negative": st.error}[label]
        show(f"Predicted category: {label} ({probs.max():.0%} confidence)")
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=model.classes_))
        st.caption(f"Preprocessed text: {clean}")
