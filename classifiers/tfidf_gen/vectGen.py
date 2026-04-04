import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

df = pd.read_csv("cleaned_openalex_data.csv", header=0)

X = list(df.Preprocessed.values)

tfidf = TfidfVectorizer()

tfidf.fit(X)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

