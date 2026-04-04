import numpy as np
import pandas as pd

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,f1_score
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn import naive_bayes

##Training

train_dataset = pd.read_csv("trainingSet.csv", header=0)

X = list(train_dataset.Preprocessed.values)
y = list(train_dataset['is_retracted'].values)# the labels we want to predict --> Y
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=1, stratify=y)

Tfidf_vect = TfidfVectorizer()
Tfidf_vect.fit(X_train)
X_train_tfidf = Tfidf_vect.transform(X_train)
x_test_tfidf = Tfidf_vect.transform(X_test)

Naive = naive_bayes.MultinomialNB()
Naive.fit(X_train_tfidf, y_train)

labels = ['non_retracted', 'retracted']

y_pred = Naive.predict(x_test_tfidf)

print(classification_report(y_test, y_pred,
                          target_names=labels))

print(confusion_matrix(y_test, y_pred))

feature_array = np.array(Tfidf_vect.get_feature_names_out())
tfidf_sorting = np.argsort(x_test_tfidf.toarray()).flatten()[::-1]

n = 30
top_n = feature_array[tfidf_sorting][:n]

print(top_n)

##Testing

test_dataset = pd.read_csv('validationSet.csv', header=0)

X_val = list(test_dataset.Preprocessed.values)
y_val  = list(test_dataset['is_retracted'].values)

X_val_tfidf = Tfidf_vect.transform(X_val)

y_pred = Naive.predict(X_val_tfidf)

print(classification_report(y_val, y_pred,
                          target_names=labels))

print(confusion_matrix(y_val, y_pred))
