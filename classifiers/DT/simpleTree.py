import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import graphviz

#a simple version of the other script that just trains and tests on the validation

train_dataset = pd.read_csv("trainingSet.csv", header=0)

X = list(train_dataset.Preprocessed.values)
y = list(train_dataset['is_retracted'].values)# the labels we want to predict --> Y

labels = ['non_retracted', 'retracted']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1, stratify=y)

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)

#NOTE hyper parameters found in other file

#Model Training

dt = DecisionTreeClassifier(
    criterion = 'gini',
    max_depth=25,
    min_samples_split=10,
    random_state=1
)
dt.fit(X_train_tfidf, y_train)

#Testing
X_test_tfidf = tfidf.transform(X_test)

y_pred = dt.predict(X_test_tfidf)

print(classification_report(y_test, y_pred,
                          target_names=labels))

print(confusion_matrix(y_test, y_pred))

#Validation

validation_set = pd.read_csv("validationSet.csv", header=0)

newX_test = list(validation_set.Preprocessed.values)
newy_test = list(validation_set['is_retracted'].values)# the labels we want to predict --> Y

newX_test_tfidf = tfidf.transform(newX_test)

newy_pred = dt.predict(newX_test_tfidf)
print(classification_report(newy_test, newy_pred, target_names=labels))

print(confusion_matrix(newy_test, newy_pred))

feature_names = tfidf.get_feature_names_out()
dot_data = export_graphviz(
    dt,
    out_file=None,
    feature_names=feature_names,
    class_names=labels,
    filled=True,
    rounded=True,
    max_depth=4
)
graph = graphviz.Source(dot_data)
graph.render("decision_tree_top_best", format="png", cleanup=True)

