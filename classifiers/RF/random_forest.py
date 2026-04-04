import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

train_df = pd.read_csv("trainingSet.csv")

X = list(train_df["Preprocessed"])
y = list(train_df["is_retracted"])

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,1))
X_tfidf = vectorizer.fit_transform(X)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_tfidf, y, test_size=0.25, random_state=1, stratify=y
)


rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    n_jobs=-1,
    class_weight="balanced",
    random_state=1
)

rf.fit(X_train, y_train)


y_pred_valid = rf.predict(X_valid)

print(classification_report(y_valid, y_pred_valid, target_names=['non_retracted','retracted']))
print(confusion_matrix(y_valid, y_pred_valid))


test_df = pd.read_csv("validationSet.csv")

X_test = list(test_df["Preprocessed"])
y_test = list(test_df["is_retracted"])

X_test_tfidf = vectorizer.transform(X_test)

y_pred_test = rf.predict(X_test_tfidf)

print(classification_report(y_test, y_pred_test, target_names=['non_retracted','retracted']))
print(confusion_matrix(y_test, y_pred_test))
