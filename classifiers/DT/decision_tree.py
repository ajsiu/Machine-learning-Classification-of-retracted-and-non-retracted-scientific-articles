import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import graphviz
import hashlib
import matplotlib.pyplot as plt

train_dataset = pd.read_csv("trainingSet.csv")
X = train_dataset["Preprocessed"].values
y = train_dataset["is_retracted"].values

X_train_str, X_val_str, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train_str)
X_val_tfidf = tfidf.transform(X_val_str)


types = ["gini", "entropy"]
results = {}

for type in types:
    dt = DecisionTreeClassifier(
        criterion = type,
        max_depth=25,
        min_samples_split=10,
        random_state=1
    )
    dt.fit(X_train_tfidf, y_train)
    
    y_val_pred = dt.predict(X_val_tfidf)
    
    f1 = f1_score(y_val, y_val_pred, average='weighted')
    results[type] = f1
    
    print(f"Criterion: {type}")
    print(classification_report(y_val, y_val_pred, target_names=["non_retracted","retracted"]))
    print(confusion_matrix(y_val, y_val_pred))
    print(f"Weighted F1: {f1:.4f}\n")

best_crit = max(results, key=results.get)
print("Best criterion based on weighted F1:", best_crit)

dt_best = DecisionTreeClassifier(
    criterion=best_crit,
    max_depth=25,
    min_samples_split=10,
    random_state=1
)
dt_best.fit(X_train_tfidf, y_train)

feature_names = tfidf.get_feature_names_out()
dot_data = export_graphviz(
    dt_best,
    out_file=None,
    feature_names=feature_names,
    class_names=["non_retracted", "retracted"],
    filled=True,
    rounded=True,
    max_depth=4
)
graph = graphviz.Source(dot_data)
graph.render("new_decision_tree_top_best", format="png", cleanup=True)

test_dataset = pd.read_csv("validationSet.csv")
X_test = test_dataset["Preprocessed"].values
y_test = test_dataset["is_retracted"].values

X_test_tfidf = tfidf.transform(X_test)
y_pred_test = dt_best.predict(X_test_tfidf)

print("\nTest Data Results")
print(classification_report(y_test, y_pred_test, target_names=["non_retracted","retracted"]))
print(confusion_matrix(y_test, y_pred_test))

train_hashes = {hashlib.md5(x.encode()).hexdigest() for x in X_train_str}
test_hashes  = {hashlib.md5(x.encode()).hexdigest() for x in X_test}

print("Overlap:", len(train_hashes & test_hashes))

def get_top_keywords(model, tfidf_matrix_train, y_train, feature_names, top_n=30):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]

    X = tfidf_matrix_train.toarray()
    retracted_mean = X[y_train == 1].mean(axis=0)
    non_mean = X[y_train == 0].mean(axis=0)

    results = []
    for i in idx:
        word = feature_names[i]
        imp = importances[i]

        if retracted_mean[i] > non_mean[i]:
            direction = "retracted"
        else:
            direction = "non_retracted"

        results.append((word, imp, direction))

    return pd.DataFrame(results, columns=["word", "importance", "predicts"])


df_keywords = get_top_keywords(
    dt_best,
    X_train_tfidf,
    np.array(y_train),
    feature_names,
    top_n=30
)

print(df_keywords)



max_depths = range(1, 26)
train_scores = []
test_scores = []

for depth in max_depths:
    dt = DecisionTreeClassifier(
        criterion='gini',
        max_depth=depth,
        min_samples_split=10,
        random_state=1
    )
    dt.fit(X_train_tfidf, y_train)
    

    y_train_pred = dt.predict(X_train_tfidf)
    y_test_pred = dt.predict(X_test_tfidf)
    
    train_scores.append(accuracy_score(y_train, y_train_pred))
    test_scores.append(accuracy_score(y_test, y_test_pred))

plt.figure(figsize=(10,6))
plt.plot(max_depths, train_scores, marker='o', label="Training Accuracy")
plt.plot(max_depths, test_scores, marker='o', label="Test Accuracy")
plt.xlabel("Max Depth of Tree")
plt.ylabel("Accuracy")
plt.title("Decision Tree Complexity Curve (Train vs Test)")
plt.xticks(max_depths)
plt.grid(True)
plt.legend()
plt.show()
