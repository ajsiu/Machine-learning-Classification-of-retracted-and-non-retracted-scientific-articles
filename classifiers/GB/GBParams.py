import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, cross_validate, validation_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix,f1_score
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score,accuracy_score
from sklearn.model_selection import learning_curve

train_dataset = pd.read_csv("cleaned_openalex_data.csv", header=0)

X = list(train_dataset.Preprocessed.values)
y = list(train_dataset['is_retracted'].values)# the labels we want to predict --> Y

labels = ['non_retracted', 'retracted']

#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1, stratify=y)

Tfidf_vect = TfidfVectorizer()
Tfidf_vect.fit(X)
Train_X_Tfidf = Tfidf_vect.transform(X)
#Test_X_Tfidf = Tfidf_vect.transform(X_test)
X = Train_X_Tfidf

## Hyper Parameters

def val_curve_params(model, X, y, param_name, param_range, scoring="roc_auc", cv=10):
    train_score, test_score = validation_curve(
        model, X=X, y=y, param_name=param_name, param_range=param_range, scoring=scoring, cv=cv)

    mean_train_score = np.mean(train_score, axis=1)
    mean_test_score = np.mean(test_score, axis=1)

    plt.plot(param_range, mean_train_score,
             label="Training Score", color='b')

    plt.plot(param_range, mean_test_score,
             label="Validation Score", color='g')

    plt.title(f"Validation Curve for {type(model).__name__}")
    plt.xlabel(f"Number of {param_name}")
    plt.ylabel(f"{scoring}")
    plt.tight_layout()
    plt.legend(loc='best')
    plt.show(block=True)

#takes about 10 - 20 seconds to reach here

#Cross val
gbm_model = GradientBoostingClassifier(n_iter_no_change=5,
                                       validation_fraction=0.20,
                                       random_state=17).fit(X,y)

cv_results = cross_validate(gbm_model, X, y, cv=10, scoring=["f1"],
                            return_train_score=True)

#maybe try to display this

#learing curve
train_sizes, train_scores, test_scores = learning_curve(gbm_model, X, y, cv=10,
                                                        scoring='f1', n_jobs=-1,
                                                        train_sizes=np.linspace(0.01, 1.0, 100))

train_mean = np.mean(train_scores, axis=1)
validation_mean = np.mean(test_scores, axis=1)

plt.style.use('seaborn')
plt.plot(train_sizes, train_mean, label = 'Training error')
plt.plot(train_sizes, validation_mean, label = 'Validation error')
plt.ylabel('Accuracy', fontsize = 14)
plt.xlabel('Training set size', fontsize = 14)
plt.title('Learning curve for GBM', fontsize = 18, y = 1.03)
plt.legend();

val_curve_params(gbm_model, X, y, "n_estimators", range(1,101,10), scoring="f1")
val_curve_params(gbm_model, X, y, "learning_rate", np.arange(0.03,0.1,0.01), scoring="f1")
val_curve_params(gbm_model, X, y, "max_depth", range(1,6), scoring="f1")
val_curve_params(gbm_model, X, y, "min_samples_leaf", range(1,41,5), scoring="f1")


