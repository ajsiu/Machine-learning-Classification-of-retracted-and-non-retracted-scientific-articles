import numpy as np
import pandas as pd

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,f1_score
from sklearn import model_selection, svm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import GridSearchCV

train_dataset = pd.read_csv('trainingSet.csv', header=0)

labels = ['non_retracted', 'retracted']

X = list(train_dataset.Preprocessed.values)
y = list(train_dataset['is_retracted'].values)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)

Tfidf_vect = TfidfVectorizer()
Tfidf_vect.fit(X_train)
Train_X_Tfidf = Tfidf_vect.transform(X_train)
Test_X_Tfidf = Tfidf_vect.transform(X_test)

###Hyperparameter Tuning
#model = svm.SVC()
#kernel = ['linear', 'poly', 'rbf', 'sigmoid']
#c_values = [100, 10, 1.0, 0.1, 0.01]
#gamma = ['scale', 'auto']
## define grid search
#grid = dict(kernel=kernel,C=c_values, gamma=gamma)
#kf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
#grid_search = GridSearchCV(estimator=model, param_grid=grid, n_jobs=-1, cv=kf, scoring='f1_weighted',error_score=0) #metric
#grid_result = grid_search.fit(Train_X_Tfidf, y_train)
## summarize results
#print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
#means = grid_result.cv_results_['mean_test_score']
#stds = grid_result.cv_results_['std_test_score']
#params = grid_result.cv_results_['params']
#for mean, stdev, param in zip(means, stds, params):
#    print("%f (%f) with: %r" % (mean, stdev, param))

## Training
SVM = svm.SVC(C=1.0, kernel='linear', gamma='scale')
SVM.fit(Train_X_Tfidf,y_train)

y_pred = SVM.predict(Test_X_Tfidf)
print(classification_report(y_test, y_pred,
                          target_names=labels))

print(confusion_matrix(y_test, y_pred))

feature_array = np.array(Tfidf_vect.get_feature_names_out())
Tfidf_vect_sorting = np.argsort(Test_X_Tfidf.toarray()).flatten()[::-1]

n = 30
top_n = feature_array[Tfidf_vect_sorting][:n]

print(top_n)

test_dataset = pd.read_csv('validationSet.csv', header=0)

X_val = list(test_dataset.Preprocessed.values)
y_val = list(test_dataset['is_retracted'].values)

Val_X_Tfidf = Tfidf_vect.transform(X_val)

y_pred = SVM.predict(Val_X_Tfidf)
print(classification_report(y_val, y_pred,
                          target_names=labels))
print(confusion_matrix(y_val, y_pred))
