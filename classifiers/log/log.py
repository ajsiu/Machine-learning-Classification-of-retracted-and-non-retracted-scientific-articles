import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

import pickle


train_dataset = pd.read_csv("trainingSet.csv", header=0)

X = list(train_dataset.Preprocessed.values)
y = list(train_dataset['is_retracted'].values)# the labels we want to predict --> Y

labels = ['non_retracted', 'retracted']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1, stratify=y)

tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)

###TFID import
#f = open('tfidf_vectorizer.pkl', 'rb')
#tfidf = pickle.load(f)
#f.close()
#X_train_tfidf = tfidf.transform(X_train)

###HYPERPARAMETER TUNING
## define models and parameters
#model = LogisticRegression()
#solvers = ['newton-cg', 'lbfgs', 'liblinear']
#penalty = ['l2']
#c_values = [100, 10, 1.0, 0.1, 0.01]
## define grid search
#grid = dict(solver=solvers,penalty=penalty,C=c_values)
#kf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
#grid_search = GridSearchCV(estimator=model, param_grid=grid, n_jobs=-1, cv=kf, scoring='f1_weighted',error_score=0)
#grid_result = grid_search.fit(X_train_tfidf, y_train)
## summarize results
#print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
#means = grid_result.cv_results_['mean_test_score']
#stds = grid_result.cv_results_['std_test_score']
#params = grid_result.cv_results_['params']
#for mean, stdev, param in zip(means, stds, params):
#    print("%f (%f) with: %r" % (mean, stdev, param))

#Model Training
#lr = LogisticRegression(solver='lbfgs', penalty="l2", C=100)
lr = LogisticRegression(solver='newton-cg', penalty="l2", C=100)
lr.fit(X_train_tfidf, y_train)

#Testing
X_test_tfidf = tfidf.transform(X_test)

y_pred = lr.predict(X_test_tfidf)

print(classification_report(y_test, y_pred,
                          target_names=labels))

print(confusion_matrix(y_test, y_pred))

##Validation

#validation_set = pd.read_csv("validationSet.csv", header=0)
df_val = pd.read_csv("validationSet.csv", header=0)

##Support Normalization #NOTE can move to other directories
#count = len(validation_set[ validation_set['is_retracted'] == True]) #works because I know before hand is_retracted == True < False
#df_val = pd.concat([validation_set.loc[ validation_set['is_retracted'] == False ].sample(count), validation_set.loc[ validation_set['is_retracted'] == True]], ignore_index=True)


newX_test = list(df_val.Preprocessed.values)
newy_test = list(df_val['is_retracted'].values)# the labels we want to predict --> Y

#tfidf = TfidfVectorizer()
newX_test_tfidf = tfidf.transform(newX_test)

newy_pred = lr.predict(newX_test_tfidf)
print(classification_report(newy_test, newy_pred, target_names=labels))

print(confusion_matrix(newy_test, newy_pred))

feature_array = np.array(tfidf.get_feature_names_out())
tfidf_sorting = np.argsort(X_test_tfidf.toarray()).flatten()[::-1]

n = 30
top_n = feature_array[tfidf_sorting][:n]

print(top_n)

## Prediction

##NOTE copy in the relevant file into this directory
#
#studies = pd.read_csv("preproc.csv", header=0)
#
#X = list(studies.preprocessed.values)
#y_test = list(studies['is_retracted'].values)# the labels we want to predict --> Y
#
#X_test_tfidf = tfidf.transform(X)
#
#y_pred = lr.predict(X_test_tfidf)
#print(y_pred)
#print(y_test)
#
##print(classification_report(y_test, y_pred,
##                          target_names=labels))
#
