import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, cross_validate, validation_curve, train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix,f1_score
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score,accuracy_score

#NOTE GB stands for Gradient Boost. This is the file for the Gradient Boost classifier

#NOTE might consider adding a learning curve for analysis

#NOTE complete data set; uses train_test_split
train_dataset = pd.read_csv("trainingSet.csv", header=0)

X = list(train_dataset.Preprocessed.values)
y = list(train_dataset['is_retracted'].values)# the labels we want to predict --> Y

labels = ['non_retracted', 'retracted']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1, stratify=y)

tfidf = TfidfVectorizer()
tfidf.fit(X_train)
Train_X_Tfidf = tfidf.transform(X_train)
Test_X_Tfidf = tfidf.transform(X_test)

###Hyperparameter Tuning
#model = GradientBoostingClassifier()
#
#learning_rate=[0.07,0.08]
#subsample=[0.5,0.6]
#n_estimators=[10,20,30,40,50]
#min_samples_split=range(12,16)
#min_samples_leaf=range(14,19)
#max_features=[7,10,13]
#
## define grid search
#grid = dict(learning_rate=learning_rate,subsample=subsample,n_estimators=n_estimators,min_samples_split=min_samples_split,min_samples_leaf=min_samples_leaf,max_features=max_features)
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
#
#gbm_final = model.set_params(**gbm_best_grid.best_params_,
#                                 random_state=17, ).fit(Train_X_Tfidf,y_train)
#cv_results_final = cross_validate(gbm_final, X, y, cv=10,
#                            scoring=["f1"],
#                            return_train_score=True)
#print("train f1 score:",cv_results_final['train_f1'].mean())
#print("test f1 score:",cv_results_final['test_f1'].mean())

##Training

# That is really bad
# Best: 0.552578 using {'learning_rate': 0.08, 'max_features': 13, 'min_samples_leaf': 14, 'min_samples_split': 14, 'n_estimators': 50, 'subsample': 0.6}
gbm = GradientBoostingClassifier(learning_rate = 0.08, max_features = 13, min_samples_leaf = 14, min_samples_split = 14, n_estimators = 50, subsample = 0.6)
#gbm = gbm.set_params({'learning_rate': 0.08, 'max_features': 13, 'min_samples_leaf': 14, 'min_samples_split': 14, 'n_estimators': 50, 'subsample': 0.6})
gbm.fit(Train_X_Tfidf, y_train)

y_pred = gbm.predict(Test_X_Tfidf)
print(classification_report(y_test, y_pred,
                          target_names=labels))

print(confusion_matrix(y_test, y_pred))

##Validation

validation_set = pd.read_csv("validationSet.csv", header=0)

X_val = list(validation_set.Preprocessed.values)
y_val = list(validation_set['is_retracted'].values)# the labels we want to predict --> Y

#tfidf = TfidfVectorizer()
X_val_tfidf = tfidf.transform(X_val)

y_pred = gbm.predict(X_val_tfidf)
print(classification_report(y_val, y_pred, target_names=labels))

print(confusion_matrix(y_val, y_pred))

feature_array = np.array(tfidf.get_feature_names_out())
tfidf_sorting = np.argsort(Test_X_Tfidf.toarray()).flatten()[::-1]

n = 30
top_n = feature_array[tfidf_sorting][:n]

print(top_n)

#NOTE feature array is from the vectorizer not the actual model

