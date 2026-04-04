import pandas as pd
import numpy as np

#doi,journal

#dfMain = pd.read_csv("finished_openalex.csv", header=0)
dfMain = pd.read_csv("feature_classifier.csv", header=0)

df1 = pd.read_csv("training_toMerge.csv", header=0)
df1.drop('journal', axis=1, inplace=True)


merged_training = pd.merge(dfMain, df1, on='doi')
merged_training.dropna(subset=['Date'], inplace=True)

merged_training.to_csv("trainingSet.csv", index=False)

df1 = pd.read_csv("validation_toMerge.csv", header=0)
df1.drop('journal', axis=1, inplace=True)

merged_validation = pd.merge(dfMain, df1, on='doi')
merged_validation.dropna(subset=['Date'], inplace=True)

merged_validation.to_csv('validationSet.csv', index=False)


