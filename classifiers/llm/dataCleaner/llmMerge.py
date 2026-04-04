import pandas as pd
import numpy as np

dfMain = pd.read_csv("llmFormated.csv", header=0)
df1 = pd.read_csv("training_toMerge.csv", header=0)

merged_training = pd.merge(dfMain, df1, on='doi')
merged_training.drop('journal', axis=1, inplace=True)
merged_training.dropna(subset=['Formated_Text'], inplace=True)
#merged_training.drop('class', axis=1, inplace=True)

merged_training.to_csv("llm_trainingSet.csv", index=False)

df1 = pd.read_csv("validation_toMerge.csv", header=0)

merged_validation = pd.merge(dfMain, df1, on='doi')
merged_validation.drop('journal', axis=1, inplace=True)
merged_validation.dropna(subset=['Formated_Text'], inplace=True)
#merged_validation.drop('class', axis=1, inplace=True)

merged_validation.to_csv('llm_validationSet.csv', index=False)


