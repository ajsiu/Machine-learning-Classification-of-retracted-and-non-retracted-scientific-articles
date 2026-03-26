import pandas as pd
import numpy as np

file1 = "non_retracted.csv"
file2 = "non_retractedTexts.csv"

df1 = pd.read_csv(file1, header=0)
df2 = pd.read_csv(file2, header=0)

nan_value = np.nan

df1.replace({'doi': ""}, nan_value, inplace=True)
newDf1 = df1.dropna(subset=['doi'])

df2.replace({'doi': ""}, nan_value, inplace=True)
newDf2 = df2.dropna(subset=['doi'])

df1_copy = newDf1.copy()

newDf2.drop('filePath', axis=1, inplace=True)

merged = pd.merge(df1_copy, newDf2, on='doi')

merged.to_csv("merged.csv", index=False)

