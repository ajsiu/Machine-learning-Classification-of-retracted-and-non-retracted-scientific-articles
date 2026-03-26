import pandas as pd
import numpy as np

#NOTE both are already labeled as retracted or not.
file1 = "non_retracted.csv"
file2 = "retracted.csv"

df1 = pd.read_csv(file1, header=0)
df2 = pd.read_csv(file2, header=0)

union_df = pd.concat([df1, df2], ignore_index=True)

cleaned_df = union_df.drop_duplicates(subset=["doi"])
cleaned_df.to_csv('total_data.csv', index=False)

#union_df.to_csv('union.csv', index=False)

