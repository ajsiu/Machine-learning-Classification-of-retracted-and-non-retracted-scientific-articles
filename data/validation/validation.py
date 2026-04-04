import pandas as pd

#journal,non-retracted_count,retracted_count,frac
excluded_journals = pd.read_csv("selectedJournals.csv", header=0)

#doi,subjects,journal
cached = pd.read_csv("cache.csv", header=0)

s = set(excluded_journals["journal"])

cached.drop('subjects', axis=1, inplace=True)

df1 = cached.loc[~(cached["journal"].isin(s))]
df2 = cached.loc[ cached["journal"].isin(s)]

df1.to_csv("training_toMerge.csv", index=False)
df2.to_csv("validation_toMerge.csv", index=False)
