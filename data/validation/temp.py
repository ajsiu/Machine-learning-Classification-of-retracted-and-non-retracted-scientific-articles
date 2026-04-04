import pandas as pd
import csv
df = pd.read_csv("finished_openalex.csv", header=0)
ls = []

#NOTE you should try to look through the dataset and try to identify similar articles to make sure that your training ande testing weren't too similar.
#you might try to do what the initial people were doing and withold certain journals from the dataset to make sure that it will still work even on unsimilar articles

ls = df["Journal"]
s = set(ls)
tup = []
tup.append( ("journal", "non-retracted_count", "retracted_count") )
for j in s:
    selected = df.loc[ df["Journal"] == j]
    tup.append((j, len(selected[ selected["is_retracted"] == False]), len(selected[ selected["is_retracted"] == True])))

import csv
with open("breakdown.csv", "w") as of:
    wrt = csv.writer(of)
    wrt.writerows(tup)

