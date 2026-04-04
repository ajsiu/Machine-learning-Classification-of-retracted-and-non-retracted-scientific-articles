import pandas as pd

df = pd.read_csv('breakdown.csv', header=0)

#journal,non-retracted_count,retracted_count

series1 = df["non-retracted_count"].values
series2 = df["retracted_count"].values
series3 = series1 - series2#done so I can get journals to dilute the amount of retracted articles
#I do this so I can compare this method of journal selection with my other method of subject similarity
newDF = pd.DataFrame({"journal" : df["journal"], "add_count": series3})

sorted_df = newDF.sort_values(by="add_count", ascending=False)
#for i in range(1, 100):
#    top = sorted_df.head(i)
#    print(top["add_count"].sum())
#sorted_df.to_csv("inter.csv", index=False)
#quit()
##trying 76 - 1593
top = sorted_df.head(76)
s1 = set(top["journal"])

totalArticles = 6431

series1 = df["non-retracted_count"].values
series2 = df["retracted_count"].values
#series3 = series1.add(series2, fill_values=0)
series3 = (series1 + series2) / totalArticles
newDF = pd.DataFrame({"journal" : df["journal"], "frac": series3})

sorted_df = newDF.sort_values(by="frac", ascending=False)

#for i in range(1, 100):
#    top = sorted_df.head(i)
#    print(top["frac"].sum())
#quit()
##trying 5 - 0.17026900948530554 *found through some tinkering*

top = sorted_df.head(5)
print(top["frac"].sum())

s2 = set(top["journal"])
s = s2.union(s1)

newDF = pd.DataFrame({"journal" : df["journal"], "non-retracted_count" : df["non-retracted_count"], "retracted_count" : df["retracted_count"], "frac": series3})

filtered_df = newDF.loc[ df["journal"].isin(s)]

#prints the total amount of selected journals
print(filtered_df["frac"].sum())

print(filtered_df["non-retracted_count"].sum())
print(filtered_df["retracted_count"].sum())


filtered_df.to_csv("selectedJournals.csv", index=False)

#s1 = df.loc[ df["non-retracted_count"]
