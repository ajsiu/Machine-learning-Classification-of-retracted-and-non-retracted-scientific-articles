import pandas as pd

fName = "validationSet.csv"
retracted = False
amount = 1082

df = pd.read_csv(fName, header=0)

print(len(df[ df["is_retracted"] == True]))
print(len(df[ df["is_retracted"] == False]))

#NOTE done randomly because based on how I split my Training and Test Sets, the order will sometimes mean something.
to_remove = df[  df["is_retracted"] == retracted].sample(n=amount, random_state=1)

s = set(to_remove.doi) #set of ids to be removed

newDf = df.loc[ ~ df['doi'].isin(s)]

print(len(newDf[ newDf["is_retracted"] == True]))
print(len(newDf[ newDf["is_retracted"] == False]))

newDf.to_csv("out.csv", index=False)
