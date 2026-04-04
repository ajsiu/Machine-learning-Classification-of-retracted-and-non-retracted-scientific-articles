import pandas as pd
import numpy as np

#NOTE name refers to the csv that you are sampeling; copy it into this directory to use.
dataFile = "cleaned_openalex_data.csv"
frac_test = 0.2
#frac_train = 0.8

data = pd.read_csv(dataFile, header=0)

test = pd.DataFrame()
train = pd.DataFrame()

filter_list = []

test = data.sample(frac=frac_test, replace=False, random_state=1)

filter_list = test["doi"]
s = set(filter_list)

train = data.loc[ ~data["doi"].isin(s) ] #allocates the reminder not in the testing data to the training data

#analysis:

print("Test Size: ")

print(test.groupby(['Journal', 'is_retracted']).size())
print(test.groupby(['is_retracted']).size())
print("")

print("Train Size: ")
print(train.groupby(['Journal', 'is_retracted']).size())
print(train.groupby(['is_retracted']).size())

train.to_csv("train_sample.csv", index=False)
test.to_csv("test_sample.csv", index=False)


