import pandas as pd
import numpy as np
import re
import sys

#The goal is to remove the tags like "Retracted Article:", "Retracted:" from the article

#should also try to remove the word RETRACTED from the texts

df = pd.read_csv("openalex_data.csv", header=0)

#,\s*\([^ ]\+\s*\)\{1,3\}:
df.Title = df.Title.str.replace(r'^\s*([^ ]+\s*){1,3}:\s*(</[^>]*>)?', '', regex = True) #TODO check output
df['Title + Abstract'] = df['Title + Abstract'].str.replace(r'^\s*([^ ]+\s*){1,3}:\s*(</[^>]*>)?', '', regex = True) #TODO check output

#Index(['doi', 'Date', 'Title', 'Subject', 'Journal', 'Title + Abstract',
#       'Main Content', 'Discussion / Conclusion', 'References', 'Text',
#       'Preprocessed'],

#NOTE seems to has worked pretty well only two dois seem to have snuck by the filter. Might remove them

df['Title + Abstract'] = df['Title + Abstract'].str.replace(r'R\s*E\s*T\s*R\s*A\s*C\s*T\s*E\s*D', '', regex = True)
df['Main Content'] = df['Main Content'].str.replace(r'R\s*E\s*T\s*R\s*A\s*C\s*T\s*E\s*D', '', regex = True)
df['Discussion / Conclusion'] = df['Discussion / Conclusion'].str.replace(r'R\s*E\s*T\s*R\s*A\s*C\s*T\s*E\s*D', '', regex = True)
df['References'] = df['References'].str.replace(r'R\s*E\s*T\s*R\s*A\s*C\s*T\s*E\s*D', '', regex = True)
df['Text'] = df['Text'].str.replace(r'R\s*E\s*T\s*R\s*A\s*C\s*T\s*E\s*D', '', regex = True)
df['Preprocessed'] = df['Preprocessed'].str.replace(r'R\s*E\s*T\s*R\s*A\s*C\s*T\s*E\s*D', '', regex = True)

#NOTE might want to repeat the process for withdrawn
#NOTE a better method would involve excluding things with the word retract in them from the dataset both to avoid this messy kind of cleaning and to prevent mislabled retracted studies ending up in the non-retracted group.

df.to_csv("finished_openalex.csv", index=False)


df2 = pd.DataFrame()
df2["doi"] = df["doi"]
df2["Title"] = df["Title"]
df2.to_csv("Title.csv", index=False)

df1 = pd.DataFrame()
df1["doi"] = df["doi"]
df1["Journal"] = df["Journal"]
df1.to_csv("Date.csv", index=False)

df3 = pd.DataFrame()
df3["doi"] = df["doi"]
df3["Text"] = df["Text"]
df3.to_csv("Text.csv", index=False)

df4 = pd.DataFrame()
df4["doi"] = df["doi"]
df4["Preprocessed"] = df["Preprocessed"]
df4.to_csv("Preprocessed.csv", index=False)

