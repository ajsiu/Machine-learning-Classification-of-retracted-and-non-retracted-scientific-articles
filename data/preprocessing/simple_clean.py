import pandas as pd
import numpy as np
import re
import sys

df = pd.read_csv("total_data.csv", header=0)

df = df.replace({'-\n': ''}, regex = True)
df = df.replace({'\n': ' '}, regex = True)

df.replace({'text': ""}, np.nan, inplace=True)
df.dropna(subset=['text'], inplace=True)

df.text = df.text.str.replace(r'^Notice of Retraction.+ieee\.org\.', '', regex = True)

df['References'] = df['text'].str.split(r'References|R E F E R E N C E S|REFERENCES|r e f e r e n c e s|Reference List', n=2, expand = True)[1]
df['text'] = df['text'].str.split(r'References|R E F E R E N C E S|REFERENCES|r e f e r e n c e s|Reference List', n=2, expand = True)[0]

df['Content'] = df['text']

df['Discussion / Conclusion'] = df['Content'].str.split(r'Discussion|D I S C U S S I O N|DISCUSSION|d i s c u s s i o n|Conclusion|C O N C L U S I O N|CONCLUSION|c o n c l u s i o n', n=2, expand = True)[1]
df['Content'] = df['Content'].str.split(r'Discussion|D I S C U S S I O N|DISCUSSION|d i s c u s s i o n|Conclusion|C O N C L U S I O N|CONCLUSION|c o n c l u s i o n', n=2, expand = True)[0]

df['Main content'] = df['Content'].str.split(r'Introduction|I N T R O D U C T I O N|INTRODUCTION|i n t r o d u c t i o n', n=2, expand = True)[1]
df['Title + Abstract'] = df['Content'].str.split(r'Introduction|I N T R O D U C T I O N|INTRODUCTION|i n t r o d u c t i o n', n=2, expand = True)[0]
df.drop('Content', axis=1, inplace=True)

print("Total papers:", len(df))
print("Missing main content:", df['Main content'].isnull().sum())
print("Missing discussion/conclusion:", df['Discussion / Conclusion'].isnull().sum())
print("Missing references:", df['References'].isnull().sum())

#newdf1 = df1.rename( columns={'container': 'journal'} )
df.rename(columns={'text': 'Text'}, inplace=True)

df.to_csv("processed.csv", index=False)

no_references = df[df['References'].isnull()]
papers = df[~df.doi.isin(no_references.doi)] #remove papers without reference

no_introduction = papers[papers['Main content'].isnull()]
papers = papers[~papers.doi.isin(no_introduction.doi)] #remove papers without introduction

no_discussion = papers[papers['Discussion / Conclusion'].isnull()]
papers = papers[~papers.doi.isin(no_discussion.doi)] #remove papers without discussion/conclusion

print("Total papers:", len(papers))
print("Missing main content:", papers['Main content'].isnull().sum())
print("Missing discussion/conclusion:", papers['Discussion / Conclusion'].isnull().sum())
print("Missing references:", papers['References'].isnull().sum())

papers.to_csv("cleaned_openalex.csv", index=False)
