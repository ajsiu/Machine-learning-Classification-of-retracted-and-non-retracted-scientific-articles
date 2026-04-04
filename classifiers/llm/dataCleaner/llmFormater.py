import pandas as pd
import numpy as np

# doi,Date,Title,Subject,Journal,Title + Abstract,Main Content,Discussion / Conclusion,References,Text,Preprocessed,is_retracted

df = pd.read_csv("cleaned_openalex_data.csv", header=0)

content = list(df["Main Content"].values)

dois = list(df.doi.values)

#preprocessed_texts = list(df.Preprocessed.values)
#
#titles = list(df.Title.values)
#
#subjects = list(df.Subject.values)
#
#journals = list(df.Journal.values)
#
#dates = list(df.Date.values)

formatedText = []

#for j in range(len(titles)):
#    line = f"Text: {preprocessed_texts[j]} Subjects: {subjects[j]} Journal: {journals[j]} Title: {titles[j]} Date: {dates[j]}"
#    formatedText.append(line)

for j in range(len(content)):
    line = f"Text: {content[j]}"
    formatedText.append(line)

newDf = pd.DataFrame({'doi': dois, 'is_retracted': df['is_retracted'], 'Formated_Text': formatedText})

dv = newDf.loc[ newDf['is_retracted'] == True]
dfs1 = pd.DataFrame(dv)
dfs1['label'] = 1

dv = newDf.loc[ newDf['is_retracted'] == False]
dfs2 = pd.DataFrame(dv)
dfs2['label'] = 0

newestDf = pd.concat([dfs1, dfs2], axis=0)
newestDf.drop(['is_retracted'], axis=1, inplace=True)

#newDf.to_csv("llmFormated.csv", index=False)
newestDf.to_csv("llmFormated.csv", index=False)

