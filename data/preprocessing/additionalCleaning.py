import pandas as pd
import numpy as np
import re

#TODO edit to make work for your puposes

#NOTE the plan here is to do the final bits of cleaning (i.e. remove identifiable string, remove null values, drop unecessary columns, etc.) then I will output this to a cleaned csv.
#From this cleaned csv I will create a program that will shuffle it into seperate csv files for testing and training, with the predefined percentage breakdown.
#Might call program sampler.py

#NOTE you already have the output saved in cache.csv start from there

#papers = pd.read_csv("maybeCleaned.csv", header=0)
#
#papers.Text = papers.Text.str.replace('RETRACTION|R E T R A C T I O N|Retraction|retraction|Retracted|retracted|RETRACTED|R E T R A C T E D|Retract|retract|WITHDRAWN|W I T H D R A W N|Withdrawn|withdrawn|WITHDRAW|W I T H D R A W|Withdraw|withdraw', '', regex = True)
#
#papers.Text = papers.Text.str.replace(r'\d', '', regex = True)
#
#import spacy
#nlp = spacy.load("en_core_web_sm") #english
#texts = list(papers.Text.values)
#processed_texts = [text for text in nlp.pipe(texts, disable=["ner", "parser"])] #setting up pipe for preprocessing
#
#preprocessed_texts = [[word.lemma_.lower() for word in processed_text if not word.is_stop and not word.is_punct and not word.pos_ == "PROPN" and not word.is_space]
#                      for processed_text in processed_texts]
#
#papers['preprocessed'] = preprocessed_texts #adding columns with preprocessed words to df
#
#papers = papers.astype({"preprocessed": str}, errors='raise')
#papers['preprocessed'] = papers['preprocessed'].replace({',': ''}, regex = True)
#papers['preprocessed'] = papers['preprocessed'].replace({'\'': ''}, regex = True)
#papers['preprocessed'] = papers['preprocessed'].replace({'\[': ''}, regex = True)
#papers['preprocessed'] = papers['preprocessed'].replace({'\]': ''}, regex = True)

papers.to_csv("cache.csv")

print(len(papers))
print(len( papers[ papers["is_retracted"] == True ] ))
print(len( papers[ papers["is_retracted"] == False ] ))

#Format: doi,date-created,title,subject,journal,is_retracted,pdf_url,landing_page_url,Text,References,Discussion / Conclusion,Main content,Title + Abstract

#Cleaned Format: doi (index), Date (null-avg), Title (check-null), Subject (check-null), Journal (check-null), Text,References,Discussion / Conclusion,Main content,Title + Abstract

cleaned_data = pd.DataFrame({'doi': papers['doi'], "Date": papers['date-created'], 'Title': papers['title'], 'Subject': papers['subject'], 'Journal': papers['journal'], 'Text': papers['Text'], 'Title + Abstract': papers['Title + Abstract'], 'Main Content': papers['Main content'], 'Discussion / Conclusion': papers['Discussion / Conclusion'], 'References': papers['References']}, copy=True).set_index('doi')

cleaned_data.to_csv("openalex_data.csv")

print(papers['date-created'])
print(papers[ papers['title'] == ""]['title'])
print(papers.loc[ lambda df: len(df['subject']) <= 1])
print(papers[ papers['journal'] == ""])

#grouped = papers.groupby(['Journal_Name', 'is_retracted', ]).count().reset_index()
#grouped.sort_values('Unnamed: 0', ascending=False)

