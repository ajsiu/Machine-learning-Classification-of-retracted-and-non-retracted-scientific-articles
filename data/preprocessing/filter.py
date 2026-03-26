import pandas as pd
import numpy as np
import re

#TODO edit to make work for your puposes

#NOTE the plan here is to do the final bits of cleaning (i.e. remove identifiable string, remove null values, drop unecessary columns, etc.) then I will output this to a cleaned csv.
#From this cleaned csv I will create a program that will shuffle it into seperate csv files for testing and training, with the predefined percentage breakdown.
#Might call program sampler.py

#NOTE you already have the output saved in cache.csv start from there
#NOTE I think the mlp just removes a lot of the prepositions from the sentence leaving only the main words.

#Need to address lines like this:
#10.1186/s13048-021-00822-z,"RETRACTED ARTICLE: H3K27ac-induced lncRNA PAXIP1-AS1 promotes cell proliferation, migration, EMT and apoptosis in ovarian cancer by targeting miR-6744-5p/PCBP2 axis"
#TODO Need to remove Retracted Article: from the title of withdrawn from the title

papers = pd.read_csv("nlp_cleaned.csv", header=0)

print(f"Number of Papers: {len(papers)}")
print("Number of Retracted: ")
print(len( papers[ papers["is_retracted"] == True ]))
print("Number of Non-Retracted: ")
print(len( papers[ papers["is_retracted"] == False ]))

#Format: (unamed index),doi,date-created,title,subject,journal,is_retracted,pdf_url,landing_page_url,Text,References,Discussion / Conclusion,Main content,Title + Abstract,preprocessed

#Cleaned Format: doi (index), Date (null-avg), Title (check-null), Subject (check-null), Journal (check-null), Text,References,Discussion / Conclusion,Main content,Title + Abstract,Preprocessed, is_retracted

cleaned_data = pd.DataFrame({'doi': papers['doi'], "Date": papers['date-created'], 'Title': papers['title'], 'Subject': papers['subject'], 'Journal': papers['journal'], 'Title + Abstract': papers['Title + Abstract'], 'Main Content': papers['Main content'], 'Discussion / Conclusion': papers['Discussion / Conclusion'], 'References': papers['References'], 'Text': papers['Text'], 'Preprocessed': papers['preprocessed'], 'is_retracted': papers['is_retracted']}, copy=True).set_index('doi')

cleaned_data.to_csv("openalex_data.csv")

##analysis
#print("Date Created:")
#print(papers['date-created'])
#
#print("Number of Null Titles:")
#print(papers[ papers['title'] == ""]['title'])
#
#print("Number of empty subjects")
#print(papers.loc[lambda x: x['subject'].str.len() <= 1])
#
#print("Number of empty journals:")
#print(papers[ papers['journal'] == ""])
#
#df1 = pd.DataFrame()
#df1["doi"] = papers["doi"]
#df1["date-created"] = papers["date-created"]
#df1.to_csv("date-created.csv", index=False)
#
#df2 = pd.DataFrame()
#df2["doi"] = papers["doi"]
#df2["title"] = papers["title"]
#df2.to_csv("title.csv", index=False)
#
#df3 = pd.DataFrame()
#df3["doi"] = papers["doi"]
#df3["journal"] = papers["journal"]
#df3.to_csv("journal.csv", index=False)

