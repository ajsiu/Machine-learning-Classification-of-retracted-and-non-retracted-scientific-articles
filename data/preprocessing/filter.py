import pandas as pd
import numpy as np
import re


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


