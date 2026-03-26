import pandas as pd
import numpy as np
import re

papers = pd.read_csv("cleaned_openalex.csv", header=0)

papers.Text = papers.Text.str.replace('RETRACTION|R E T R A C T I O N|Retraction|retraction|Retracted|retracted|RETRACTED|R E T R A C T E D|Retract|retract|WITHDRAWN|W I T H D R A W N|Withdrawn|withdrawn|WITHDRAW|W I T H D R A W|Withdraw|withdraw', '', regex = True)

papers.Text = papers.Text.str.replace(r'\d', '', regex = True)

import spacy
nlp = spacy.load("en_core_web_sm") #english
texts = list(papers.Text.values)
processed_texts = [text for text in nlp.pipe(texts, disable=["ner", "parser"])] #setting up pipe for preprocessing

preprocessed_texts = [[word.lemma_.lower() for word in processed_text if not word.is_stop and not word.is_punct and not word.pos_ == "PROPN" and not word.is_space]
                      for processed_text in processed_texts]

papers['preprocessed'] = preprocessed_texts #adding columns with preprocessed words to df

papers = papers.astype({"preprocessed": str}, errors='raise')
papers['preprocessed'] = papers['preprocessed'].replace({',': ''}, regex = True)
papers['preprocessed'] = papers['preprocessed'].replace({'\'': ''}, regex = True)
papers['preprocessed'] = papers['preprocessed'].replace({'\[': ''}, regex = True)
papers['preprocessed'] = papers['preprocessed'].replace({'\]': ''}, regex = True)

papers.to_csv("nlp_cleaned.csv")

