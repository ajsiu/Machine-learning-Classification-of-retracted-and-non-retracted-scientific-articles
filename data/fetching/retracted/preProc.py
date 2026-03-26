import pandas as pd
import numpy as np
import re

meta_retracted = pd.read_csv("complete.csv", header=0)

#doi,pdf_link

meta_retracted.replace({'pdf_url': ""}, np.nan, inplace=True)
meta_retracted.replace({'doi': ""}, np.nan, inplace=True)
meta_retracted.dropna(subset=['doi', 'pdf_url'], inplace=True)

meta_retracted.doi = meta_retracted.doi.str.replace(r'^https:\/\/doi\.org\/', '', regex = True)

meta_retracted.to_csv("non_retracted.csv", index=False)

df = pd.DataFrame({'doi': meta_retracted['doi'], 'url': meta_retracted['pdf_url']})

df.to_csv("urls.csv", index=False)
