from itertools import chain
import json
from pyalex import Works, config

config.email= 'name@email.com'

form = "openalex_unretracted"
#print(Works().filter(is_retracted=False, is_oa=True ).count())


#pager = Works().filter(is_retracted=False, is_oa=True ).paginate(per_page=None) #should retrive 10000 results; don't care to get any more
pager = Works().filter(is_retracted=False, is_oa=True ).paginate(per_page=200, n_max=50000)
#query = Works().filter(is_retracted=False, is_oa=True )

i = 0
#for page in chain(*query.paginate(per_page=200, n_max=50000)):
for page in pager:
    with open(form + f"{i}.json", "w") as of:
        json.dump(page, of)
    i += 1

