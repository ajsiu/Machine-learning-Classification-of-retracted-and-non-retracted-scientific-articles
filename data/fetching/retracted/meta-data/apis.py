import json
from pyalex import Works, config

config.email= 'name@email.com'
#TODO set up the config options like in the github

form = "openalex_retracted"

pager = Works().filter(is_retracted=True, is_oa=True ).paginate(per_page=None) #should retrive 10000 results; don't care to get any more

i = 0
for page in pager:
    with open(form + f"{i}.json", "w") as of:
        json.dump(page, of)
    i += 1


#with open("openalex_retracted.json", "w") as of:
#    json.dump(res, of)


