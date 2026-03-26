import os
import json

fileDir = "./apis/"
ls = []

for file in os.listdir(fileDir):
    with open(fileDir + file, "r") as f:
        #try:
        #    data = json.load(f)
        #    ls.append(data)
        #except json.decoder.JSONDecodeError:
        #    pass
        data = json.load(f)
        ls.append(data)

with open("complete.json", "w") as of:
    json.dump(ls, of)


