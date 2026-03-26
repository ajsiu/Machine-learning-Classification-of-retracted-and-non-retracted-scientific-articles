import pandas as pd
from multiprocessing import cpu_count
from threading import Thread
import os
import csv
import fitz

def processFiles(flist, wid):
    box = []
    for f in flist:
        #row = ""
        d = path + str(f) + '/'
        if (os.listdir(d) == []):
           continue
        else:
            name = os.listdir(d)[0]#assumes that there will only be one pdf per directory
            try:
                with fitz.open(d + str(name)) as doc:
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    box.append( (f.replace('.,.,', '/'), d, text) )
            except:
                pass

    global mailBox
    mailBox[wid] = box
    return

mailBox = [] #global variable that the threads will write their output to
path = "./pdfs/"

splits = 16 #controls how much work is to be done before the results are written to a file and the cache is cleared.

def main():
    fileList = os.listdir(path)

    outputFile = "./non_retractedTexts.csv"

    cpus = cpu_count()

    global mailBox
    mailBox = list(range(cpus))
    ids = len(mailBox)

    chunks = []
    chunk_size = len(fileList) // ids


    for i in range(ids):
        j = i * chunk_size #NOTE will be zero the first time
        if i == ids - 1:
            chunks.append(fileList[j:])
        else:
            chunks.append(fileList[j: j + chunk_size]) #NOTE will be fine if j = 0

    split_size = chunk_size // splits

    of = open(outputFile, "w")

    print("doi,filePath,text", file=of)#header
    csv_writer = csv.writer(of, delimiter=',')

    for j in range(splits):
        k = j * split_size
        if j == splits - 1:
            worker_threads = [Thread(target=processFiles, args=(x[k:], i,)) for i, x in enumerate(chunks)]
        else:
            worker_threads = [Thread(target=processFiles, args=(x[k: k + split_size], i,)) for i, x in enumerate(chunks)]

        for t in worker_threads:
            t.start()

        for t in worker_threads:
            t.join()

        for box in mailBox:
            csv_writer.writerows(box)

        #global mailBox
        mailBox = list(range(cpus))

    of.close()

    return

if __name__ == "__main__":
        main()
