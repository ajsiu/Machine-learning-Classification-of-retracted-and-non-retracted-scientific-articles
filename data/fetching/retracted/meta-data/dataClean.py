import csv
from multiprocessing import cpu_count
from threading import Thread
import json

def processJson(jsonSlice, wid):
    box = []
    for ls in jsonSlice:
        for obj in ls:
            doi = obj['doi']
            date = obj['publication_date']
            title = obj['title']

            subject = ""
            for keyword in obj['keywords']:
                subject += keyword['display_name'] + ','#NOTE will leave an extra comma at the end

            #publisher = obj['publisher']
            try:
                journal = obj['primary_location']['source']['display_name']
                pdf_url = obj['primary_location']['pdf_url']
                landing_page_url = obj['primary_location']['landing_page_url']
            except Exception:#badly formed data then
                continue
            is_retracted = obj['is_retracted']

            #"doi,date-created,title,subject,publisher,journal,is_retracted,pdf_url,landing_page_url"
            box.append( (doi,date,title,subject,journal,is_retracted,pdf_url,landing_page_url) )

    global mailBox
    mailBox[wid] = box
    return

mailBox = []
splits = 16

def main():
    inputFile = "complete.json"
    fp = open(inputFile, "r")
    data = json.load(fp)

    outputFile = "complete.csv"
    cpus = cpu_count()

    global mailBox
    mailBox = list(range(cpus))
    ids = len(mailBox)

    chunks = []
    chunk_size = len(data) // ids


    for i in range(ids):
        j = i * chunk_size #NOTE will be zero the first time
        if i == ids - 1:
            chunks.append(data[j:])
        else:
            chunks.append(data[j: j + chunk_size]) #NOTE will be fine if j = 0

    split_size = chunk_size // splits

    of = open(outputFile, "w")
    csv_writer = csv.writer(of, delimiter=',')

    #journal,doi,date-created,title,subject,is_retracted,pdf_url,landing_page_url
    print("doi,date-created,title,subject,journal,is_retracted,pdf_url,landing_page_url", file=of)#header

    for j in range(splits):
        k = j * split_size
        if j == splits - 1:
            worker_threads = [Thread(target=processJson, args=(x[k:], i,)) for i, x in enumerate(chunks)]
        else:
            worker_threads = [Thread(target=processJson, args=(x[k: k + split_size], i,)) for i, x in enumerate(chunks)]

        for t in worker_threads:
            t.start()

        for t in worker_threads:
            t.join()

        for box in mailBox:
            csv_writer.writerows(box)

        mailBox = list(range(cpus))

    of.close()

    return

if __name__ == "__main__":
        main()


