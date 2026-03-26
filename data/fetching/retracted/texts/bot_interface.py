import csv
from multiprocessing import cpu_count
from threading import Thread
from selenium import webdriver
import time
import os

from bot_core import scraper

def worker_loop(data, wid, retries, ua, downloadDir):
    box = []
    for row in data:
        d = downloadDir + str(row[0]).replace('/', '.,.,')

        try:
            os.mkdir(d)
        except FileExistsError:
            pass
        bot = scraper(UA=ua, downloadDir=d, retries=retries)
        bot.downloadPdf(row[1])

        box.append(bot.teardown())

    global mailBox
    mailBox[wid] = box
    return

mailBox = []
splits = 16

def main():

    errorFile = "error.txt"
    urlFile = "urls.csv"
    downloadDir = "output_dir"

    if (not os.path.exists(downloadDir)) or (not os.path.exists(downloadDir)):
        print("Please make sure the given download paths exist.")
        return

    rows = []

    with open(urlFile, 'r') as file:
        reader = csv.reader(file, delimiter=',')
        for row in reader:
            rows.append(row)

    retries = 3
    ua = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:143.0) Gecko/20100101 Firefox/143.0" #placeholder

    cpus = cpu_count()#good as a placeholder
    #cpus = 10

    global mailBox
    mailBox = list(range(cpus))
    ids = len(mailBox)

    chunks = []
    chunk_size = len(rows) // ids
    for i in range(ids):
        j = i*chunk_size
        if i == ids - 1:
            chunks.append(rows[j:])
        else:
            chunks.append(rows[j: j + chunk_size])

    split_size = chunk_size // splits
    error = open(errorFile, 'w')

    for j in range(splits):
        k = j * split_size
        if j == splits - 1:
            worker_threads = [Thread(target=worker_loop, args=(x[k:], i, retries, ua, downloadDir,)) for i, x in enumerate(chunks)]
        else:
            worker_threads = [Thread(target=worker_loop, args=(x[k: k + split_size], i, retries, ua, downloadDir,)) for i, x in enumerate(chunks)]

        for t in worker_threads:
            t.start()

        for t in worker_threads:
            t.join()

        #outputs failures to error file
        for ls in mailBox:
            for box in ls:
                for url in box:
                    print(url, file=error)

        mailBox = list(range(cpus))

    error.close()

if __name__ == "__main__":
        main()

