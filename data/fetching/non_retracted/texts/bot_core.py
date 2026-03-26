from selenium import webdriver
import os
from selenium.webdriver.common.keys import Keys
from selenium.common.exceptions import InvalidCookieDomainException
from selenium.common.exceptions import TimeoutException
import time

class scraper:
    def __init__(self, downloadDir="", retries=3, UA="", wait=40, pollTime=2, criticalWait=4.5):
        self.retries = retries
        self.dir = downloadDir
        self.wait = wait
        self.pollTime = pollTime #NOTE defines pollTime in seconds
        self.criticalWait = criticalWait

        options = webdriver.ChromeOptions()
        options.add_argument("--window-size=1550,1000")
        options.add_argument("--ignore-certificate-errors")
        options.add_argument("--allow-running-insecure-content")
        options.add_argument(f'user-agent={UA}')

        options.add_argument("--headless=new")
        options.add_argument("--disable-gpu")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--blink-settings=imagesEnabled=false")#prevents images from loading; decently improves speed
        options.add_argument("--disable-extensions")
        options.add_argument("--mute-audio")
        options.add_argument("--disable-renderer-backgrounding")

        image_preferences = {"profile.managed_default_content_settings.images": 2}
        options.add_experimental_option("prefs", image_preferences)

        options.add_argument("--disable-background-timer-throttling")
        options.add_argument("--disable-backgrounding-occluded-windows")

        options.add_argument("--disable-application-cache")
        options.add_argument("--disable-setuid-sandbox")

        if not os.path.exists(downloadDir):
            raise Exception("Cannot download with a non-existant download Directory")

        directory = downloadDir
        prefs = {"download.default_directory" : directory,
                 "download.prompt_for_download" : False,
                 "download.directory_upgrade": True,
                 "plugins.always_open_pdf_externally": True
                 }
        options.add_experimental_option('prefs', prefs)

        self.driver = webdriver.Chrome(options=options)

        self.failedDOIList = []

    def teardown(self):
        self.driver.quit()
        return self.failedDOIList

    def check_for_download(self):
        start_time = time.time()
        while time.time() - start_time < self.criticalWait:
            time.sleep(self.pollTime)
            files = os.listdir(self.dir)
            if (files != []):
                return True
        return False

    def wait_for_downloads(self):
        start_time = time.time()
        while time.time() - start_time < self.wait:
            files = os.listdir(self.dir)
            download_files = [f for f in files if (f.endswith(".crdownload")) or (f.startswith(".com.google.Chrome"))]
            if (not download_files):
                return True
            time.sleep(self.pollTime) #might want to move this after the check so that it skips directories with stuff already in it.
        return False

    #NOTE can maybe reduce failures with getElementByXPath("//a[@*='Download']") to find download buttons on the page
    def downloadPdf(self, url):

        retries = self.retries

        for _ in range(retries):
            try:
                self.driver.get(url) #can error apparently
                break
            except:
                continue
        else:
            self.failedDOIList.append(url)

        if self.check_for_download():#waits the criticalWait to see if anything is going to show
            for _ in range(retries): #retries might not be the best thing here
                if self.wait_for_downloads():
                    break
                else:
                    continue
            else:
                self.failedDOIList.append(url)

        return

