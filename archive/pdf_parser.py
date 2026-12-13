import pymupdf
import re
from urllib.parse import urlparse
from pathlib import Path
import requests

def download_data_from_pdf_url(pdf_path, output_path):
        """
        This function is meant to read a pdf with url's listed for data reference, ping the site, and download the data files
        """
        titles = []
        doc = pymupdf.open(pdf_path)

        for page in doc:
                # print(page.get_text())
                text = page.get_text()
                urls = re.findall(r'https?://\S+', text)
                for url in urls:
                        parts = urlparse(url).path.split('/')
                        basename = parts[-1]
                        dataset_id = parts[-2]

                        download_url = f"https://archive.ics.uci.edu/static/public/{dataset_id}/{basename}.zip"

                        response = requests.get(download_url)

                        title = basename.replace('+', ' ')
                        filename = title + '.zip'
                        filepath = Path(output_path) / filename

                        filepath.write_bytes(response.content)
                        print(f"Downloaded: {filename}")

                        titles.append(title)

        return titles
