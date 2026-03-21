import os
import requests
import time
from dotenv import load_dotenv
# Load environment variables
load_dotenv()     
ACCESS_KEY = os.getenv("ACCESS_KEY")
IMAGE_DIR = os.getenv("IMAGE_DIR")
QUERY = os.getenv("QUERY")
COUNT = int(os.getenv("COUNT"))
os.makedirs(IMAGE_DIR, exist_ok=True)

def fetch_random_images():
    url = "https://api.unsplash.com/photos/random"
    params = {
        "client_id": ACCESS_KEY,
        "query": QUERY,
        "count": COUNT
    }
    
    response = requests.get(url, params=params)
    if response.status_code == 200:
        photos = response.json()
        for i, photo in enumerate(photos):
            img_url = photo["urls"]["regular"]
            img_data = requests.get(img_url).content
            
            filename = f"image_{i}_{photo['id']}.jpg"
            filepath = os.path.join(IMAGE_DIR, filename)
            
            with open(filepath, "wb") as f:
                f.write(img_data)
            
            print(f"Downloaded: {filename}")
            # Brief sleep to avoid hitting rate limits too fast
            time.sleep(0.5)
    else:
        print(f"Error: {response.status_code}, {response.text}")

if __name__ == "__main__":
    fetch_random_images()