import urllib.request
import os

os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
print("Downloading tinyshakespeare...")
urllib.request.urlretrieve(url, "data/input.txt")
text = open("data/input.txt").read()
print(f"Downloaded: {len(text):,} characters")
print("First 200 chars:")
print(text[:200])
