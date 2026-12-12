# grabs tiny shakespeare (~1MB, all public domain) into data/input.txt
import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input.txt")

if os.path.exists(path):
    print("already downloaded:", path)
else:
    print("downloading tiny shakespeare...")
    urllib.request.urlretrieve(URL, path)
    print("saved to", path)
