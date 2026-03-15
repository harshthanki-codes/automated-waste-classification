import requests

url = "http://127.0.0.1:5000/predict"

file_path = "test_images/Figure_1.png"   # <-- change to any image

files = {'file': open(file_path, 'rb')}
response = requests.post(url, files=files)

print("Server Response:")
print(response.json())
