import requests

# The URL of your running AI server's object detection endpoint
url = 'http://127.0.0.1:5000/make_object_prediction'

# Open the test image we saved
print("Sending image to SANJAYA server...")
with open('test.jpg', 'rb') as img:
    files = {'image': img}
    # Send the HTTP POST request to the server
    response = requests.post(url, files=files)

# Print what the AI saw!
print("Server Response:")
print(response.json())
