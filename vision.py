import cv2
from ollama import Client 

client  = Client(host = "http://127.0.0.1:11434")


def analyze_frame(frame, question):

    frame = cv2.resize(frame, (640, 480))

    # conver the opencv image into JPEG bytes
    success, encoded_image =  cv2.imencode(".jpg", frame)

    if not success:
        raise RuntimeError("Unable to encode the image")

    image_bytes =  encoded_image.tobytes()

    # Send the image and the question to the VLM

    response =  client.chat(
        model =  "gemma3:4b",
        messages=[
            {
            "role" : "user",
            "content" : question,
            "images" : [image_bytes]
            }
        ]



    )

    return response.message.content
