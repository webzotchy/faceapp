from fastapi import FastAPI, UploadFile
import face_recognition
import numpy as np
import io

app = FastAPI()

@app.post("/process")
async def process_image(photo: UploadFile):
    contents = await photo.read()
    img = face_recognition.load_image_file(io.BytesIO(contents))
    locations = face_recognition.face_locations(img)
    results = []
    for top, right, bottom, left in locations:
        h, w = bottom - top, right - left
        x, y = left, top
        face_crop = img[top:bottom, left:right]
        encodings = face_recognition.face_encodings(face_crop)
        if encodings:
            embedding = encodings[0].tolist()
            results.append({"bbox": [x, y, w, h], "embedding": embedding})
    return {"faces": results}
