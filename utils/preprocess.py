import base64
import io
from PIL import Image
import numpy as np

def preprocess_image(b64_string):
    image_data = b64_string.split(",")[1]
    image = Image.open(io.BytesIO(base64.b64decode(image_data)))
    image = image.resize((128, 128))
    image_array = np.expand_dims(np.array(image) / 255.0, axis=0)
    return image_array