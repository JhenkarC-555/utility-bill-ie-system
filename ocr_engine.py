import cv2
import numpy as np
import easyocr

# Initialize EasyOCR reader (downloads model once on first run)
reader = easyocr.Reader(['en'], gpu=False)

def extract_text(file_bytes: bytes, file_type: str) -> str:
    """
    Directly processes PNG/JPG bill image bytes using EasyOCR.
    """
    # 1. Decode raw image bytes into an OpenCV image matrix
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Could not decode image file. Ensure it is a valid PNG or JPG.")

    # 2. Extract text directly from the image array
    results = reader.readtext(img, detail=0)
    
    # 3. Join detected lines into structured text
    extracted_text = "\n".join(results)
    return extracted_text.strip()