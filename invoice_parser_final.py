import os
import json
import requests
import cv2  # OpenCV library for image processing
import easyocr
import numpy as np

# --- CONFIGURATION ---
# Directories
INPUT_IMAGE_DIR = "invoices"
PROCESSED_IMAGE_DIR = "processed_images"

# Ollama Configuration
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:8b" # A more capable model is recommended

# --- FUNCTIONS ---

def preprocess_image_for_ocr(image_path):
    """
    Loads an image, processes it to be OCR-friendly, and saves the result.
    Processing includes grayscaling, binarization (thresholding), and noise reduction.
    """
    print("  - Pre-processing image...")
    try:
        # Read the image using OpenCV
        image = cv2.imread(image_path)
        
        # 1. Convert to grayscale
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 2. Apply thresholding to get a binary image (pure black and white)
        # THRESH_OTSU automatically finds the optimal threshold value.
        _, binary_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Optional: Apply a median blur to remove salt-and-pepper noise
        processed_image = cv2.medianBlur(binary_image, 3)

        # Save the processed image for debugging
        if not os.path.exists(PROCESSED_IMAGE_DIR):
            os.makedirs(PROCESSED_IMAGE_DIR)
        
        filename = os.path.basename(image_path)
        processed_image_path = os.path.join(PROCESSED_IMAGE_DIR, f"processed_{filename}")
        cv2.imwrite(processed_image_path, processed_image)
        print(f"  - Saved processed image to: {processed_image_path}")

        return processed_image

    except Exception as e:
        print(f"❌ Error during image pre-processing: {e}")
        return None


def extract_text_from_image(processed_image_obj):
    """
    Extracts text from a pre-processed image object using EasyOCR.
    """
    print("Step 1: Extracting text from image with EasyOCR...")
    try:
        reader = easyocr.Reader(['en'])
        # Pass the processed image object (NumPy array) directly to EasyOCR
        result = reader.readtext(processed_image_obj, detail=0, paragraph=True)
        raw_text = "\n".join(result)
        print("✅ OCR extraction successful.")
        return raw_text
    except Exception as e:
        print(f"❌ Error during OCR extraction: {e}")
        return None

def get_json_from_local_llm(raw_text):
    """
    Sends the extracted text to a local LLM and returns structured JSON.
    """
    print("\nStep 2: Sending text to local LLM for parsing...")
    
    prompt = f"""
    You are an expert data extraction model. Your task is to accurately extract information from the noisy OCR text of an invoice and return a clean, valid JSON object. Be resilient to typos and formatting errors in the source text.
    
    **Instructions:**
    1. Extract all key fields from the invoice.
    2. If a value is not found or is unreadable, use `null`.
    3. All monetary values should be strings of numbers, removing any currency symbols or commas. For example, "28,047/-" should become "28047".
    4. The `Product_Details` must be a list of objects containing: `S.No`, `HSN Code`, `Name of Product`, `Qty`, `Rate`, and `Amount`.
    
    **Real OCR Text:**
    {raw_text}
    
    Return only the valid JSON object. Do not include any other text, explanations, or markdown formatting.
    """
    
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "format": "json",
            "stream": False
        }
        response = requests.post(OLLAMA_ENDPOINT, json=payload)
        response.raise_for_status()
        response_text = response.json()['response']
        print("✅ LLM parsing successful.")
        return json.loads(response_text)
    except Exception as e:
        print(f"❌ Error during LLM parsing: {e}")
        return None

# --- MAIN EXECUTION ---

if __name__ == "__main__":
    image_file = "sample1.jpg"
    image_path = os.path.join(INPUT_IMAGE_DIR, image_file)

    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found at '{image_path}'")
    else:
        # New Step: Pre-process the image first
        processed_image = preprocess_image_for_ocr(image_path)
        
        if processed_image is not None:
            # 1. Extract text from the CLEANED image
            ocr_text = extract_text_from_image(processed_image)
            
            if ocr_text:
                print("\n--- Raw OCR Text ---")
                print(ocr_text)
                print("--------------------\n")

                # 2. Get JSON from the local LLM
                invoice_json = get_json_from_local_llm(ocr_text)
                
                if invoice_json:
                    print("\n--- Final Structured JSON Output ---")
                    print(json.dumps(invoice_json, indent=2))
                    print("------------------------------------\n")