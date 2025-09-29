import os
import json
import requests
import cv2  # OpenCV for image processing
import pytesseract # Python wrapper for Tesseract
from PIL import Image

# --- CONFIGURATION ---

# 1. Tesseract Configuration
# TODO: After fine-tuning, update these two lines with your custom model's details.
# For now, it uses the default English model.
TESSDATA_DIR = None  # Set to the directory of your custom .traineddata file, e.g., 'C:/path/to/tessdata'
MODEL_NAME = 'eng'   # Set to the name of your custom model, e.g., 'RetailInvoice'

# 2. Ollama LLM Configuration
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:8b"

# 3. Directory Configuration
INPUT_IMAGE_DIR = "invoices"
PROCESSED_IMAGE_DIR = "processed_images"


# --- FUNCTIONS ---

def preprocess_image(image_path):
    """
    Cleans an image for better OCR performance using OpenCV.
    """
    print(f"  - Pre-processing '{image_path}'...")
    try:
        image = cv2.imread(image_path)
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        binary_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # Save the processed image for review
        if not os.path.exists(PROCESSED_IMAGE_DIR):
            os.makedirs(PROCESSED_IMAGE_DIR)
        
        filename = os.path.basename(image_path)
        processed_path = os.path.join(PROCESSED_IMAGE_DIR, f"processed_{filename}")
        cv2.imwrite(processed_path, binary_image)
        print(f"  - Saved processed image to '{processed_path}'")
        
        return binary_image
    except Exception as e:
        print(f"❌ Error during image pre-processing: {e}")
        return None

def run_ocr(processed_image_obj):
    """
    Performs OCR on a pre-processed image using Tesseract.
    """
    print("Step 1: Extracting text with Tesseract OCR...")
    try:
        # Build the Tesseract configuration string
        config = ""
        if TESSDATA_DIR:
            config += f'--tessdata-dir "{TESSDATA_DIR}"'

        # Run Tesseract
        text = pytesseract.image_to_string(processed_image_obj, lang=MODEL_NAME, config=config)
        
        print("✅ OCR extraction successful.")
        return text
    except pytesseract.TesseractNotFoundError:
        print("❌ Tesseract Error: 'tesseract' is not installed or not in your PATH.")
        print("   Please install Tesseract from: https://github.com/tesseract-ocr/tesseract")
        return None
    except Exception as e:
        print(f"❌ An error occurred during OCR: {e}")
        return None

def parse_with_llm(ocr_text):
    """
    Parses the raw OCR text into JSON using a local LLM.
    """
    print("\nStep 2: Parsing text with local LLM...")
    prompt = f"""
    You are an expert data extraction model. From the following OCR text of an invoice,
    extract the key fields into a clean JSON object. Correct any obvious OCR errors.

    The required JSON fields are:
    - Invoice_No
    - Invoice_Date
    - Buyer_Name
    - GSTIN
    - Product_Details (list of items with: Name_of_Product, HSN_Code, Qty, Rate, Amount)
    - Grand_Total
    - Bank_Details (object with: Account_Name, Account_No, Bank_Name, IFSC)
    
    OCR Text:
    \"\"\"
    {ocr_text}
    \"\"\"
    
    Return only the valid JSON object.
    """
    try:
        payload = {"model": OLLAMA_MODEL, "prompt": prompt, "format": "json", "stream": False}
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
        # Pipeline Step 1: Pre-process the image
        processed_image = preprocess_image(image_path)
        
        if processed_image is not None:
            # Pipeline Step 2: Run OCR
            raw_text = run_ocr(processed_image)
            
            if raw_text:
                print("\n--- Raw OCR Text ---")
                print(raw_text)
                print("--------------------\n")

                # Pipeline Step 3: Parse with LLM
                invoice_json = parse_with_llm(raw_text)
                
                if invoice_json:
                    print("\n--- Final Structured JSON Output ---")
                    print(json.dumps(invoice_json, indent=2))
                    print("------------------------------------\n")