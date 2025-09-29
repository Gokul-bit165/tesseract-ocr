import os
import json
import easyocr
import requests # We use the requests library to talk to our local Ollama server

# --- CONFIGURATION ---
# No API key needed! We are running everything locally.
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
# Make sure this model name matches the one you downloaded with 'ollama run'
# Change this line in your script
OLLAMA_MODEL = "llama3:8b" 

# --- FUNCTIONS ---

def extract_text_from_image(image_path):
    """
    Extracts text from an image using EasyOCR. (This function is unchanged)
    """
    print("Step 1: Extracting text from image with EasyOCR...")
    try:
        reader = easyocr.Reader(['en'])
        result = reader.readtext(image_path, detail=0, paragraph=True)
        raw_text = "\n".join(result)
        print("✅ OCR extraction successful.")
        return raw_text
    except Exception as e:
        print(f"❌ Error during OCR extraction: {e}")
        return None

def get_json_from_local_llm(raw_text):
    """
    Sends the extracted text to a local LLM hosted by Ollama
    and returns the structured JSON output.
    """
    print("\nStep 2: Sending text to local LLM for parsing...")

    # The universal prompt you provided
    # IMPROVED PROMPT
    prompt = f"""
You are an expert data extraction model. Your task is to accurately extract information from the noisy OCR text of an invoice and return a clean, valid JSON object. Be resilient to typos and formatting errors in the source text.

**Instructions:**
1.  Extract the fields listed in the desired JSON structure.
2.  If a value is not found or is unreadable, use `null`.
3.  All monetary values should be strings of numbers, removing any currency symbols or commas. For example, "28,047/-" should become "28047".
4.  The `Product_Details` must be a list of objects.

**Example:**

<Example OCR Text>
GSTIN 12ABCDE1234A1Z5 TAX INVOICE
To: Cool Gadgets Invoice No. 42
Date: 15/10/2o24
Product Qty Rate Total
Widget A 2.O 5OO I000
</Example OCR Text>

<Example JSON Output>
{{
  "Invoice_No": "42",
  "Invoice_Date": "15/10/2024",
  "Buyer_Name": "Cool Gadgets",
  "Product_Details": [
    {{
      "Name of Product": "Widget A",
      "Qty": "2.0",
      "Rate": "500",
      "Amount": "1000"
    }}
  ]
}}
</Example JSON Output>


**Now, perform the extraction on the following real OCR text:**

<Real OCR Text>
{raw_text}
</Real OCR Text>

Return only the valid JSON object based on the real OCR text. Do not include any other text or explanations.
"""

    try:
        # Prepare the payload for the Ollama API
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "format": "json",  # This is a key feature of Ollama! It forces the model to output valid JSON.
            "stream": False
        }
        
        # Send the request to the local Ollama server
        response = requests.post(OLLAMA_ENDPOINT, json=payload)
        response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)

        # The response from Ollama is a JSON string where the actual model output is in the "response" key.
        response_text = response.json()['response']
        
        print("✅ LLM parsing successful.")
        return json.loads(response_text)
    
    except requests.exceptions.RequestException as e:
        print(f"❌ Error: Could not connect to Ollama server at {OLLAMA_ENDPOINT}.")
        print("Please ensure Ollama is running.")
        return None
    except Exception as e:
        print(f"❌ Error during LLM parsing: {e}")
        print("--- LLM Raw Response ---")
        print(response.text if 'response' in locals() else "No response received.")
        print("------------------------")
        return None

# --- MAIN EXECUTION ---

if __name__ == "__main__":
    invoice_image_path = "sample1.jpg" 

    if not os.path.exists(invoice_image_path):
        print(f"❌ Error: Image file not found at '{invoice_image_path}'")
    else:
        # 1. Extract text
        ocr_text = extract_text_from_image(invoice_image_path)
        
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