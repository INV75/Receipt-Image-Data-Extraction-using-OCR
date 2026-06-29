import cv2
import numpy as np
import pytesseract
import os
import sys

# ==========================================
# CONFIGURATION
# ==========================================
# Path to your Tesseract installation
TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Your file path
IMAGE_PATH = r'C:\Users\Lenovo\Downloads\AF1 Receipt.jpeg'

# Safety Check: Verify Tesseract exists
if not os.path.exists(TESSERACT_PATH):
    print("---------------------------------------------------------")
    print("❌ CRITICAL ERROR: Tesseract OCR is not installed or the path is wrong.")
    print(f"Python looked for it here: {TESSERACT_PATH}")
    print("---------------------------------------------------------")
    sys.exit(1)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def preprocess_for_ocr(image):
    """
    Prepares a receipt image for OCR without aggressive warping.
    Uses scaling and contrast enhancement.
    """
    # 1. Scale up the image (Tesseract reads larger text much better)
    # We scale it up by 2x using cubic interpolation for smoothness
    scaled = cv2.resize(image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # 2. Convert to Grayscale
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)

    # 3. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # This specifically fixes uneven lighting/shadows on receipts without blowing out the text
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(gray)

    # 4. Slight Gaussian Blur to remove background noise (grain)
    # Keeping the kernel small (3x3) so we don't blur the text itself
    blurred = cv2.GaussianBlur(contrast_enhanced, (3, 3), 0)

    # Note: Modern Tesseract (v4/v5) uses LSTM neural networks that actually perform 
    # better on clean grayscale images rather than harshly binarized (black and white) images.
    # Therefore, we skip the harsh adaptiveThresholding here.
    
    return blurred

# ==========================================
# MAIN PIPELINE
# ==========================================
def main():
    print(f"\nLoading image from: {IMAGE_PATH}")
    
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ Error: Could not find the image at {IMAGE_PATH}.")
        return

    # Load the image
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print("❌ Error: Image could not be loaded by OpenCV. Check the file.")
        return

    print("Enhancing image and extracting text... (This may take a moment)")
    
    # Preprocess the image
    processed_image = preprocess_for_ocr(image)

    # Tesseract Configuration:
    # --oem 3 : Use the default Neural Net (LSTM) engine
    # --psm 4 : Assume a single column of text of variable sizes (Best for Receipts/Invoices)
    custom_config = r'--oem 3 --psm 4'
    
    try:
        # Extract text
        extracted_text = pytesseract.image_to_string(processed_image, config=custom_config)
    except Exception as e:
        print(f"❌ Error during OCR execution: {e}")
        return
    
    # Clean up the text (remove excessive blank lines)
    # This splits the text by lines, removes entirely blank lines, and joins it back together
    cleaned_lines = [line.strip() for line in extracted_text.splitlines() if line.strip()]
    final_text = "\n".join(cleaned_lines)
    
    # Generate and save the clean .txt file
    output_dir = os.path.dirname(IMAGE_PATH)
    base_name = os.path.basename(IMAGE_PATH).split('.')[0]
    output_file = os.path.join(output_dir, f"{base_name}_Text.txt")
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(final_text)
        
    print("\n--- DONE ---")
    print(f"✅ Successfully generated a clean text file at: {output_file}")
    
    # Print a preview to the terminal
    print("\n--- TEXT PREVIEW ---")
    print(final_text[:500] + "\n... [TRUNCATED] ...")

if __name__ == "__main__":
    main()
