import cv2
import pytesseract
import numpy as np
import json
import os

# Predefined keys in strict order -- to ensure the key information extracted correctly
predefined_keys = [
    "Aircraft Model",
    "Registration Number",
    "Departure Airport",
    "Arrival Airport",
    "Crew",
    "Fuel",
    "Load",
    "Defect Message"
]

image_paths = [
    "image/image1.png",
    "image/image1.png",
]

image_paths = [p for p in image_paths if os.path.exists(p)]
if not image_paths:
    raise ValueError("No valid images found!")

# Ensure output folder exists
os.makedirs("output", exist_ok=True)

def extract_table_json(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

    # Optional: dilate to merge letters
    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    # OCR detection
    data = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT)

    # Step 1: Detect first column rows by y-coordinate 
    words_info = []
    img_width = img.shape[1]
    for i, text in enumerate(data['text']):
        if text.strip() == "":
            continue
        if data['left'][i] < img_width // 2:  
            words_info.append({
                "text": text.strip(),
                "x": data['left'][i],
                "y": data['top'][i]
            })

    # Group words by row (y-coordinate) -- to allow it extract phrase no word by word
    rows_y = []
    words_info = sorted(words_info, key=lambda w: w["y"])
    row_threshold = 20
    current_row = []
    last_y = -row_threshold*2

    for word in words_info:
        if abs(word["y"] - last_y) > row_threshold:
            if current_row:
                rows_y.append(current_row)
            current_row = [word]
        else:
            current_row.append(word)
        last_y = word["y"]
    if current_row:
        rows_y.append(current_row)

    # Step 2: Extract second column values based on y-coordinate of first column
    json_data = {}
    for i, key in enumerate(predefined_keys):
        if i < len(rows_y):
            row_words = rows_y[i]
            top_y = min(w['y'] for w in row_words)
            bottom_y = max(w['y'] + 10 for w in row_words)

            # Find words on right side (second column)
            value_words = []
            for j, text in enumerate(data['text']):
                if text.strip() == "":
                    continue
                word_top = data['top'][j]
                word_bottom = word_top + data['height'][j]
                if top_y - 5 <= word_top <= bottom_y + 5 and data['left'][j] > img_width // 2:
                    value_words.append((data['left'][j], text.strip()))
            value_words_sorted = sorted(value_words, key=lambda x: x[0])
            value = " ".join([w[1] for w in value_words_sorted])
            json_data[key.lower().replace(" ", "_")] = value
        else:
            json_data[key.lower().replace(" ", "_")] = ""
    
    json_data["image_file"] = os.path.basename(img_path)
    return json_data

all_data = []
for img_path in image_paths:
    json_data = extract_table_json(img_path)
    all_data.append(json_data)

output_path = os.path.join("output", "output1.json")
with open(output_path, "w") as f:
    json.dump(all_data, f, indent=4)

print(f"Combined JSON saved successfully to {output_path}")