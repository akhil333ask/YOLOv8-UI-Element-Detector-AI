from ultralytics import YOLO
import cv2

# --- CONFIGURATION ---
# Path to your custom-trained model weights
MODEL_PATH = 'runs/detect/train2/weights/best.pt'

# Path to the image you want to test
IMAGE_PATH = 'test.png'

# === CHANGE #1: Set Confidence Threshold ===
# We are setting confidence to 1.0 as requested.
# NOTE: This is extremely high and may result in ZERO detections. 
# A more practical value might be 0.7 or 0.8.
CONFIDENCE_THRESHOLD = 0.01
# --- END CONFIGURATION ---


# Load your custom model
try:
    model = YOLO(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Run prediction on the image with the specified confidence
print(f"Running inference on {IMAGE_PATH} with a confidence threshold of {CONFIDENCE_THRESHOLD}...")
results = model.predict(IMAGE_PATH, conf=CONFIDENCE_THRESHOLD)

# The 'results' object contains all the detection information.
result = results[0]

# --- Visualize the results ---
# We will manually draw the boxes to control the label format.
annotated_image = result.orig_img.copy() # Start with a clean copy of the original image

print(f"\nFound {len(result.boxes)} objects matching the criteria.")
for box in result.boxes:
    # Get box coordinates
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    
    # Get confidence and class info
    confidence = float(box.conf[0])
    class_id = int(box.cls[0])
    label_name = result.names[class_id]
    
    # === CHANGE #2: Format Label with 4 Decimal Places ===
    label_text = f"{label_name} {confidence:.4f}"
    
    # Print to console
    print(f"  - Detected '{label_name}' with confidence {confidence:.4f} at [{x1}, {y1}, {x2}, {y2}]")
    
    # Draw bounding box on the image
    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 255), 2) # Cyan box
    
    # Prepare to draw the label text
    (text_width, text_height), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    
    # Draw a filled rectangle for the label background
    cv2.rectangle(annotated_image, (x1, y1 - text_height - baseline), (x1 + text_width, y1), (0, 255, 255), -1)
    
    # Draw the label text (in black for contrast)
    cv2.putText(annotated_image, label_text, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

# Display the image with detections in a popup window
cv2.imshow("Detection Results (High Precision)", annotated_image)

# Save the annotated image to a file
output_path = "test_result_high_precision.png"
cv2.imwrite(output_path, annotated_image)
print(f"\nAnnotated image saved to: {output_path}")

# Wait for a key press and then close the image window
print("Press any key to exit...")
cv2.waitKey(0)
cv2.destroyAllWindows()