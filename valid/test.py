from ultralytics import YOLO
import cv2

# Load the trained YOLOv8 model
model = YOLO("runs/detect/train9/weights/best.pt")

# Explicitly define the path to the image
image_path = r"C:\Users\nitis\OneDrive\Documents\cspyolov8\test\images\IMG_20241113_133703_Burst09_jpg.rf.de98e0a3c546f9bed755dc04d936f43a.jpg"

# Read the image
image = cv2.imread(image_path)

# Check if the image was read correctly
if image is None:
    print(f"Error: Could not load the image at {image_path}.")
else:
    print("Image loaded successfully.")
    
    # Perform detection on the image
    results = model(image)
    
    # Visualize detections on the image
    annotated_image = results[0].plot()
    
    # Display the image with detections
    cv2.imshow("Test Image Detection", annotated_image)
    cv2.waitKey(0)  # Press any key to close the window

# Close all OpenCV windows
cv2.destroyAllWindows()


