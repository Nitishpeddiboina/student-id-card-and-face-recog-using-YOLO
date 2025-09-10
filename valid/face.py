from ultralytics import YOLO
import cv2

# Load the trained YOLOv8 model
model = YOLO(r"C:\Users\nitis\OneDrive\Documents\cspyolov8\runs\detect\train9\weights\best.pt")  # Update with the correct path to your model

# Define the list of known class names (corresponding to your dataset)
known_classes = ['22', 'Akash', 'Face', 'ID-Card-Face', 'Indrakarun', 'Nithin', 'nitish', 'vikram']  # Trained classes

# Define the confidence threshold for detection
CONFIDENCE_THRESHOLD = 0.7

# Open the webcam (0 is the default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()  # Read a frame from the webcam
    
    if ret:
        # Perform detection on the current frame
        results = model(frame)  # Run YOLO detection

        # Get the detections (boxes, labels, and confidences)
        boxes = results[0].boxes  # Detected boxes
        labels = results[0].names  # Class names for detections
        confidences = results[0].boxes.conf  # Confidence scores for each detection
        
        # Loop through all the detections
        for i, box in enumerate(boxes):
            if confidences[i] > CONFIDENCE_THRESHOLD:
                # Get the label name (person, ID card, etc.)
                label = labels[int(box.cls)]
                
                # Check if the detected class is in your known classes
                if label in known_classes:
                    # Initialize variable for ID card detection
                    id_card_detected = False
                    
                    # Check if ID card is detected along with the person
                    for j, box2 in enumerate(boxes):
                        if labels[int(box2.cls)] == 'ID-Card-Face' and confidences[j] > CONFIDENCE_THRESHOLD:
                            id_card_detected = True
                    
                    # Print the result based on ID card presence
                    if id_card_detected:
                        cv2.putText(frame, f"{label} = present", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, f"{label} = absent", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                else:
                    # If it's an unknown person (class not in known_classes)
                    cv2.putText(frame, "Unknown person entered", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Display the frame with annotations
        annotated_frame = results[0].plot()
        
        # Show the frame with "Present" or "Absent" status
        cv2.imshow("Real-time Detection", annotated_frame)  # Show the frame with detection results
        
    else:
        print("Error: Could not read frame.")
        break

    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the OpenCV window
cap.release()
cv2.destroyAllWindows()