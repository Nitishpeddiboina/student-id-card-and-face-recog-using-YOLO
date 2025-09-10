from ultralytics import YOLO
import cv2

# Load the trained YOLOv8 model
model = YOLO(r"C:\Users\nitis\OneDrive\Documents\cspyolov8\runs\detect\train9\weights\best.pt")  # Update with the correct path to your model

# Define the list of known class names (corresponding to your dataset)
known_classes = ['22', 'Akash', 'Face', 'ID-Card-Face', 'Indrakarun', 'Nithin', 'nitish', 'vikram']  # Trained classes

# Define the confidence threshold for detection
CONFIDENCE_THRESHOLD = 0.7

# Load pre-trained face detector (Haar Cascade or another method)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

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
        
        detected_people = []  # List to store names of detected people
        
        # Loop through all the detections
        for i, box in enumerate(boxes):
            if confidences[i] > CONFIDENCE_THRESHOLD:
                # Get the label name (person, ID card, etc.)
                label = labels[int(box.cls)]
                
                # Check if the detected class is in your known classes
                if label in known_classes:
                    # Check if the detected object is a 'Face' and check for ID card
                    if label == 'Face':  # You can customize this condition to detect the face more specifically
                        print(f"Detected: {label} with confidence {confidences[i]:.2f}")

                        # Placeholder for ID card detection logic (e.g., check if ID card is visible)
                        id_card_detected = False  # Implement your own logic to check for ID card presence
                        
                        # Example logic: Check if the person is wearing an ID card by checking for 'ID-Card-Face'
                        if 'ID-Card-Face' in labels:
                            id_card_detected = True
                        
                        # Print the result based on ID card presence
                        if id_card_detected:
                            print(f"{label} = present")
                        else:
                            print(f"{label} = absent")
                    
                    else:
                        # If the class is one of the known people, check if they are wearing the ID card
                        print(f"Detected: {label} with confidence {confidences[i]:.2f}")

                        # Check if ID card is detected along with the person
                        id_card_detected = False  # Implement your own logic to detect ID card
                        
                        if 'ID-Card-Face' in labels:
                            id_card_detected = True
                        
                        if id_card_detected:
                            print(f"{label} = present")
                        else:
                            print(f"{label} = absent")
                
                else:
                    # If it's an unknown person (class not in known_classes)
                    print("Unknown person entered")
        
        # Display the frame with annotations
        annotated_frame = results[0].plot()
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
