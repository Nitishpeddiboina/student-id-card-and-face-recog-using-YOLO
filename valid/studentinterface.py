import cv2
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO(r"C:\Users\nitis\OneDrive\Documents\cspyolov8\runs\detect\train9\weights\best.pt")

# Define known classes
known_classes = ['22', 'Akash', 'Face', 'ID-Card-Face', 'Indrakarun', 'Nithin', 'nitish', 'vikram']
CONFIDENCE_THRESHOLD = 0.7

# Create the main window
root = tk.Tk()
root.title("Student ID Card Detection")
root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}")  # Full screen

# Load and display background image (college image)
bg_image = Image.open("valid\imageee\kluimage.jpg")
bg_image = bg_image.resize((root.winfo_screenwidth(), root.winfo_screenheight()), Image.LANCZOS)
bg_photo = ImageTk.PhotoImage(bg_image)

canvas = tk.Canvas(root, width=root.winfo_screenwidth(), height=root.winfo_screenheight())
canvas.pack(fill="both", expand=True)
canvas.create_image(0, 0, anchor="nw", image=bg_photo)

# Add heading text at the top center
canvas.create_text(root.winfo_screenwidth()//2, 50, text="STUDENT ID CARD DETECTION", 
                   font=("Arial", 30, "bold"), fill="black")

# Function to start detection
def start_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        results = model(frame)  # Run YOLO detection
        boxes = results[0].boxes
        labels = results[0].names
        confidences = results[0].boxes.conf

        for i, box in enumerate(boxes):
            if confidences[i] > CONFIDENCE_THRESHOLD:
                label = labels[int(box.cls)]
                if label in known_classes:
                    id_card_detected = any(labels[int(box2.cls)] == 'ID-Card-Face' and confidences[j] > CONFIDENCE_THRESHOLD
                                           for j, box2 in enumerate(boxes))
                    text = f"{label} = present" if id_card_detected else f"{label} = absent"
                    color = (0, 0, 0) if id_card_detected else (0, 0, 255)
                    cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                else:
                    cv2.putText(frame, "Unknown person entered", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        annotated_frame = results[0].plot()
        cv2.imshow("Real-time Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Add "Start Detection" button
start_button = Button(root, text="Start Detection", font=("Arial", 20, "bold"), bg="green", fg="white", 
                      command=start_detection)
start_button.place(x=root.winfo_screenwidth()//2 - 100, y=root.winfo_screenheight() - 100)

# Run the UI
root.mainloop()
