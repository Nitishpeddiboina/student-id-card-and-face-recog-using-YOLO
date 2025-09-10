import os

# Check if the paths exist
test_path = r'C:\Users\nitis\OneDrive\Documents\cspyolov8\test\images'
train_path = r'C:\Users\nitis\OneDrive\Documents\cspyolov8\train\images'
valid_path = r'C:\Users\nitis\OneDrive\Documents\cspyolov8\valid\images'

print("Test path exists:", os.path.exists(test_path))
print("Train path exists:", os.path.exists(train_path))
print("Valid path exists:", os.path.exists(valid_path))

# Check if the directories contain image files
if os.path.exists(test_path):
    print("Test images:", len(os.listdir(test_path)))
if os.path.exists(train_path):
    print("Train images:", len(os.listdir(train_path)))
if os.path.exists(valid_path):
    print("Valid images:", len(os.listdir(valid_path)))
