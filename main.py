import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image, ImageDraw, ImageFont

# Load the model
model = load_model('emotion_detection.h5')
model.save('emotion_detection_resaved.h5')

# Define emotion labels in Vietnamese
emotion_labels = ['Giận dữ', 'Ghê sợ', 'Sợ hãi', 'Hạnh phúc', 'Buồn', 'Bất ngờ', 'Vô Cảm']
# Load a font that supports Vietnamese characters
# You can replace 'arial.ttf' with the path to a font file that supports Vietnamese
font_path = "/path/to/your/font/arial.ttf"  # Update this path with a valid .ttf file
font = ImageFont.truetype(font_path, 24)

def detect_emotion(frame):
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Load OpenCV's Haar Cascade for face detection
    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Detect faces
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    
    # Convert OpenCV image (BGR) to PIL format (RGB)
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    # Process each detected face
    for (x, y, w, h) in faces:
        # Extract face region of interest (ROI)
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (48, 48))
        face = face.astype("float") / 255.0
        face = img_to_array(face)
        face = np.expand_dims(face, axis=0)
        
        # Predict emotion
        predictions = model.predict(face)[0]
        emotion_index = np.argmax(predictions)
        emotion_label = emotion_labels[emotion_index]
        
        # Draw a rectangle around the face
        draw.rectangle([(x, y), (x + w, y + h)], outline="blue", width=2)
        
        # Add the emotion label using Pillow
        draw.text((x, y - 30), emotion_label, font=font, fill="blue")
    
    # Convert back to OpenCV format (BGR)
    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    return frame

# Capture video from webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect emotion in the frame
    frame = detect_emotion(frame)
    
    # Display the output
    cv2.imshow('Emotion Detection', frame)
    
    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
