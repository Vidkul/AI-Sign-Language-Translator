import tensorflow as tf
import numpy as np
import cv2
import os

# -----------------------------
# Load the saved model
# -----------------------------
model = tf.keras.models.load_model("asl_transfer_model.h5")  # or .keras if you saved as new format

# -----------------------------
# Load class names
# -----------------------------
dataset_path = "asl_alphabet_train"  # same folder used for training
class_names = sorted(os.listdir(dataset_path))

# -----------------------------
# Real-time webcam prediction
# -----------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    x0, y0, width = 100, 100, 300
    roi = frame[y0:y0+width, x0:x0+width]
    cv2.rectangle(frame, (x0, y0), (x0+width, y0+width), (0, 255, 0), 2)

    img = cv2.resize(roi, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    class_index = np.argmax(pred)
    label = class_names[class_index]

    cv2.putText(frame, f'Prediction: {label}', (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("ASL Hand Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):  # press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()