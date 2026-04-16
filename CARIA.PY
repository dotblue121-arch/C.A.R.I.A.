from ultralytics import YOLO
import cv2
import serial
import time

# Conectar Arduino
arduino = serial.Serial('COM9', 9600)
time.sleep(2)

# Cargar modelo
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    detected_person = False

    for r in results:
        for box in r.boxes:
            clase = int(box.cls[0])

            if clase == 0:  # 0 = person
                detected_person = True

    if detected_person:
        print("Persona detectada → abrir puerta")
        arduino.write(b'1')
        time.sleep(3)  # evitar spam

    annotated = results[0].plot()
    cv2.imshow("YOLO", annotated)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()