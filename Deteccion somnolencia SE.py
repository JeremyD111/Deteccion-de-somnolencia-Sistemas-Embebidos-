# -- coding: utf-8 --
from scipy.spatial import distance
from imutils import face_utils
import imutils
import dlib
import cv2
import time
import numpy as np
from picamera2 import Picamera2
import signal
import sys
import os
import RPi.GPIO as GPIO
import bluetooth
import threading
import face_recognition
import requests

# Dirección MAC de la ESP32 Bluetooth
esp32_mac_address = '3C:8A:1F:0B:F4:C2'
port = 1  # Puerto RFCOMM

# Parámetros
thresh = 0.205
frame_check = 8
periodo_gracia = 1.8

# Configuración GPIO
GPIO.setmode(GPIO.BCM)
BUZZER_PIN = 16
GPIO.setup(BUZZER_PIN, GPIO.OUT)

# Modelos
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# Inicializar cámara
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "XRGB8888", "size": (640, 480)})
picam2.configure(config)
picam2.start()
time.sleep(2)



# Cargar rostro autorizado
imagen_usuario = face_recognition.load_image_file("usuario.jpg")  # foto del conductor
encoding_usuario = face_recognition.face_encodings(imagen_usuario)[0]
rostros_autorizados = [encoding_usuario]

TELEGRAM_TOKEN = "8404272125:AAE5JRBvfQMKJh7MVyVXWoiJlWn565vWVro"
CHAT_ID = "6748092136"

def enviar_foto_telegram(path_imagen):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(path_imagen, "rb") as foto:
        payload = {"chat_id": CHAT_ID}
        files = {"photo": foto}
        r = requests.post(url, data=payload, files=files)
        if r.status_code == 200:
            print("[Telegram] Foto enviada correctamente ✅")
        else:
            print(f"[Telegram] Error al enviar foto: {r.text}")







def signal_handler(sig, frame):
    print("\n[Cierre] Deteniendo cámara y saliendo...")
    GPIO.cleanup()
    picam2.stop()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)


def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


# Activar zumbador
def activar_zumbador():
    for _ in range(5):
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(0.2)
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        time.sleep(0.2)


# Envío Bluetooth con timeout
def enviar_nivel_somnolencia(nivel):
    try:
        sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
        #sock.settimeout(1)  # máximo medio segundo de espera
        sock.connect((esp32_mac_address, port))
        mensaje = str(nivel)
        sock.send(mensaje)
        print(f"[Bluetooth] Enviado nivel de somnolencia: {mensaje}")
        sock.close()
    except Exception as e:
        print(f"[Bluetooth] Error al enviar datos: {e}")


########
def detectar_y_activar_zumbador_si_bluetooth_conectado():
    try:
        nearby_devices = bluetooth.discover_devices(duration=4, lookup_names=True)
        for addr, name in nearby_devices:
            if addr == esp32_mac_address:
                print(f"[Bluetooth] Dispositivo {name} ({addr}) detectado.")
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                time.sleep(0.5)
                GPIO.output(BUZZER_PIN, GPIO.LOW)
                break  # Salir después de encontrarlo
    except Exception as e:
        print(f"[Bluetooth] Error en detección: {e}")




# Enviar en segundo plano
def enviar_bluetooth_async(nivel):
    hilo_bt = threading.Thread(target=enviar_nivel_somnolencia, args=(nivel,))
    hilo_bt.daemon = True  # No bloquea el cierre del programa
    hilo_bt.start()





# Función principal
def main():
    activar_zumbador()
    flag = 0
    estado_anterior = 0
    tiempo_inicio_somnolencia = 0
    nivel_actual = 0
    nivel_alcanzado = 0
    contador_episodios = 0
    
    frame_counter = 0

    print("[Sistema] Iniciando monitoreo de somnolencia (presiona Ctrl+C para salir)\n")

    while True:
        frame = picam2.capture_array()
        #frame = imutils.resize(frame, width=600)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        #gray = cv2.GaussianBlur(gray, (3,3), 0)
        gray = cv2.equalizeHist(gray)
        subjects = detect(gray, 0)

        somnolencia_actual = False

        for subject in subjects:
            shape = predict(gray, subject)
            shape = face_utils.shape_to_np(shape)
            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            
            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

            if ear < thresh:
                flag += 1
                print(f"[INFO] EAR: {ear:.3f} - Frames somnoliento: {flag}/{frame_check}")
                if flag >= frame_check:
                    somnolencia_actual = True
            else:
                flag = 0

        tiempo_actual = time.time()

        if somnolencia_actual and not estado_anterior:
            estado_anterior = 1
            tiempo_inicio_somnolencia = tiempo_actual
            if nivel_alcanzado < 3:
                contador_episodios += 1
                nivel_actual = min(contador_episodios, 3)
                nivel_alcanzado = max(nivel_alcanzado, nivel_actual)
            else:
                nivel_actual = 3

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            print(f"[ALERTA] Somnolencia detectada. Nivel {nivel_actual}.")
            
            enviar_bluetooth_async(nivel_actual)
            # Activar zumbador inmediatamente
            activar_zumbador()



        elif somnolencia_actual and estado_anterior:
            if tiempo_actual - tiempo_inicio_somnolencia >= periodo_gracia and nivel_actual < 3:
                nivel_actual = 3
                nivel_alcanzado = 3
                print("[ALERTA] Se superó el periodo de gracia. Escalando a Nivel 3.")
                enviar_bluetooth_async(nivel_actual)

        elif not somnolencia_actual and estado_anterior:
            estado_anterior = 0
            if nivel_alcanzado < 3:
                nivel_actual = 0
            print("[INFO] Usuario aparentemente despierto nuevamente.")
            enviar_bluetooth_async(0)
        
        
        
        # ------------------------
        # 2) Validación de rostro cada 10 frames
        # ------------------------
        frame_counter += 1
        if frame_counter % 10 == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            for encoding in face_encodings:
                coincidencias = face_recognition.compare_faces(rostros_autorizados, encoding, tolerance=0.5)
                if True not in coincidencias:
                    print("[ALERTA] Persona NO autorizada detectada")
                    
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    #filename = f"intruso_frame_{timestamp}.jpg"
                    #cv2.imwrite(filename, frame)
                    #print(f"[Sistema] Foto completa guardada: {filename}")
                    
                    #enviar_foto_telegram(filename)

        

        


if _name_ == "_main_":
    #detectar_y_activar_zumbador_si_bluetooth_conectado()
    main()
