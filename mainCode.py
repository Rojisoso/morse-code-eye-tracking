# ...existing code...
import cv2  # Biblioteca para procesamiento de imágenes y video
import mediapipe as mp  # Framework de Google para visión por computadora
import numpy as np  # Biblioteca para cálculos numéricos
import time  # Para gestionar el tiempo y calcular duraciones
from collections import deque

# Índices de puntos clave de cada ojo (referencia MediaPipe)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Configuración para decodificación Morse por parpadeos
START_SEQUENCE_BLINKS = 3          # cantidad de parpadeos para entrar en modo Morse
START_SEQUENCE_WINDOW = 3.0        # segundos para que esos 3 parpadeos ocurran
MAX_DIGITS = 5                     # sólo se admiten 5 números
SYMBOLS_PER_DIGIT = 5              # cada número Morse tiene 5 símbolos
DOT_DASH_THRESHOLD = 0.25          # segundos: <=> punto, >= => raya (ajustable)

# Tabla Morse para dígitos (5 símbolos cada uno)
MORSE_TO_DIGIT = {
    '-----': '0',
    '.----': '1',
    '..---': '2',
    '...--': '3',
    '....-': '4',
    '.....': '5',
    '-....': '6',
    '--...': '7',
    '---..': '8',
    '----.': '9',
}

# Mapa inverso para mostrar en la UI: dígito -> secuencia Morse
DIGIT_TO_MORSE = {v: k for k, v in MORSE_TO_DIGIT.items()}

def get_eye_aspect_ratio(landmarks, eye_points):
    """
    Calcula el Eye Aspect Ratio (EAR) usando 6 puntos del ojo.
    landmarks: lista de landmarks (cada uno con .x y .y normalizados)
    eye_points: índices de los 6 puntos del ojo
    Retorna EAR (float).
    """
    # Extraer coordenadas normalizadas (x, y) de los 6 puntos
    pts = [(landmarks[i].x, landmarks[i].y) for i in eye_points]

    # Calcular distancias verticales y horizontal
    vertical_1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    vertical_2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    horizontal = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

def main():
    mp_face_mesh = mp.solutions.face_mesh
    # Configurar FaceMesh con manejo automático de recursos
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        cap = cv2.VideoCapture(0)  # Captura desde cámara por defecto
        if not cap.isOpened():
            print("No se pudo abrir la cámara.")
            return

        blink_count = 0
        start_time = time.time()
        EAR_THRESHOLD = 0.20  # Umbral típico para detectar ojos cerrados (ajustable)

        # Estado para detectar transiciones ojo abierto/cerrado sin sleep (no bloquear loop)
        eye_closed_prev = False
        blink_start_time = None

        # Estado para secuencia de inicio (3 parpadeos)
        start_blink_times = deque()

        # Estado del modo Morse
        morse_mode = False
        morse_digits = ''              # dígitos decodificados hasta ahora (string)
        current_digit_symbols = ''     # símbolos '.' / '-' para el dígito en curso
        digits_received = 0
        last_number = ''               # número completo detectado y mostrado permanentemente
        # Mensajes transitorios para mostrar en pantalla (errores / instrucciones)
        last_message = ''
        last_message_time = 0.0
        MESSAGE_DISPLAY_TIME = 2.0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convertir BGR->RGB para MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Dibujar todos los landmarks (opcional: ajustar tamaño/color)
                    h, w = frame.shape[:2]
                    for lm in face_landmarks.landmark:
                        x = int(lm.x * w)
                        y = int(lm.y * h)
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                    # Calcular EAR para ambos ojos
                    try:
                        left_ear = get_eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE)
                        right_ear = get_eye_aspect_ratio(face_landmarks.landmark, RIGHT_EYE)
                    except Exception:
                        left_ear = right_ear = 0.0

                    avg_ear = (left_ear + right_ear) / 2.0

                    # Detectar transiciones: ojo cerrado/abierto para medir duración de parpadeo
                    current_eye_closed = avg_ear < EAR_THRESHOLD
                    now = time.monotonic()

                    # inicio del parpadeo
                    if current_eye_closed and not eye_closed_prev:
                        blink_start_time = now

                    # fin del parpadeo -> registrar evento
                    if (not current_eye_closed) and eye_closed_prev and blink_start_time is not None:
                        duration = now - blink_start_time
                        blink_count += 1
                        print(f"Parpadeo detectado (duración={duration:.3f}s), total: {blink_count}")

                        # --- manejo de secuencia de inicio (3 parpadeos) ---
                        # Registrar timestamp y limpiar antiguos
                        start_blink_times.append(now)
                        # eliminar timestamps fuera de ventana
                        while start_blink_times and (now - start_blink_times[0] > START_SEQUENCE_WINDOW):
                            start_blink_times.popleft()

                        if (not morse_mode) and len(start_blink_times) >= START_SEQUENCE_BLINKS:
                            # entrar en modo Morse
                            morse_mode = True
                            morse_digits = ''
                            current_digit_symbols = ''
                            digits_received = 0
                            print("Modo Morse ACTIVADO. Empieza a enviar símbolos (punto/raya) por parpadeo.")

                        # --- si estamos en modo Morse, interpretar duración como punto/raya ---
                        if morse_mode:
                            # Clasificar punto o raya
                            if duration < DOT_DASH_THRESHOLD:
                                current_digit_symbols += '.'
                            else:
                                current_digit_symbols += '-'

                            # Si llegamos a SYMBOLS_PER_DIGIT, decodificar
                            if len(current_digit_symbols) >= SYMBOLS_PER_DIGIT:
                                seq = current_digit_symbols[:SYMBOLS_PER_DIGIT]
                                # Si la secuencia es válida, decodificar; si no, pedir reintento
                                if seq in MORSE_TO_DIGIT:
                                    digit = MORSE_TO_DIGIT[seq]
                                    morse_digits += digit
                                    digits_received += 1
                                    print(f"Dígito decodificado: {digit} (secuencia {seq}) | Total dígitos: {digits_received}/{MAX_DIGITS}")
                                    # reset para próximo dígito: conservar exceso solo si hubiera (no suele ocurrir)
                                    current_digit_symbols = current_digit_symbols[SYMBOLS_PER_DIGIT:]

                                    # Si completamos todos los dígitos permitidos, salir del modo morse
                                    if digits_received >= MAX_DIGITS:
                                        morse_mode = False
                                        # guardar número final para mostrar permanentemente
                                        last_number = morse_digits
                                        print(f"Número completo recibido: {morse_digits}")
                                        # limpiar buffer para permitir nueva entrada si el usuario reinicia
                                        morse_digits = ''
                                        current_digit_symbols = ''
                                        digits_received = 0
                                else:
                                    # secuencia inválida: no añadir '?' sino pedir reintento del dígito
                                    print(f"Secuencia inválida recibida: {seq} -> reintente este dígito")
                                    last_message = f"Secuencia inválida: {seq}. Reintente."
                                    last_message_time = now
                                    # limpiar símbolos del dígito para volver a recibirlo
                                    current_digit_symbols = ''

                        # reset blink_start_time
                        blink_start_time = None

                    # actualizar estado prev
                    eye_closed_prev = current_eye_closed

            # Mostrar estado y resultados en pantalla
            status_y = frame.shape[0] - 20
            # Mostrar contador de parpadeos arriba
            cv2.putText(frame, f"Parpadeos: {blink_count}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

            # Mostrar modo y decodificación en la parte inferior
            if morse_mode:
                mode_text = f"MODO MORSE - Digitos: {morse_digits}  Simbolos actual: {current_digit_symbols} ({digits_received}/{MAX_DIGITS})"
            else:
                mode_text = f"Normal. Para entrar en modo Morse: realice {START_SEQUENCE_BLINKS} parpadeos rapidos ({START_SEQUENCE_WINDOW}s)."

            # Escribir el texto en la parte inferior
            cv2.putText(frame, mode_text, (10, status_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

            # --- Dibujar leyenda Morse en la esquina superior derecha ---
            try:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                margin = 10
                line_height = 18
                h, w = frame.shape[:2]
                y_top = 30

                # Dibujar título
                title = "Morse (0-9)"
                (tw, th), _ = cv2.getTextSize(title, font, font_scale, thickness)
                cv2.putText(frame, title, (w - margin - tw, y_top - 6), font, font_scale, (200, 200, 200), thickness, cv2.LINE_AA)

                # Dibujar cada línea con alineación a la derecha
                for i in range(10):
                    digit = str(i)
                    morse = DIGIT_TO_MORSE.get(digit, '')
                    text = f"{digit}: {morse}"
                    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                    x = w - margin - text_w
                    y = y_top + i * line_height
                    cv2.putText(frame, text, (x, y), font, font_scale, (220, 220, 220), thickness, cv2.LINE_AA)
            except Exception:
                # No bloquear la ejecución si falla el dibujo de la leyenda
                pass

            # Mostrar número final detectado permanentemente (si existe) abajo a la derecha
            if last_number:
                try:
                    font_big = cv2.FONT_HERSHEY_SIMPLEX
                    scale = 1.2
                    thick = 3
                    color = (0, 0, 255)  # rojo
                    margin_right = 20
                    (tw, th), _ = cv2.getTextSize(last_number, font_big, scale, thick)
                    x_big = frame.shape[1] - margin_right - tw
                    y_big = frame.shape[0] - 20
                    cv2.putText(frame, last_number, (x_big, y_big), font_big, scale, color, thick, cv2.LINE_AA)
                except Exception:
                    pass

            # Calcular parpadeos por minuto cada 60s
            elapsed_time = time.time() - start_time
            if elapsed_time >= 60.0:
                print(f"Parpadeos por minuto: {blink_count}")
                blink_count = 0
                start_time = time.time()

            cv2.imshow("Eye Blink Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
# ...existing code...