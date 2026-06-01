from flask import Flask, render_template, request, redirect, url_for, session, Response
import cv2
import mediapipe as mp
import numpy as np
import time
import winsound
import threading

app = Flask(__name__)
app.secret_key = "sono_secret"

# =========================
# LOGIN
# =========================

USUARIO = "admin"
SENHA = "123"

# =========================
# CONTROLE SISTEMA
# =========================

software_ativo = True

# =========================
# MEDIAPIPE
# =========================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True
)

cap = cv2.VideoCapture(0)

# =========================
# PONTOS DOS OLHOS
# =========================

OLHO_ESQ = [33, 160, 158, 133, 153, 144]
OLHO_DIR = [362, 385, 387, 263, 373, 380]

# =========================
# CONFIGURAÇÕES
# =========================

EAR_THRESHOLD = 0.20

TEMPO_SONOLENTO = 1.0
TEMPO_DORMINDO = 2.5

inicio_fechado = None

estado = "ACORDADO"

contador_alertas = 0

alarme_continuo = False

historico_ear = []

# =========================
# CALCULAR EAR
# =========================

def calcular_ear(eye):

    A = np.linalg.norm(eye[1] - eye[5])

    B = np.linalg.norm(eye[2] - eye[4])

    C = np.linalg.norm(eye[0] - eye[3])

    return (A + B) / (2.0 * C)

# =========================
# ALARME CONTÍNUO
# =========================

def tocar_alarme_continuo():

    global alarme_continuo

    while alarme_continuo:

        winsound.Beep(2500, 1000)

# =========================
# LOGIN
# =========================

@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        usuario = request.form["usuario"]

        senha = request.form["senha"]

        if usuario == USUARIO and senha == SENHA:

            session["logado"] = True

            return redirect(url_for("home"))

    return render_template("login.html")

# =========================
# HOME
# =========================

@app.route("/home")
def home():

    if not session.get("logado"):

        return redirect(url_for("login"))

    return render_template("index.html")

# =========================
# BOTÃO LIGAR/DESLIGAR
# =========================

@app.route("/toggle")
def toggle():

    global software_ativo

    software_ativo = not software_ativo

    return "OK"

# =========================
# GERAR FRAMES
# =========================

def gerar_frames():

    global inicio_fechado
    global estado
    global contador_alertas
    global alarme_continuo
    global historico_ear
    global software_ativo

    while True:

        # =========================
        # SISTEMA DESLIGADO
        # =========================

        if not software_ativo:

            tela = np.zeros((480, 640, 3), dtype=np.uint8)

            cv2.putText(
                tela,
                "SOFTWARE DESLIGADO",
                (100, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            ret, buffer = cv2.imencode('.jpg', tela)

            frame = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame +
                b'\r\n'
            )

            continue

        sucesso, frame = cap.read()

        if not sucesso:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        resultados = face_mesh.process(rgb)

        if resultados.multi_face_landmarks:

            rosto = resultados.multi_face_landmarks[0]

            h, w, _ = frame.shape

            pontos_esq = []
            pontos_dir = []

            # =========================
            # OLHO ESQUERDO
            # =========================

            for p in OLHO_ESQ:

                lm = rosto.landmark[p]

                pontos_esq.append(
                    (int(lm.x * w), int(lm.y * h))
                )

            # =========================
            # OLHO DIREITO
            # =========================

            for p in OLHO_DIR:

                lm = rosto.landmark[p]

                pontos_dir.append(
                    (int(lm.x * w), int(lm.y * h))
                )

            ear_esq = calcular_ear(
                np.array(pontos_esq)
            )

            ear_dir = calcular_ear(
                np.array(pontos_dir)
            )

            ear = (ear_esq + ear_dir) / 2.0

            historico_ear.append(ear)

            # =========================
            # DETECÇÃO DE SONO
            # =========================

            if ear < EAR_THRESHOLD:

                if inicio_fechado is None:

                    inicio_fechado = time.time()

                tempo_fechado = time.time() - inicio_fechado

                # =========================
                # DORMINDO
                # =========================

                if tempo_fechado >= TEMPO_DORMINDO:

                    estado = "DORMINDO"

                    contador_alertas += 1

                    # PRIMEIROS BEEPS
                    if contador_alertas < 3:

                        winsound.Beep(2000, 700)

                    # ALARME CONTÍNUO
                    if contador_alertas >= 3:

                        if not alarme_continuo:

                            alarme_continuo = True

                            threading.Thread(
                                target=tocar_alarme_continuo,
                                daemon=True
                            ).start()

                # =========================
                # SONOLENTO
                # =========================

                elif tempo_fechado >= TEMPO_SONOLENTO:

                    estado = "SONOLENTO"

            else:

                estado = "ACORDADO"

                inicio_fechado = None

                contador_alertas = 0

                alarme_continuo = False

            # =========================
            # TEXTO
            # =========================

            cv2.putText(
                frame,
                f"Estado: {estado}",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # =========================
        # FRAME
        # =========================

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

# =========================
# VIDEO
# =========================

@app.route('/video')
def video():

    return Response(
        gerar_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================
# GRAFICO
# =========================

def gerar_grafico():

    global historico_ear

    while True:

        grafico = np.zeros(
            (300, 500, 3),
            dtype=np.uint8
        )

        if len(historico_ear) > 50:

            historico_ear = historico_ear[-50:]

        for i in range(1, len(historico_ear)):

            x1 = (i - 1) * 10

            y1 = 300 - int(historico_ear[i - 1] * 600)

            x2 = i * 10

            y2 = 300 - int(historico_ear[i] * 600)

            cv2.line(
                grafico,
                (x1, y1),
                (x2, y2),
                (0,255,0),
                2
            )

        ret, buffer = cv2.imencode('.jpg', grafico)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

# =========================
# ROTA GRAFICO
# =========================

@app.route('/grafico')
def grafico():

    return Response(
        gerar_grafico(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================
# MAIN
# =========================

if __name__ == "__main__":

    app.run(debug=True)