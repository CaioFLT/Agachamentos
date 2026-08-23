"""
Análise de exercício por webcam — Protótipo com CADASTRO, HISTÓRICO e RANKING
=============================================================================

O que faz:
  - Pede o nome do atleta no início.
  - Detecta o corpo, conta agachamentos e avalia profundidade (MediaPipe Pose).
  - Ao sair, grava a sessão em 'historico.csv' e mostra o ranking.
  - Durante o uso: tecla T mostra/esconde o ranking na tela.

Instalação (Windows / PowerShell):
    py -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install mediapipe opencv-python numpy

Execução:
    py analise_exercicio_ranking.py

  - O modelo (~3 MB) é baixado automaticamente na primeira execução.
  - Use um caminho SEM acento e fora do OneDrive (ex.: C:\dev\exercicio).
  - Fique de PERFIL para a câmera (melhor leitura do ângulo do joelho).
  - Teclas: T = ranking | R = zerar contagem | ESC ou Q = salvar e sair.

Sobre o ranking:
  - Ordenado por TOTAL de repetições (soma de todas as sessões da pessoa).
  - Empate desempata por melhor profundidade (menor ângulo atingido).
  - Nomes são agrupados exatamente como digitados; "Jose" e "José" contam
    como pessoas diferentes. O arquivo historico.csv abre direto no Excel.

Limites honestos: leitura 2D, sensível a ângulo de câmera, oclusão, roupa larga
e fundo bagunçado. É ferramenta de análise/contagem de movimento, não substitui
profissional de educação física.
"""

import os
import csv
import time
import urllib.request
from collections import defaultdict

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Configuração (ajuste à vontade)
# ---------------------------------------------------------------------------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_PATH = "pose_landmarker_lite.task"
CSV_PATH = "historico.csv"

LARGURA_CAPTURA = 1280
ALTURA_CAPTURA = 720

ANGULO_EM_PE = 160
ANGULO_AGACHADO = 90
PROFUNDIDADE_BOA = 90
VISIBILIDADE_MIN = 0.5

JANELA = "Analise de Exercicio - agachamento"

L = dict(
    ombro_e=11, ombro_d=12, cotovelo_e=13, cotovelo_d=14, punho_e=15, punho_d=16,
    quadril_e=23, quadril_d=24, joelho_e=25, joelho_d=26, tornozelo_e=27, tornozelo_d=28,
)

CONEXOES = [
    (L["ombro_e"], L["ombro_d"]),
    (L["ombro_e"], L["cotovelo_e"]), (L["cotovelo_e"], L["punho_e"]),
    (L["ombro_d"], L["cotovelo_d"]), (L["cotovelo_d"], L["punho_d"]),
    (L["ombro_e"], L["quadril_e"]), (L["ombro_d"], L["quadril_d"]),
    (L["quadril_e"], L["quadril_d"]),
    (L["quadril_e"], L["joelho_e"]), (L["joelho_e"], L["tornozelo_e"]),
    (L["quadril_d"], L["joelho_d"]), (L["joelho_d"], L["tornozelo_d"]),
]


# ---------------------------------------------------------------------------
# Persistência e ranking
# ---------------------------------------------------------------------------
def salvar_sessao(nome, reps, reps_boas, melhor_angulo):
    novo = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        if novo:
            w.writerow(["data_hora", "nome", "repeticoes", "reps_boas", "melhor_angulo"])
        w.writerow([
            time.strftime("%Y-%m-%d %H:%M"),
            nome, reps, reps_boas, f"{melhor_angulo:.0f}",
        ])


def calcular_ranking(nome_atual=None, reps_atual=0):
    dados = defaultdict(lambda: {"total": 0, "sessoes": 0, "melhor_sessao": 0, "melhor_ang": 180.0})
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="", encoding="utf-8") as fp:
            for linha in csv.DictReader(fp):
                d = dados[linha["nome"]]
                reps = int(linha["repeticoes"])
                d["total"] += reps
                d["sessoes"] += 1
                d["melhor_sessao"] = max(d["melhor_sessao"], reps)
                d["melhor_ang"] = min(d["melhor_ang"], float(linha["melhor_angulo"]))
    # Inclui a sessão corrente (ainda não salva) no ranking ao vivo
    if nome_atual and reps_atual > 0:
        d = dados[nome_atual]
        d["total"] += reps_atual
        d["melhor_sessao"] = max(d["melhor_sessao"], reps_atual)
    rank = [(n, v["total"], v["sessoes"], v["melhor_sessao"], v["melhor_ang"])
            for n, v in dados.items()]
    rank.sort(key=lambda x: (-x[1], x[4]))
    return rank


def imprimir_ranking_terminal():
    rank = calcular_ranking()
    print("\n" + "=" * 52)
    print("RANKING (total de agachamentos)")
    print("=" * 52)
    if not rank:
        print("Sem dados ainda.")
        return
    print(f"{'#':<3}{'Atleta':<18}{'Total':>6}{'Sess':>6}{'Melhor':>8}{'Prof':>6}")
    for i, (n, tot, ses, best, ang) in enumerate(rank, 1):
        print(f"{i:<3}{n:<18}{tot:>6}{ses:>6}{best:>8}{ang:>6.0f}")
    print("=" * 52 + "\n")


# ---------------------------------------------------------------------------
# Geometria e desenho
# ---------------------------------------------------------------------------
def baixar_modelo():
    if not os.path.exists(MODEL_PATH):
        print("Baixando modelo (~3 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Modelo pronto.")


def calcular_angulo(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def visibilidade_lado(lms, indices):
    return np.mean([lms[i].visibility for i in indices])


def ponto_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def desenhar(frame, lms, w, h, idx_destaque, escala):
    esp = max(1, int(2 * escala))
    raio = max(2, int(4 * escala))
    for a, b in CONEXOES:
        cv2.line(frame, ponto_px(lms[a], w, h), ponto_px(lms[b], w, h), (200, 200, 200), esp)
    for i, lm in enumerate(lms):
        cor = (0, 255, 0) if i in idx_destaque else (255, 150, 0)
        cv2.circle(frame, ponto_px(lm, w, h), raio, cor, -1)


def painel(frame, nome, contagem, angulo, estado, lado, feedback, escala):
    f = escala
    cv2.rectangle(frame, (0, 0), (int(360 * f), int(160 * f)), (0, 0, 0), -1)
    cv2.putText(frame, f"Atleta: {nome}", (int(12 * f), int(28 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * f, (0, 200, 255), max(1, int(2 * f)))
    cv2.putText(frame, f"Agachamentos: {contagem}", (int(12 * f), int(58 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * f, (0, 255, 0), max(1, int(2 * f)))
    cv2.putText(frame, f"Angulo joelho: {angulo:.0f}", (int(12 * f), int(88 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * f, (255, 255, 255), max(1, int(1.5 * f)))
    cv2.putText(frame, f"Estado: {estado}  Lado: {lado}", (int(12 * f), int(113 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55 * f, (255, 255, 255), max(1, int(1.5 * f)))
    if feedback:
        cor = (0, 255, 0) if "boa" in feedback.lower() else (0, 165, 255)
        cv2.putText(frame, feedback, (int(12 * f), int(142 * f)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * f, cor, max(1, int(2 * f)))
    # Rodapé com as teclas
    cv2.putText(frame, "T ranking | R zerar | ESC sair",
                (int(12 * f), frame.shape[0] - int(15 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * f, (180, 180, 180), max(1, int(1 * f)))


def overlay_ranking(frame, escala, nome_atual, reps_atual):
    f = escala
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = int(w * 0.18), int(h * 0.12), int(w * 0.82), int(h * 0.88)
    # Fundo semitransparente
    sub = frame.copy()
    cv2.rectangle(sub, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(sub, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "RANKING - agachamentos", (x1 + int(20 * f), y1 + int(40 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * f, (0, 200, 255), max(1, int(2 * f)))

    rank = calcular_ranking(nome_atual, reps_atual)
    y = y1 + int(85 * f)
    if not rank:
        cv2.putText(frame, "Sem dados ainda.", (x1 + int(20 * f), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * f, (255, 255, 255), max(1, int(2 * f)))
    for i, (n, tot, ses, best, ang) in enumerate(rank[:10], 1):
        marca = "  (voce)" if n == nome_atual else ""
        cor = (0, 255, 0) if n == nome_atual else (255, 255, 255)
        cv2.putText(frame, f"{i}. {n} - {tot} reps{marca}", (x1 + int(20 * f), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * f, cor, max(1, int(2 * f)))
        y += int(42 * f)

    cv2.putText(frame, "Tecla T para voltar", (x1 + int(20 * f), y2 - int(20 * f)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * f, (180, 180, 180), max(1, int(1 * f)))


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    nome = input("Nome do atleta: ").strip() or "Anonimo"

    baixar_modelo()

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA_CAPTURA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA_CAPTURA)
    if not cap.isOpened():
        print("Erro: não consegui abrir a webcam (índice 0).\n"
              "Tente trocar VideoCapture(0) por (1) ou (2).")
        return

    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(JANELA, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    contagem = 0
    reps_boas = 0
    estado = "EM PE"
    descendo = False
    min_angulo_rep = 180.0
    min_angulo_sessao = 180.0
    feedback = ""
    mostrar_rank = False
    ultimo_ts = -1
    inicio = time.time()

    print(f"Rodando para '{nome}'. ESC/Q sai e salva. T ranking. R zera.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        escala = max(1.0, h / 480.0)

        ts = int((time.time() - inicio) * 1000)
        if ts <= ultimo_ts:
            ts = ultimo_ts + 1
        ultimo_ts = ts

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        resultado = landmarker.detect_for_video(mp_image, ts)

        angulo = 180.0
        lado = "-"
        if resultado.pose_landmarks:
            lms = resultado.pose_landmarks[0]
            dir_idx = [L["quadril_d"], L["joelho_d"], L["tornozelo_d"]]
            esq_idx = [L["quadril_e"], L["joelho_e"], L["tornozelo_e"]]
            if visibilidade_lado(lms, dir_idx) >= visibilidade_lado(lms, esq_idx):
                quadril, joelho, tornozelo = dir_idx
                lado = "DIR"
            else:
                quadril, joelho, tornozelo = esq_idx
                lado = "ESQ"

            confiavel = all(lms[i].visibility >= VISIBILIDADE_MIN
                            for i in (quadril, joelho, tornozelo))
            desenhar(frame, lms, w, h, {quadril, joelho, tornozelo}, escala)

            if confiavel:
                angulo = calcular_angulo(
                    (lms[quadril].x, lms[quadril].y),
                    (lms[joelho].x, lms[joelho].y),
                    (lms[tornozelo].x, lms[tornozelo].y),
                )
                if angulo < ANGULO_AGACHADO:
                    descendo = True
                    estado = "AGACHADO"
                    min_angulo_rep = min(min_angulo_rep, angulo)
                    min_angulo_sessao = min(min_angulo_sessao, angulo)
                elif angulo > ANGULO_EM_PE:
                    if descendo:
                        contagem += 1
                        if min_angulo_rep <= PROFUNDIDADE_BOA:
                            feedback = "Boa profundidade"
                            reps_boas += 1
                        else:
                            feedback = "Desca mais"
                        min_angulo_rep = 180.0
                        descendo = False
                    estado = "EM PE"
                else:
                    estado = "AGACHANDO" if descendo else "SUBINDO"
            else:
                estado = "PONTOS POUCO VISIVEIS"
        else:
            estado = "SEM PESSOA"

        painel(frame, nome, contagem, angulo, estado, lado, feedback, escala)
        if mostrar_rank:
            overlay_ranking(frame, escala, nome, contagem)
        cv2.imshow(JANELA, frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (27, ord("q")):
            break
        if tecla == ord("r"):
            contagem = 0
            reps_boas = 0
            descendo = False
            min_angulo_rep = 180.0
            min_angulo_sessao = 180.0
            feedback = ""
        if tecla == ord("t"):
            mostrar_rank = not mostrar_rank

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

    # Salva a sessão (só se houve repetições) e mostra o ranking
    if contagem > 0:
        salvar_sessao(nome, contagem, reps_boas, min_angulo_sessao)
        print(f"Sessao salva: {nome} - {contagem} reps ({reps_boas} com boa profundidade).")
    else:
        print("Nenhuma repeticao registrada; sessao nao salva.")
    imprimir_ranking_terminal()


if __name__ == "__main__":
    main()