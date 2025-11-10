

from controller import Supervisor
import numpy as np
import random
import math
import os

# =========================
# PARÁMETROS DE APRENDIZAJE
# =========================
ALPHA = 0.1       # tasa de aprendizaje
GAMMA = 0.9       # factor de descuento
EPSILON = 0.1     # exploración aleatoria
TIME_STEP = 64
VEL_MAX = 6.28

# =========================
# INICIALIZACIÓN DEL ROBOT
# =========================
robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

# Motores
left_motor = robot.getDevice('left wheel motor')
right_motor = robot.getDevice('right wheel motor')
left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# Sensores infrarrojos (solo los más útiles)
sensor_names = ['ps0', 'ps1', 'ps2', 'ps5', 'ps6', 'ps7']
sensors = [robot.getDevice(name) for name in sensor_names]
for s in sensors:
    s.enable(timestep)

# Nodo de la meta (debe tener DEF "GOAL" en el mundo)
goal_node = robot.getFromDef("GOAL")

# =========================
# DEFINICIÓN DE ESTADOS Y ACCIONES
# =========================
ACCION_AVANZAR = 0
ACCION_GIRAR_IZQ = 1
ACCION_GIRAR_DER = 2
ACCIONES = [ACCION_AVANZAR, ACCION_GIRAR_IZQ, ACCION_GIRAR_DER]

# Estados: (obstáculo izquierda, frente, derecha)
estados_posibles = [(i, j, k) for i in [0, 1] for j in [0, 1] for k in [0, 1]]
Q = {estado: np.zeros(len(ACCIONES)) for estado in estados_posibles}

# =========================
# FUNCIONES AUXILIARES
# =========================

def obtener_estado():
    """Discretiza la lectura de sensores IR para formar el estado."""
    valores = [s.getValue() for s in sensors]
    izquierda = valores[5] + valores[4]  # ps7, ps6
    frente = valores[0] + valores[1]     # ps0, ps1
    derecha = valores[2] + valores[3]    # ps2, ps5
    umbral = 80.0
    estado = (
        int(izquierda > umbral),
        int(frente > umbral),
        int(derecha > umbral)
    )
    return estado

def realizar_accion(accion):
    """Ejecuta una acción física en el robot."""
    if accion == ACCION_AVANZAR:
        left_motor.setVelocity(VEL_MAX)
        right_motor.setVelocity(VEL_MAX)
    elif accion == ACCION_GIRAR_IZQ:
        left_motor.setVelocity(-VEL_MAX / 2)
        right_motor.setVelocity(VEL_MAX / 2)
    elif accion == ACCION_GIRAR_DER:
        left_motor.setVelocity(VEL_MAX / 2)
        right_motor.setVelocity(-VEL_MAX / 2)

def obtener_recompensa(estado_actual):
    """Calcula la recompensa según el estado."""
    # Penaliza colisiones
    if estado_actual[1] == 1:  # obstáculo al frente
        return -10

    # Recompensa positiva si avanza libremente
    return +1

def distancia_meta():
    """Calcula la distancia actual del robot a la meta."""
    robot_pos = np.array(robot.getSelf().getPosition())
    goal_pos = np.array(goal_node.getPosition())
    return np.linalg.norm(robot_pos - goal_pos)

# =========================
# ENTRENAMIENTO Q-LEARNING
# =========================
iteracion = 0
distancia_anterior = distancia_meta()

while robot.step(timestep) != -1:
    print("Iniciado")
    iteracion += 1
    estado_actual = obtener_estado()

    # Seleccionar acción (ε-greedy)
    if random.uniform(0, 1) < EPSILON:
        accion = random.choice(ACCIONES)
    else:
        accion = np.argmax(Q[estado_actual])

    realizar_accion(accion)
    robot.step(timestep)

    # Nuevo estado y recompensa
    nuevo_estado = obtener_estado()
    distancia_actual = distancia_meta()

    # Recompensa adicional si se acerca a la meta
    recompensa = obtener_recompensa(nuevo_estado)
    if distancia_actual < 0.05:
        recompensa += 10  # llegó a la meta
    elif distancia_actual < distancia_anterior:
        recompensa += 2   # se acerca
    else:
        recompensa -= 1   # se aleja

    # Actualización de Q-Learning
    Q[estado_actual][accion] += ALPHA * (
        recompensa + GAMMA * np.max(Q[nuevo_estado]) - Q[estado_actual][accion]
    )

    # Actualizar distancia
    distancia_anterior = distancia_actual

    # Mostrar progreso cada 100 iteraciones
    if iteracion % 100 == 0:
        print(f"Iteración {iteracion} | Recompensa: {recompensa:.2f} | Estado: {estado_actual}")

# =========================
# GUARDAR TABLA Q
# =========================
os.makedirs("data", exist_ok=True)
np.save("data/q_table.npy", Q)
print("✅ Entrenamiento terminado. Q-table guardada en data/q_table.npy.")