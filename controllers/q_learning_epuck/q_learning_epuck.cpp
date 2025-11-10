#include <webots/Robot.hpp>
#include <webots/Motor.hpp>
#include <webots/DistanceSensor.hpp>
#include <webots/Supervisor.hpp>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <iostream>

#define TIME_STEP 64
#define NUM_SENSORS 8
#define NUM_ACTIONS 3
#define NUM_STATES 4  // 0 = libre, 1 = cerca izquierda, 2 = cerca derecha, 3 = cerca ambos
#define META_DISTANCIA_UMBRAL 0.1  // metros

using namespace webots;
using namespace std;

// -------------------- VARIABLES DE Q-LEARNING --------------------
double Q[NUM_STATES][NUM_ACTIONS];
double alpha = 0.1;             // tasa de aprendizaje
double factorDescuento = 0.9;   // factor de descuento
double epsilon = 0.1;           // probabilidad de exploración

// -------------------- FUNCIONES AUXILIARES --------------------

// Determina el estado según los sensores infrarrojos
int obtenerEstado(double *sensorValues) {
  bool izquierda = (sensorValues[6] > 80.0 || sensorValues[1] > 80.0);
  bool derecha = (sensorValues[0] > 80.0 || sensorValues[7] > 80.0);

  if (izquierda && derecha)
    return 3;  // ambos lados cerca
  else if (izquierda)
    return 1;  // obstáculo a la izquierda
  else if (derecha)
    return 2;  // obstáculo a la derecha
  else
    return 0;  // libre
}

// Selecciona una acción usando política ε-greedy
int elegirAccion(int estado) {
  if (((double) rand() / RAND_MAX) < epsilon)
    return rand() % NUM_ACTIONS;  // Explorar
  else {
    int mejor = 0;
    for (int a = 1; a < NUM_ACTIONS; a++)
      if (Q[estado][a] > Q[estado][mejor])
        mejor = a;
    return mejor;  // Explotar
  }
}

// Ejecuta la acción en el robot
void ejecutarAccion(Motor *leftMotor, Motor *rightMotor, int accion) {
  double v = 3.0;
  switch (accion) {
    case 0: // Avanzar
      leftMotor->setVelocity(v);
      rightMotor->setVelocity(v);
      cout << "➡️  Acción: Avanzar (L=" << v << ", R=" << v << ")" << endl;
      break;
    case 1: // Girar izquierda
      leftMotor->setVelocity(0.0);
      rightMotor->setVelocity(v);
      cout << "↩️  Acción: Girar Izquierda (L=0.0, R=" << v << ")" << endl;
      break;
    case 2: // Girar derecha
      leftMotor->setVelocity(v);
      rightMotor->setVelocity(0.0);
      cout << "↪️  Acción: Girar Derecha (L=" << v << ", R=0.0)" << endl;
      break;
  }
}

// Calcula distancia entre dos posiciones 3D
double calcularDistancia(const double *posA, const double *posB) {
  double dx = posA[0] - posB[0];
  double dy = posA[1] - posB[1];
  double dz = posA[2] - posB[2];
  return sqrt(dx * dx + dy * dy + dz * dz);
}

// -------------------- MAIN --------------------
int main() {
  srand(time(NULL));
  Supervisor *robot = new Supervisor();

  // Motores
  Motor *leftMotor = robot->getMotor("left wheel motor");
  Motor *rightMotor = robot->getMotor("right wheel motor");
  leftMotor->setPosition(INFINITY);
  rightMotor->setPosition(INFINITY);
  leftMotor->setVelocity(0.0);
  rightMotor->setVelocity(0.0);

  // Sensores de distancia
  DistanceSensor *sensors[NUM_SENSORS];
  char sensorNames[NUM_SENSORS][5] = {
    "ps0","ps1","ps2","ps3","ps4","ps5","ps6","ps7"
  };
  for (int i = 0; i < NUM_SENSORS; i++) {
    sensors[i] = robot->getDistanceSensor(sensorNames[i]);
    sensors[i]->enable(TIME_STEP);
  }

  // Nodo de robot y meta
  Node *robotNode = robot->getSelf();
  Node *goalNode = robot->getFromDef("Goal");
  if (!goalNode) {
    cerr << "⚠️ No se encontró el nodo 'Goal' en el mundo." << endl;
  }

  // Inicializa Q-table
  for (int s = 0; s < NUM_STATES; s++)
    for (int a = 0; a < NUM_ACTIONS; a++)
      Q[s][a] = 0.0;

  cout << "🚀 Iniciando entrenamiento con Q-Learning..." << endl;

  int estado = 0, nuevoEstado, accion;
  double sensorValues[NUM_SENSORS];

  while (robot->step(TIME_STEP) != -1) {
    // Leer sensores
    for (int i = 0; i < NUM_SENSORS; i++)
      sensorValues[i] = sensors[i]->getValue();

    // Obtener estado y mostrarlo
    estado = obtenerEstado(sensorValues);
    switch (estado) {
      case 0: cout << "📡 Estado: Libre" << endl; break;
      case 1: cout << "🚧 Estado: Obstáculo a la IZQUIERDA" << endl; break;
      case 2: cout << "🚧 Estado: Obstáculo a la DERECHA" << endl; break;
      case 3: cout << "💥 Estado: Obstáculo en AMBOS lados (posible choque)" << endl; break;
    }

    // Elegir acción y ejecutarla
    accion = elegirAccion(estado);
    ejecutarAccion(leftMotor, rightMotor, accion);

    // Esperar siguiente paso
    robot->step(TIME_STEP);

    // Nueva lectura
    for (int i = 0; i < NUM_SENSORS; i++)
      sensorValues[i] = sensors[i]->getValue();
    nuevoEstado = obtenerEstado(sensorValues);

    // Recompensa base
    double recompensa = -0.1;

    if (nuevoEstado == 3) {
      recompensa = -5.0;
      cout << "⚠️  Penalización: choque detectado (-5)" << endl;
    }

    // Detección de meta
    if (goalNode) {
      const double *posRobot = robotNode->getPosition();
      const double *posMeta = goalNode->getPosition();
      double distancia = calcularDistancia(posRobot, posMeta);
      if (distancia < META_DISTANCIA_UMBRAL) {
        recompensa = 10.0;
        cout << "🎯 ¡El robot ha llegado a la META! (+10)" << endl;
        Field *translation = robotNode->getField("translation");
        const double reset[3] = {0.0, 0.0, -0.4};
        translation->setSFVec3f(reset);
      } else {
        cout << "📏 Distancia a la meta: " << distancia << " m" << endl;
      }
    }

    // Actualizar Q-Table
    double maxQ = Q[nuevoEstado][0];
    for (int a = 1; a < NUM_ACTIONS; a++)
      if (Q[nuevoEstado][a] > maxQ)
        maxQ = Q[nuevoEstado][a];

    Q[estado][accion] += alpha * (recompensa + factorDescuento * maxQ - Q[estado][accion]);

    cout << "🏁 Recompensa: " << recompensa << " | Q[" << estado << "][" << accion << "] = "
         << Q[estado][accion] << endl;
    cout << "-----------------------------------------" << endl;
  }

  delete robot;
  return 0;
}
