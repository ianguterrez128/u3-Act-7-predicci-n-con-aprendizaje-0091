
# =====================================================
# EJEMPLO 1: Predicción del PUNTAJE EN UN EXAMEN
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
# realizado por ian gutierrez NC 0091
# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (30 estudiantes)
np.random.seed(42)

horas_estudio = np.random.uniform(1, 10, 30)

puntajes = 30 + 7 * horas_estudio + np.random.normal(0, 5, 30)
puntajes = np.clip(puntajes, 0, 100)

datos = pd.DataFrame({
    'Horas_estudio': horas_estudio,
    'Puntaje_examen': puntajes
})

print("PRIMEROS 5 DATOS:")
print(datos.head())

# 3. SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Horas_estudio']]
y = datos['Puntaje_examen']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print("\nERROR CUADRÁTICO MEDIO:", round(mse, 2))
print("R2:", round(r2, 3))

print(
    "FORMULA APRENDIDA: Puntaje =",
    round(modelo.intercept_, 2), "+",
    round(modelo.coef_[0], 2), "* Horas de estudio"
)

# 7. PREDECIR UN CASO NUEVO
nuevas_horas = np.array([[8]])
puntaje_predicho = modelo.predict(nuevas_horas)

print("\nPREDICCIÓN:")
print("Horas de estudio:", nuevas_horas[0][0])
print("Puntaje predicho:", round(puntaje_predicho[0], 2))

# 8. VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

sns.scatterplot(
    x=X_train['Horas_estudio'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

sns.scatterplot(
    x=X_test['Horas_estudio'],
    y=y_test,
    color='red',
    s=80,
    marker='X',
    label='Prueba'
)

x_linea = np.linspace(1, 10, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea,
    y_linea,
    color='green',
    linewidth=2,
    label='Línea del modelo'
)

plt.scatter(
    8,
    puntaje_predicho[0],
    color='orange',
    s=150,
    marker='*',
    label='Nueva predicción'
)

plt.title('Predicción del Puntaje en un Examen 0091')
plt.xlabel('Horas de estudio')
plt.ylabel('Puntaje en el examen')
plt.legend()
plt.tight_layout()
plt.show()
print("realizado por ian gutierrz NC 0091")