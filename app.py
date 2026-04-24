
# Importar librerías necesarias
import numpy as np
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Título
st.title("ODS 8: Trabajo decente y crecimiento económico")

# Texto introductorio
st.markdown("""
Este cuaderno se desarrolla con base en el Objetivo de Desarrollo Sostenible 8: 
Trabajo decente y crecimiento económico.

El ODS 8 busca promover el crecimiento económico sostenido, el empleo pleno y productivo,
y el trabajo decente para todas las personas.

En este análisis se estudia la relación entre las horas trabajadas por semana y el ingreso mensual.
La variable independiente será Horas_Trabajadas y la variable dependiente será Ingreso_Mensual.

El objetivo es construir un modelo de regresión lineal simple que permita predecir el ingreso mensual
de una persona a partir de sus horas trabajadas por semana.
""")

# Imagen opcional
# Asegúrate de que el archivo exista en la misma carpeta
# st.image("ODS 8.webp", caption="ODS 8: Trabajo decente y crecimiento económico.")

# Parámetros del usuario
st.sidebar.header("Parámetros")

horas_input = st.sidebar.slider(
    "Horas trabajadas por semana",
    min_value=30,
    max_value=60,
    value=40
)

# Cargar archivo CSV
df = pd.read_csv("datos_ods8.csv")

# Seleccionar variables
X = df[["Horas_Trabajadas"]]
y = df["Ingreso_Mensual"]

# Crear y entrenar modelo
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0
)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Predicción
prediccion = modelo.predict([[horas_input]])[0]

# Resultados
st.subheader("Predicción de ingreso mensual")

st.write(f"Horas trabajadas por semana: **{horas_input} horas**")
st.write(f"Ingreso mensual estimado: **${prediccion:,.2f}**")

if prediccion < 9000:
    st.warning("Nivel estimado: Ingreso bajo")
elif prediccion < 13000:
    st.info("Nivel estimado: Ingreso medio")
else:
    st.success("Nivel estimado: Ingreso alto")
