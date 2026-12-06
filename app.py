
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Predicción de compra de vivienda",
    page_icon="🏠",
    layout="wide"
)

CARPETA = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model(
        os.path.join(CARPETA, "mejor_modelo.keras")
    )

@st.cache_resource
def cargar_preprocesador():
    return joblib.load(
        os.path.join(CARPETA, "preprocesador.joblib")
    )

@st.cache_data
def cargar_configuracion():
    with open(os.path.join(CARPETA, "configuracion.json"), "r") as f:
        return json.load(f)

modelo = cargar_modelo()
preprocesador = cargar_preprocesador()
config = cargar_configuracion()

st.title("🏠 Predicción de decisión de compra")
st.write(
    "Herramienta de apoyo para estimar la probabilidad de que "
    "un cliente decida comprar una vivienda."
)

st.info(
    "La predicción es una estimación estadística y no garantiza "
    "que el cliente realice la compra. Los resultados dependen "
    "de la calidad y disponibilidad de la información ingresada."
)

st.subheader("1. Características de la vivienda")

col1, col2 = st.columns(2)

with col1:
    property_size_sqft = st.number_input(
        "Superficie de la propiedad (pies cuadrados)",
        min_value=0.0, value=1000.0, step=50.0
    )
    price = st.number_input(
        "Precio de la propiedad (unidad monetaria del conjunto de datos)",
        min_value=0.0, value=100000.0, step=1000.0
    )
    constructed_year = st.number_input(
        "Año de construcción",
        min_value=1800, max_value=2100, value=2020, step=1
    )
    previous_owners = st.number_input(
        "Número de propietarios anteriores",
        min_value=0, value=0, step=1
    )
    rooms = st.number_input(
        "Número de habitaciones",
        min_value=0, value=3, step=1
    )
    bathrooms = st.number_input(
        "Número de baños",
        min_value=0, value=2, step=1
    )

with col2:
    property_type = st.selectbox(
        "Tipo de propiedad",
        ["Apartment", "Farmhouse", "Independent House",
         "Studio", "Townhouse", "Villa"]
    )
    furnishing_status = st.selectbox(
        "Estado del amueblado",
        ["Fully-Furnished", "Semi-Furnished", "Unfurnished"]
    )
    garage = st.selectbox("¿Tiene garaje?", [0, 1],
                          format_func=lambda x: "Sí" if x == 1 else "No")
    garden = st.selectbox("¿Tiene jardín?", [0, 1],
                          format_func=lambda x: "Sí" if x == 1 else "No")

st.subheader("2. Ubicación")

col3, col4 = st.columns(2)

with col3:
    country = st.selectbox(
        "País",
        ["Australia", "Brazil", "Canada", "China", "France",
         "Germany", "India", "Japan", "Singapore",
         "South Africa", "UAE", "UK", "USA"]
    )

with col4:
    city = st.selectbox(
        "Ciudad",
        ["Abu Dhabi", "Bangalore", "Beijing", "Berlin",
         "Birmingham", "Brisbane", "Cape Town", "Chennai",
         "Chicago", "Delhi", "Dubai", "Frankfurt", "Houston",
         "Hyderabad", "Johannesburg", "Kyoto", "Liverpool",
         "London", "Los Angeles", "Lyon", "Manchester",
         "Marseille", "Melbourne", "Montreal", "Mumbai",
         "Munich", "New York", "Osaka", "Paris", "Pune",
         "Rio de Janeiro", "San Francisco", "Shanghai",
         "Shenzhen", "Singapore", "Sydney", "São Paulo",
         "Tokyo", "Toronto", "Vancouver"]
    )

st.subheader("3. Información del cliente")

col5, col6 = st.columns(2)

with col5:
    customer_salary = st.number_input(
        "Salario del cliente (unidad monetaria del conjunto de datos)",
        min_value=0.0, value=5000.0, step=500.0
    )

with col6:
    monthly_expenses = st.number_input(
        "Gastos mensuales del cliente (misma unidad monetaria)",
        min_value=0.0, value=1000.0, step=100.0
    )

st.subheader("4. Características del entorno")

col7, col8 = st.columns(2)

with col7:
    neighbourhood_rating = st.number_input(
        "Calificación del vecindario",
        value=5.0, step=0.5
    )
    legal_cases_on_property = st.number_input(
        "Casos legales asociados a la propiedad",
        min_value=0, value=0, step=1
    )

with col8:
    connectivity_score = st.number_input(
        "Índice de conectividad",
        value=5.0, step=0.5
    )
    crime_cases_reported = st.number_input(
        "Casos delictivos reportados en el entorno",
        min_value=0, value=0, step=1
    )

st.caption(
    "Los valores iniciales son ejemplos para facilitar la demostración. "
    "Sustitúyelos por información real y verifica las escalas y unidades "
    "del conjunto de datos antes de utilizar la aplicación."
)

if st.button("Calcular probabilidad de compra", type="primary",
             use_container_width=True):

    datos_entrada = pd.DataFrame([{
        "country": country,
        "city": city,
        "property_type": property_type,
        "furnishing_status": furnishing_status,
        "garage": garage,
        "garden": garden,
        "property_size_sqft": property_size_sqft,
        "price": price,
        "constructed_year": constructed_year,
        "previous_owners": previous_owners,
        "rooms": rooms,
        "bathrooms": bathrooms,
        "customer_salary": customer_salary,
        "monthly_expenses": monthly_expenses,
        "neighbourhood_rating": neighbourhood_rating,
        "connectivity_score": connectivity_score,
        "legal_cases_on_property": legal_cases_on_property,
        "crime_cases_reported": crime_cases_reported
    }])

    # Mantener exactamente el orden utilizado durante el entrenamiento
    datos_entrada = datos_entrada[config["variables"]]

    try:
        datos_transformados = preprocesador.transform(datos_entrada)
        datos_transformados = np.asarray(
            datos_transformados, dtype=np.float32
        )

        if datos_transformados.shape[1] != modelo.input_shape[1]:
            raise ValueError(
                "El número de variables transformadas no coincide "
                "con las entradas esperadas por el modelo."
            )

        probabilidad = float(
            modelo.predict(datos_transformados, verbose=0)[0][0]
        )

        prediccion = int(probabilidad >= 0.50)

        st.divider()
        st.subheader("Resultado de la predicción")

        col9, col10 = st.columns(2)

        with col9:
            st.metric(
                "Probabilidad estimada de compra",
                f"{probabilidad:.2%}"
            )
            st.progress(probabilidad)

        with col10:
            if prediccion == 1:
                st.success("Predicción del modelo: Compra")
            else:
                st.warning("Predicción del modelo: No compra")

        st.caption(
            "Clasificación realizada con un umbral de 0.50. "
            "La probabilidad no debe interpretarse como una "
            "probabilidad calibrada sin una evaluación específica."
        )

    except Exception as error:
        st.error(f"No fue posible generar la predicción: {error}")

st.divider()
st.caption(
    "Modelo: RNA C_entorno | 78 entradas transformadas | "
    "Evaluación final registrada en Weights & Biases."
)
