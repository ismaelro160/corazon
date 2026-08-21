import numpy as np
import streamlit as st
import pandas as pd
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier


st.write(''' # Predicción de enfermedad cardiaca ''')
st.image("corazon.png", caption="Los datos provienen de los estudios clínicos de la Clínica Cleveland.")

st.header('Datos de evaluación')

def user_input_features():
  # Entrada
  age = st.number_input('Edad:', min_value=20, max_value=100, value = 50, step = 1)
  sex = st.number_input('Sexo (0=Mujer, 1=Hombre):', min_value=0, max_value=1, value = 0, step = 1)
  cp = st.number_input('Tipo de dolor de pecho (1=Angina típica, 2=Angina atípica, 3=No anginoso, 4=Asintomático):', min_value=1, max_value=4, value = 1, step = 1)
  trestbps = st.number_input('Presión arterial en reposo (mm Hg):', min_value=80, max_value=220, value = 120, step = 1)
  chol = st.number_input('Colesterol sérico (mg/dl):', min_value=100, max_value=600, value = 200, step = 1)
  fbs = st.number_input('Glucosa en ayuno mayor a 120 mg/dl (0=No, 1=Sí):', min_value=0, max_value=1, value = 0, step = 1)
  restecg = st.number_input('Electrocardiograma en reposo (0=Normal, 1=Anomalía ST-T, 2=Hipertrofia):', min_value=0, max_value=2, value = 0, step = 1)
  thalach = st.number_input('Frecuencia cardiaca máxima:', min_value=60, max_value=220, value = 150, step = 1)
  exang = st.number_input('Angina inducida por el ejercicio (0=No, 1=Sí):', min_value=0, max_value=1, value = 0, step = 1)
  oldpeak = st.number_input('Depresión del segmento ST:')
  slope = st.number_input('Pendiente del segmento ST (1=Ascendente, 2=Plana, 3=Descendente):', min_value=1, max_value=3, value = 1, step = 1)
  ca = st.number_input('Vasos principales coloreados (0 a 3):', min_value=0, max_value=3, value = 0, step = 1)
  thal = st.number_input('Talasemia (3=Normal, 6=Defecto fijo, 7=Defecto reversible):', min_value=3, max_value=7, value = 3, step = 1)

  user_input_data = {'age': age,
                     'sex': sex,
                     'cp': cp,
                     'trestbps': trestbps,
                     'chol': chol,
                     'fbs': fbs,
                     'restecg': restecg,
                     'thalach': thalach,
                     'exang': exang,
                     'oldpeak': oldpeak,
                     'slope': slope,
                     'ca': ca,
                     'thal': thal}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

corazon =  pd.read_csv('Corazon2.csv', encoding='latin-1')
X = corazon.drop(columns='num')
Y = corazon['num']

classifier = DecisionTreeClassifier(max_depth=6, criterion='entropy', min_samples_leaf=5, max_features=5, random_state=0)
classifier.fit(X, Y)

prediction = classifier.predict(df)

st.subheader('Predicción')
if prediction == 0:
  st.write('Sin enfermedad cardiaca')
elif prediction == 1:
  st.write('Con enfermedad cardiaca')
else:
  st.write('Sin predicción')
