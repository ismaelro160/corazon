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
  cp = st.number_input('Dolor de pecho (1=Angina típica, 2=Angina atípica, 3=No anginoso, 4=Asintomático):', min_value=1, max_value=4, value = 1, step = 1)
  thalach = st.number_input('Frecuencia cardiaca máxima:', min_value=60, max_value=220, value = 150, step = 1)
  exang = st.number_input('Angina inducida por el ejercicio (0=No, 1=Sí):', min_value=0, max_value=1, value = 0, step = 1)
  oldpeak = st.number_input('Depresión del segmento ST:')
  ca = st.number_input('Vasos principales coloreados (0 a 3):', min_value=0, max_value=3, value = 0, step = 1)

  user_input_data = {'age': age,
                     'sex': sex,
                     'cp': cp,
                     'thalach': thalach,
                     'exang': exang,
                     'oldpeak': oldpeak,
                     'ca': ca}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

corazon =  pd.read_csv('Corazon2.csv', encoding='latin-1')
X = corazon.drop(columns='num')
Y = corazon['num']

classifier = DecisionTreeClassifier(max_depth=5, criterion='entropy', min_samples_leaf=10, max_features=4, random_state=0)
classifier.fit(X, Y)

prediction = classifier.predict(df)

st.subheader('Predicción')
if prediction == 0:
  st.write('Sin enfermedad cardiaca')
elif prediction == 1:
  st.write('Con enfermedad cardiaca')
else:
  st.write('Sin predicción')
