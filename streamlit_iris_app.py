# streamlit_iris_app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = [iris.target_names[i] for i in iris.target]
    return df, iris

df, iris = load_data()

st.title("Iris Dataset Explorer & Classifier")
st.write("Classic Fisher iris dataset — explore, visualize and train a simple classifier.")

if st.checkbox("Show raw dataset"):
    st.dataframe(df)

st.sidebar.header("Plot settings")
feature_x = st.sidebar.selectbox("X-axis", iris.feature_names, index=0)
feature_y = st.sidebar.selectbox("Y-axis", iris.feature_names, index=1)

# Scatter plot
fig, ax = plt.subplots()
for species in df['species'].unique():
    subset = df[df['species'] == species]
    ax.scatter(subset[feature_x], subset[feature_y], label=species, s=40, alpha=0.7)
ax.set_xlabel(feature_x)
ax.set_ylabel(feature_y)
ax.legend()
st.pyplot(fig)

st.sidebar.header("Model training")
classifier_name = st.sidebar.selectbox("Classifier", ("Logistic Regression", "KNN", "Decision Tree"))
test_size_pct = st.sidebar.slider("Test set size (%)", 10, 50, 30)
test_size = test_size_pct / 100.0

if classifier_name == "KNN":
    n_neighbors = st.sidebar.slider("n_neighbors (K)", 1, 15, 5)
else:
    n_neighbors = None

# Prepare data (split first to avoid leakage)
X = iris.data
y = iris.target
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# Choose model
if classifier_name == "Logistic Regression":
    model = LogisticRegression(max_iter=200)
elif classifier_name == "KNN":
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
else:
    model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.subheader("Model results")
st.write(f"**Classifier:** {classifier_name}")
st.write(f"**Accuracy (test):** {acc:.3f}")
st.markdown("**Classification report:**")
st.text(classification_report(y_test, y_pred, target_names=iris.target_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig2, ax2 = plt.subplots()
cax = ax2.matshow(cm)
for (i, j), val in np.ndenumerate(cm):
    ax2.text(j, i, val, ha='center', va='center')
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
ax2.set_xticks(range(len(iris.target_names)))
ax2.set_yticks(range(len(iris.target_names)))
ax2.set_xticklabels(iris.target_names, rotation=45)
ax2.set_yticklabels(iris.target_names)
st.pyplot(fig2)

# Single-sample prediction
st.sidebar.header("Make a single prediction")
sl = st.sidebar.slider("sepal length (cm)", float(df[iris.feature_names[0]].min()), float(df[iris.feature_names[0]].max()), float(df[iris.feature_names[0]].mean()))
sw = st.sidebar.slider("sepal width (cm)", float(df[iris.feature_names[1]].min()), float(df[iris.feature_names[1]].max()), float(df[iris.feature_names[1]].mean()))
pl = st.sidebar.slider("petal length (cm)", float(df[iris.feature_names[2]].min()), float(df[iris.feature_names[2]].max()), float(df[iris.feature_names[2]].mean()))
pw = st.sidebar.slider("petal width (cm)", float(df[iris.feature_names[3]].min()), float(df[iris.feature_names[3]].max()), float(df[iris.feature_names[3]].mean()))

if st.sidebar.button("Predict"):
    sample = np.array([[sl, sw, pl, pw]])
    sample_scaled = scaler.transform(sample)
    pred = model.predict(sample_scaled)[0]
    st.sidebar.success(f"Predicted species: {iris.target_names[pred]}")
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample_scaled)[0]
        st.sidebar.write({iris.target_names[i]: float(probs[i]) for i in range(len(probs))})

# Download dataset
csv = df.to_csv(index=False).encode('utf-8')
st.download_button("Download dataset (CSV)", data=csv, file_name="iris.csv", mime="text/csv")
