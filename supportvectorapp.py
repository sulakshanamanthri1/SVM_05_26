import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# --------------------------------
# PAGE CONFIG
# --------------------------------

st.set_page_config(
    page_title="Titanic SVM App",
    page_icon="🚢",
    layout="wide"
)

# --------------------------------
# TITLE
# --------------------------------

st.title("Support Vector Machine - Titanic Dataset")

st.write("Machine Learning Classification Project")

# --------------------------------
# LOAD DATA
# --------------------------------

df = pd.read_csv("data/titanic_cleaned.csv")

# --------------------------------
# SHOW DATA
# --------------------------------

st.subheader("Dataset")

st.dataframe(df.head())

# --------------------------------
# SHAPE
# --------------------------------

st.subheader("Dataset Shape")

st.write(df.shape)

# --------------------------------
# NULL VALUES
# --------------------------------

st.subheader("Missing Values")

st.write(df.isnull().sum())

# --------------------------------
# COUNTPLOT
# --------------------------------

st.subheader("Survival Count")

fig1, ax1 = plt.subplots()

sns.countplot(
    x='survived',
    data=df,
    ax=ax1
)

st.pyplot(fig1)

# --------------------------------
# HEATMAP
# --------------------------------

st.subheader("Correlation Heatmap")

fig2, ax2 = plt.subplots(figsize=(10,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax2
)

st.pyplot(fig2)

# --------------------------------
# FEATURES AND TARGET
# --------------------------------

X = df.drop('survived', axis=1)

y = df['survived']

# --------------------------------
# TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.header("SVM Settings")

kernel = st.sidebar.selectbox(
    "Select Kernel",
    ['linear', 'rbf', 'poly', 'sigmoid']
)

# --------------------------------
# MODEL
# --------------------------------

model = SVC(kernel=kernel)

model.fit(X_train, y_train)

# --------------------------------
# PREDICTION
# --------------------------------

y_pred = model.predict(X_test)

# --------------------------------
# ACCURACY
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Accuracy")

st.success(f"Accuracy: {accuracy:.2f}")

# --------------------------------
# CLASSIFICATION REPORT
# --------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred
)

st.text(report)

# --------------------------------
# CONFUSION MATRIX
# --------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig3, ax3 = plt.subplots(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax3
)

ax3.set_xlabel("Predicted")
ax3.set_ylabel("Actual")

st.pyplot(fig3)