import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
   df = pd.read_csv(path, sep=';')
   return df

def preprocess_data(df):

    # Keep ONLY required features + target
    df = df[[
        "G1",
        "G2",
        "studytime",
        "absences",
        "failures",
        "famsup",
        "internet",
        "G3"
    ]]

    # Convert categorical (YES/NO → 1/0)
    df["famsup"] = df["famsup"].map({"yes": 1, "no": 0})
    df["internet"] = df["internet"].map({"yes": 1, "no": 0})

    # Ensure no missing values (safe fallback)
    df = df.dropna()

    return df
def create_features(df):
   x=df.drop("G3",axis=1)
   y=df["G3"]
   y_class=(y>=10).astype(int)
   return x,y,y_class
