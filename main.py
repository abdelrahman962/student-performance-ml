from src.preprocess import load_data,preprocess_data,create_features
from src.train import train_models
from src.evaluate import evaluate_regression, evaluate_classification
import joblib


df=load_data(r'C:\Python_Projects\student-performance-ml\data\student-mat.csv')
df=preprocess_data(df)
x,y,y_class=create_features(df)
reg_model,clf_model,reg_data,clf_data=train_models(x,y,y_class)

mse=evaluate_regression(reg_model,reg_data[0],reg_data[1])
acc=evaluate_classification(clf_model,clf_data[0],clf_data[1])

print("Regression MSE:", mse)
print("Classification Accuracy:",acc )
joblib.dump(reg_model, "models/reg_model.pkl")
joblib.dump(clf_model, "models/clf_model.pkl")