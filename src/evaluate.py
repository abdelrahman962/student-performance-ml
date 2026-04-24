from sklearn.metrics import mean_squared_error, accuracy_score


def evaluate_regression(model,x_test,y_test):
  
    preds=model.predict(x_test)
    return mean_squared_error(y_test,preds)
    


def evaluate_classification(model,x_test,y_test):
    preds=model.predict(x_test)
    return accuracy_score(y_test,preds)