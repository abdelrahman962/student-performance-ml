from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression

def train_models(x, y, y_class):

    # ---------------- REGRESSION ----------------
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    reg_model = LinearRegression()
    reg_model.fit(x_train, y_train)

    # ---------------- CLASSIFICATION ----------------
    x_train_c, x_test_c, y_train_c, y_test_c = train_test_split(
        x, y_class, test_size=0.2, random_state=42
    )

    clf_model = LogisticRegression(max_iter=1000)
    clf_model.fit(x_train_c, y_train_c)

    return reg_model, clf_model, (x_test, y_test), (x_test_c, y_test_c)