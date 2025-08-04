from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from Preprocessing.data_loader import load_and_preprocess_data

def train_model(data_path):
    X, y, scaler = load_and_preprocess_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

    model = RandomForestClassifier(random_state=2, n_estimators=100)
    model.fit(X_train, y_train)

    return model, scaler
