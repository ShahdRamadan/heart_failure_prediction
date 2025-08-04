import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import ADASYN

def load_and_preprocess_data(path):
    dataset = pd.read_csv(path)

    features = ['time', 'ejection_fraction', 'serum_creatinine', 'serum_sodium', 'age']
    X_raw = dataset[features]
    y = dataset['DEATH_EVENT']

    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), columns=features)

    resampler = ADASYN(sampling_strategy='auto', random_state=2)
    X_resampled, y_resampled = resampler.fit_resample(X_scaled, y)

    return X_resampled, y_resampled, scaler
