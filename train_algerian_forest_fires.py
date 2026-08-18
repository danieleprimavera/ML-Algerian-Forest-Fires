import warnings
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. Caricamento e Pulizia del Dataset
# ------------------------------------------------------------------------------
file_path = 'Algerian_forest_fires_dataset_UPDATE.csv'

with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

bejaia_rows = []
sidi_rows = []
current_region = 0 # 0: Bejaia, 1: Sidi-Bel Abbes

header = None

for line in lines:
    line_str = line.strip()
    if not line_str:
        continue
    if 'Bejaia Region' in line_str:
        current_region = 0
        continue
    if 'Sidi-Bel Abbes Region' in line_str:
        current_region = 1
        continue
    if line_str.startswith('day,'):
        if header is None:
            header = [col.strip() for col in line_str.split(',')]
        continue
    
    parts = [p.strip() for p in line_str.split(',')]
    if len(parts) >= 14:
        row_dict = dict(zip(header, parts[:14]))
        row_dict['Region'] = current_region
        if current_region == 0:
            bejaia_rows.append(row_dict)
        else:
            sidi_rows.append(row_dict)

df_bejaia = pd.DataFrame(bejaia_rows)
df_sidi = pd.DataFrame(sidi_rows)
df = pd.concat([df_bejaia, df_sidi], ignore_index=True)

# Normalizzazione della colonna target 'Classes'
df['Classes'] = df['Classes'].astype(str).str.strip().str.lower()
df['Classes'] = df['Classes'].apply(lambda x: 'fire' if 'fire' in x and 'not' not in x else 'not fire')

# Conversione dei dati numerici
numeric_cols = ['day', 'month', 'year', 'Temperature', 'RH', 'Ws', 'Rain', 'FFMC', 'DMC', 'DC', 'ISI', 'BUI', 'FWI']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna().reset_index(drop=True)

# Salvataggio Matrice di Correlazione per EDA
feature_cols_all = numeric_cols + ['Region']
corr = df[feature_cols_all].corr()
plt.figure(figsize=(10, 8))
plt.imshow(corr, cmap='coolwarm', interpolation='none')
plt.colorbar()
plt.xticks(range(len(feature_cols_all)), feature_cols_all, rotation=45, ha='right')
plt.yticks(range(len(feature_cols_all)), feature_cols_all)
plt.title('Matrice di Correlazione - Feature Algerian Forest Fires')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300)
plt.close()

# ------------------------------------------------------------------------------
# 2. Definizione del Flusso di Addestramento e Valutazione
# ------------------------------------------------------------------------------
def run_pipeline(feature_list, title_text):
    print("\n================================================================================")
    print(title_text)
    print("================================================================================")
    
    y = df['Classes'].map({'not fire': 0, 'fire': 1}).values
    X = df[feature_list].values

    # Split 75% training, 25% testing (stratificato)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    n_features = X_train_scaled.shape[1]

    print(f"\n Numero di training sample = {X_train_scaled.shape[0]}")
    print(f" Numero di feature = {n_features}")

    models = [
        LogisticRegression(class_weight='balanced', random_state=0),
        SVC(class_weight='balanced', random_state=0),
        RandomForestClassifier(class_weight='balanced', random_state=0),
        MLPClassifier(random_state=0)
    ]

    models_names = [
        'Logistic Regression',
        'SVM',
        'Random Forest',
        'MLP'
    ]

    models_hparameters = [
        {'penalty': ['l1', 'l2'], 'C': [1e-5, 5e-5, 1e-4, 5e-4, 1e-2, 0.1, 1, 10], 'solver': ['liblinear']},
        {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.01, 0.1], 'kernel': ['linear', 'rbf']},
        {'n_estimators': [50, 100, 150], 'max_depth': [3, 5, 7, None], 'min_samples_split': [2, 5]},
        {'hidden_layer_sizes': [n_features, math.floor(n_features/2), n_features*2],
         'alpha': [0.0001, 0.001, 0.01], 'learning_rate_init': [0.001, 0.01, 0.1], 'max_iter': [500]}
    ]

    trained_models = []
    validation_performance = []

    for model, model_name, hparameters in zip(models, models_names, models_hparameters):
        print(f"\n {model_name}")
        clf = GridSearchCV(estimator=model, param_grid=hparameters, scoring='balanced_accuracy', cv=5)
        clf.fit(X_train_scaled, y_train)
        trained_models.append((model_name, clf.best_estimator_))
        print(f"I valori migliori degli iper-parametri sono:  {clf.best_params_}")
        print(f"Accuracy:  {clf.best_score_:.4f}")
        validation_performance.append(clf.best_score_)

    print("\n..................................................................................")
    best_model_index = np.argmax(validation_performance)
    final_model = trained_models[best_model_index][1]
    print(f"Ho scelto come miglior modello :  {trained_models[best_model_index][0]}")
    print(f"\n I cui iper-parametri sono: {final_model.get_params()}")
    print("..................................................................................")

    final_model.fit(X_train_scaled, y_train)

    X_test_scaled = scaler.transform(X_test)
    y_pred = final_model.predict(X_test_scaled)

    print("\n/------------------------------------------------------------------------------ /")
    print("RISULTATI Finali del Testing")
    print("/------------------------------------------------------------------------------ /")

    print(f"\nNumero di testing samples = {X_test_scaled.shape[0]}")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Balanced Accuracy:  {balanced_accuracy_score(y_test, y_pred):.4f}")

    print("\nMatrice di Confusione:")
    print(confusion_matrix(y_test, y_pred))
    print("\nReport di Classificazione:")
    print(classification_report(y_test, y_pred, target_names=['not fire', 'fire']))


# ------------------------------------------------------------------------------
# 3. Esecuzione del Benchmark
# ------------------------------------------------------------------------------
# SCENARIO A: Tutte le feature comprese le componenti FWI
features_all = ['day', 'month', 'year', 'Temperature', 'RH', 'Ws', 'Rain', 'FFMC', 'DMC', 'DC', 'ISI', 'BUI', 'FWI', 'Region']
run_pipeline(features_all, "ALGERIAN FOREST FIRES - SCENARIO A: TUTTE LE FEATURE (Comprese FWI)")

# SCENARIO B: Solo variabili meteorologiche grezze (Senza FWI Feature Leakage)
features_weather = ['Temperature', 'RH', 'Ws', 'Rain', 'Region']
run_pipeline(features_weather, "ALGERIAN FOREST FIRES - SCENARIO B: SOLO DATI METEO GREZZI")
