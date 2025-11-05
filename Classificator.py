import csv
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from csv_stats import read_csv, to_floats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def dataframe_to_floats(df):
    df_float = df.copy()

    for column in df_float.columns:
        df_float[column] = pd.to_numeric(df_float[column], errors='coerce')

    return df_float

def one_hot_encode(df, column_names):

    df_encoded = df.copy()

    for name in column_names:
        categorical_column=[name]

        encoder = OneHotEncoder(sparse_output=False)

        one_hot_encoded = encoder.fit_transform(df_encoded[categorical_column])
        one_hot_encoded_df = pd.DataFrame(one_hot_encoded, columns=encoder.get_feature_names_out(categorical_column))
        df_encoded = pd.concat([df_encoded, one_hot_encoded_df], axis=1)
        df_encoded = df_encoded.drop(categorical_column, axis=1)

    return df_encoded


def analyze_column_with_boxplot(df, column_name):
    """
    Kompletná analýza stĺpca s boxplotom
    """
    # Štatistiky
    print(f"📊 ANALÝZA STĹPCA: {column_name}")
    print("=" * 40)
    print(f"Počet hodnôt: {len(df[column_name])}")
    print(f"Chýbajúce hodnoty: {df[column_name].isnull().sum()}")
    print(f"Medián: {df[column_name].median():.2f}")
    print(f"Priemer: {df[column_name].mean():.2f}")
    print(f"Štandardná odchýlka: {df[column_name].std():.2f}")
    print(f"Min: {df[column_name].min()}")
    print(f"Max: {df[column_name].max()}")

    # Boxplot
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    sns.boxplot(y=df[column_name])
    plt.title(f'Boxplot - {column_name}')

    plt.subplot(1, 2, 2)
    sns.histplot(df[column_name], kde=True)
    plt.title(f'Histogram - {column_name}')

    plt.tight_layout()
    plt.show()

    # Outlier analýza
    Q1 = df[column_name].quantile(0.25)
    Q3 = df[column_name].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[column_name] < lower_bound) | (df[column_name] > upper_bound)]
    print(f"Počet outlierov: {len(outliers)}")
    print(f"Hranice outlierov: [{lower_bound:.2f}, {upper_bound:.2f}]")


def remove_outliers_iqr(df, columns):
    """
    Odstráni outliery pomocou IQR metódy pre vybrané stĺpce
    """
    df_clean = df.copy()

    for column in columns:
        Q1 = df_clean[column].quantile(0.25)
        Q3 = df_clean[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Odstráni outliery z dataframeu
        before = len(df_clean)
        df_clean = df_clean[(df_clean[column] >= lower_bound) & (df_clean[column] <= upper_bound)]
        after = len(df_clean)

        print(f"{column}: Odstránených {before - after} outlierov")

    return df_clean

if __name__ == "__main__":
    raw_data = read_csv('zadanie1-data.csv')
    df=pd.DataFrame(raw_data)

    # Remove euribor3m column because 50% of values are missing
    #Remove previous column because 10k of 0.0 values
    df = df.drop('euribor3m', axis=1)
    df = df.drop('previous', axis=1)
    df = df.drop('duration', axis=1)

    #One hot encode for categorical columns
    df = one_hot_encode(df,['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'day_of_week','poutcome','subscribed'])
    #all object columns to float
    df = dataframe_to_floats(df)
    #remove rows with missing values
    df_clean = df.dropna()
    #remove outliers
    df_clean = remove_outliers_iqr(df_clean,['campaign','cons.conf.idx','age'])
    #print(df_clean)

    ########### Classification, Logic Regression ###########

    X = df_clean.drop('subscribed_yes', axis=1)
    X = X.drop('subscribed_no', axis=1)
    Y = df_clean['subscribed_yes']

    # Split the data into training and testing sets
    random_state = 42
    test_sizes = [0.20, 0.25, 0.30, 0.40, 0.45]

    results = []
    models_meta = []

    for i, test_size in enumerate(test_sizes, start=1):
        try:
            # single train / test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, Y, test_size=test_size, stratify=Y, random_state=random_state + i
            )

            # Fit iba pre trénovacie dáta, nech sa z nich škálujú testovacie
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            # Trénovanie Logistic Regression modelu
            model = LogisticRegression(max_iter=1000, solver='liblinear', random_state=random_state + i)
            model.fit(X_train_s, y_train)

            # Vyhodnotenie
            train_acc = accuracy_score(y_train, model.predict(X_train_s))
            test_acc = accuracy_score(y_test, model.predict(X_test_s))

            results.append({
                'experiment': i,
                'test_size': test_size,
                'train_acc': round(train_acc, 4),
                'test_acc': round(test_acc, 4),
                'error': None
            })

            models_meta.append({
                'experiment': i,
                'model': model,
                'scaler': scaler,
                'X_train_s': X_train_s,
                'X_test_s': X_test_s,
                'y_train': y_train,
                'y_test': y_test
            })

        except Exception as e:
            results.append({
                'experiment': i+1,
                'test_size': test_size,
                'train_acc': np.nan,
                'test_acc': np.nan,
                'error': str(e)
            })

    # Show results table
    results_df = pd.DataFrame(results).sort_values('experiment').reset_index(drop=True)
    print("\nVýsledky experimentov (train / test accuracies):")
    print(results_df[['experiment', 'test_size', 'train_acc', 'test_acc', 'error']])

    # Select best experiment by test accuracy (ignore failures)
    valid_results = results_df[results_df['error'].isnull()]
    if valid_results.empty:
        print("Žiadne úspešné experimenty.")
    else:
        best_row = valid_results.loc[valid_results['test_acc'].idxmax()]
        best_exp = int(best_row['experiment'])
        best_meta = next((m for m in models_meta if m['experiment'] == best_exp), None)

        if best_meta is None:
            print("Best model metadata not found.")
        else:
            best_model = best_meta['model']
            X_train_s = best_meta['X_train_s']
            X_test_s = best_meta['X_test_s']
            y_train = best_meta['y_train']
            y_test = best_meta['y_test']

            y_train_pred = best_model.predict(X_train_s)
            y_test_pred = best_model.predict(X_test_s)

            cm_train = confusion_matrix(y_train, y_train_pred)
            cm_test = confusion_matrix(y_test, y_test_pred)

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            ConfusionMatrixDisplay(cm_train).plot(ax=axes[0], cmap='Blues', values_format='d')
            axes[0].set_title(f"Trénovacia konfúzna matica (exp. č. {best_exp})")
            ConfusionMatrixDisplay(cm_test).plot(ax=axes[1], cmap='Blues', values_format='d')
            axes[1].set_title(f"Testovacia konfúzna matica (exp. č. {best_exp})")
            plt.tight_layout()
            plt.show()


