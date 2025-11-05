import csv
import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from csv_stats import read_csv, to_floats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from Classificator import *

def drop_empty_rows(df: pd.DataFrame, columns) -> pd.DataFrame:
    """
    Return a copy of `df` with rows removed where any column in `columns`
    is NaN or empty/whitespace-only.
    Usage: df_clean = drop_empty_rows(df_clean, ['education', 'subscribed'])
    """
    df_copy = df.copy()
    mask = pd.Series(True, index=df_copy.index)
    for col in columns:
        if col not in df_copy.columns:
            continue
        mask &= df_copy[col].notna() & df_copy[col].astype(str).str.strip().ne("")
    return df_copy.loc[mask].copy()
def plot_veg_vs_job(df: pd.DataFrame, veg_col: str = 'age', job_col: str = 'job') -> None:
    if veg_col not in df.columns or job_col not in df.columns:
        print(f"Missing `{veg_col}` or `{job_col}` column in dataframe.")
        return

    # drop rows where job is empty/whitespace/NaN

    df2 = drop_empty_rows(df, [veg_col, job_col])
    df2['age'] = pd.to_numeric(df2['age'], errors='coerce')


    # remove outliers from the cleaned numeric column (call on df2, not original df)
    df2 = remove_outliers_iqr(df2, ['age'])

    if df2.empty:
        print(f"No data available after cleaning `{veg_col}` / `{job_col}`.")
        return

    # ... (rest unchanged) ...
    job_order = [
        'admin.', 'blue-collar', 'entrepreneur', 'housemaid',
        'management', 'retired', 'self-employed', 'services',
        'student', 'technician', 'unemployed', 'unknown'
    ]
    present_order = [j for j in job_order if j in df2[job_col].unique()]

    plt.figure(figsize=(12, 8))
    ax = sns.boxplot(
        x=veg_col,  # numeric on X
        y=job_col,  # categorical on Y (horizontal boxes)
        data=df2,
        order=present_order if present_order else None,
        palette='viridis',
        hue=job_col,  # satisfy palette usage; will remove legend
        dodge=False,
        showfliers=False  # optional: hide individual outlier points on the boxplot
    )

    # optionally overlay points for detail (uncomment if desired)
    # sns.stripplot(x=veg_col, y=job_col, data=df2, order=present_order if present_order else None,
    #               color='k', size=2, jitter=0.2, alpha=0.5)

    if ax.get_legend() is not None:
        ax.get_legend().remove()

    plt.xlabel(veg_col)
    plt.ylabel(job_col)
    plt.title(f'Boxplot veku k zamestnaniu')
    plt.tight_layout()
    plt.show()

def plot_housing_vs_loan(df: pd.DataFrame, housing_col: str = 'housing', loan_col: str = 'loan') -> None:
    """
    Stacked bar chart: for each `housing_col` category show counts of `loan_col` values.
    Normalizes text, maps common variants to 'no'/'yes'/'unknown', and plots stacked bars.
    """
    if housing_col not in df.columns or loan_col not in df.columns:
        print(f"Missing `{housing_col}` or `{loan_col}` column in dataframe.")
        return

    df2 = drop_empty_rows(df, [housing_col, loan_col])
    if df2.empty:
        print(f"No data after dropping empty rows for `{housing_col}` / `{loan_col}`.")
        return

    df2 = df2.copy()
    df2[housing_col] = df2[housing_col].astype(str).str.strip().str.lower()
    df2[loan_col] = df2[loan_col].astype(str).str.strip().str.lower()

    mapping = {
        'yes': 'yes', 'y': 'yes', '1': 'yes', 'true': 'yes',
        'no': 'no', 'n': 'no', '0': 'no', 'false': 'no',
        'unknown': 'unknown', 'unk': 'unknown', 'none': 'unknown'
    }
    df2[housing_col] = df2[housing_col].map(mapping).fillna(df2[housing_col])
    df2[loan_col] = df2[loan_col].map(mapping).fillna(df2[loan_col])

    value_order = ['no', 'yes', 'unknown']

    ctab = pd.crosstab(df2[housing_col], df2[loan_col])
    if ctab.empty:
        print("No valid categorical data to plot after normalization.")
        return

    # Ensure consistent column order and drop housing rows with zero total
    ctab = ctab.reindex(columns=value_order, fill_value=0)
    ctab = ctab.loc[(ctab.sum(axis=1) > 0)]
    if ctab.empty:
        print("No counts to plot after reindexing.")
        return

    colors = sns.color_palette('viridis', n_colors=len(value_order))
    ax = ctab.plot(kind='bar', stacked=True, color=colors, figsize=(10, 6))

    plt.xlabel(housing_col)
    plt.ylabel('Počet')
    plt.xlabel('Hypotekárny úver')
    plt.title(f"Počet pôžičiek k hypotekárnemu úveru")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    return
def plot_education_vs_job_stacked(df: pd.DataFrame,
                                  education_col: str = 'education',
                                  job_col: str = 'job') -> None:
    """
    Stacked bar chart: pd.crosstab(education, job).plot(kind='bar', stacked=True)
    Labels: education -> Vzdelanie, job -> Praca
    """
    if education_col not in df.columns or job_col not in df.columns:
        print(f"Missing `{education_col}` or `{job_col}` column in dataframe.")
        return

    df2 = drop_empty_rows(df, [education_col, job_col])
    if df2.empty:
        print(f"No data after dropping empty rows for `{education_col}` / `{job_col}`.")
        return

    df2 = df2.copy()
    df2[education_col] = df2[education_col].astype(str).str.strip().str.lower()
    df2[job_col] = df2[job_col].astype(str).str.strip().str.lower()

    # canonical orders (only keep present categories)
    edu_order = [
        'basic.4y', 'basic.6y', 'basic.9y', 'high.school',
        'illiterate', 'professional.course', 'university.degree', 'unknown'
    ]
    job_order = [
        'admin.', 'blue-collar', 'entrepreneur', 'housemaid',
        'management', 'retired', 'self-employed', 'services',
        'student', 'technician', 'unemployed', 'unknown'
    ]

    ctab = pd.crosstab(df2[education_col], df2[job_col])
    if ctab.empty:
        print("No valid categorical data to plot after normalization.")
        return

    # reindex rows/cols to preferred order, keep only present entries
    present_edu = [e for e in edu_order if e in ctab.index]
    present_job = [j for j in job_order if j in ctab.columns]
    ctab = ctab.reindex(index=present_edu if present_edu else ctab.index,
                        columns=present_job if present_job else ctab.columns,
                        fill_value=0)
    if ctab.empty:
        print("No counts to plot after reindexing.")
        return

    colors = sns.color_palette('tab20', n_colors=len(ctab.columns))
    ax = ctab.plot(kind='bar', stacked=True, color=colors, figsize=(12, 6))

    ax.set_xlabel('Vzdelanie')
    ax.set_ylabel('Počet')
    ax.set_title('Rozdelenie pracovných typov podľa vzdelania')
    ax.legend(title='Práca', bbox_to_anchor=(1.04, 1), loc='upper left')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def plot_housing_poutcome_heatmap(df: pd.DataFrame,
                                  housing_col: str = 'housing',
                                  poutcome_col: str = 'poutcome') -> None:
    """
    Annotated heatmap of pd.crosstab(housing, poutcome).
    Labels: housing -> Hypoteka na dom, poutcome -> Previous Outcome
    """
    if housing_col not in df.columns or poutcome_col not in df.columns:
        print(f"Missing `{housing_col}` or `{poutcome_col}` column in dataframe.")
        return

    df2 = drop_empty_rows(df, [housing_col, poutcome_col])
    if df2.empty:
        print(f"No data after dropping empty rows for `{housing_col}` / `{poutcome_col}`.")
        return

    df2 = df2.copy()
    df2[housing_col] = df2[housing_col].astype(str).str.strip().str.lower()
    df2[poutcome_col] = df2[poutcome_col].astype(str).str.strip().str.lower()

    # normalize expected values
    housing_map = {'yes': 'yes', 'no': 'no', 'unknown': 'unknown'}
    pout_map = {'failure': 'failure', 'nonexistent': 'nonexistent', 'success': 'success'}
    df2[housing_col] = df2[housing_col].map(housing_map).fillna(df2[housing_col])
    df2[poutcome_col] = df2[poutcome_col].map(pout_map).fillna(df2[poutcome_col])

    # order rows/cols
    housing_order = [h for h in ['no', 'yes', 'unknown'] if h in df2[housing_col].unique()]
    pout_order = [p for p in ['failure', 'nonexistent', 'success'] if p in df2[poutcome_col].unique()]

    ctab = pd.crosstab(df2[housing_col], df2[poutcome_col])
    if ctab.empty:
        print("No valid categorical data to plot after normalization.")
        return

    ctab = ctab.reindex(index=housing_order if housing_order else ctab.index,
                        columns=pout_order if pout_order else ctab.columns,
                        fill_value=0)
    if ctab.empty:
        print("No counts to plot after reindexing.")
        return

    plt.figure(figsize=(8, 5))
    sns.heatmap(ctab, annot=True, fmt='d', cmap='Blues', cbar=True, linewidths=0.5, linecolor='gray')
    plt.xlabel('Výsledok kampane z minulosti')
    plt.ylabel('Hypotekárny úver')
    plt.title('Výsledok kampane z minulosti vs hypotekárny úver')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    raw_data = read_csv('zadanie1-data.csv')

    df = pd.DataFrame(raw_data)
    df_raw = df.copy()
    df_clean = df.copy()

    df_clean = drop_empty_rows(df_clean, ['education', 'subscribed'])



# assume `df` already exists (read from `zadanie1-data.csv`)
if 'education' not in df_clean.columns or 'subscribed' not in df_clean.columns:
    print("Missing `education` or `subscribed` column in dataframe.")
else:
    # robustly map common textual labels to 0/1
    s = df_clean['subscribed'].astype(str).str.strip()
    mapping = {
        'yes': 1, 'Yes': 1, 'Y': 1, 'y': 1, '1': 1, 'true': 1, 'True': 1,
        'no': 0, 'No': 0, 'N': 0, 'n': 0, '0': 0, 'false': 0, 'False': 0
    }
    df_clean['subscribed_num'] = s.map(mapping)

    # fallback: try coercing to numeric if mapping produced many NaNs
    if df_clean['subscribed_num'].isna().all():
        df_clean['subscribed_num'] = pd.to_numeric(s, errors='coerce')

    # drop rows missing either value
    plot_df = df_clean.dropna(subset=['education', 'subscribed_num']).copy()


    # compute subscription rate per education
    rate = plot_df.groupby('education')['subscribed_num'].mean()

    if rate.empty:
        print("No data available after dropping NaNs for `education` / `subscribed`.")
    else:
        # sort by rate descending for nicer plotting
        rate_sorted = rate.sort_values(ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(x=rate_sorted.index, y=rate_sorted.values, palette='viridis', hue=rate_sorted.values)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Percento založenia termínovaného vkladu')
        plt.xlabel('Vzdelanie')
        plt.title('Založenie termínovaného vkladu podľa vzdelania')
        plt.tight_layout()
        plt.show()

    # Plot age vs job
    plot_veg_vs_job(df_clean, veg_col='age', job_col='job')
    plot_housing_vs_loan(df_clean, loan_col='loan')
    plot_housing_poutcome_heatmap(df_clean, housing_col='housing')
    plot_education_vs_job_stacked(df_clean, education_col='education', job_col='job')