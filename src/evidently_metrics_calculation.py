import datetime
import time
import logging
import pandas as pd
import psycopg
import joblib
from prefect import task, flow

# 1. NOUVELLE API : Imports Evidently v0.7+
from evidently import DataDefinition, Dataset, Report, Regression
from evidently.presets import DataDriftPreset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")

SEND_TIMEOUT = 10
RANDOM_STATE = 42

# Schéma pour stocker les métriques dans la base (inchangé)
create_table_statement = """
drop table if exists dummy_metrics;
create table dummy_metrics(
    timestamp timestamp,
    prediction_drift float,
    num_drifted_columns integer,
    share_missing_values float
)
"""

def load_data(path: str):
    return pd.read_parquet(path)

def load_model(path: str):
    with open(path, 'rb') as f_in:
        return joblib.load(f_in)

def prepare_db():
    conn = psycopg.connect("host=localhost port=5432 user=postgres password=example")
    cur = conn.cursor()
    res = cur.execute("SELECT 1 FROM pg_database WHERE datname='test'")
    if len(res.fetchall()) == 0:
        cur.execute("create database test;")
        conn.commit()
    conn.close()
    conn = psycopg.connect("host=localhost port=5432 dbname=test user=postgres password=example")
    cur = conn.cursor()
    cur.execute(create_table_statement)
    conn.commit()
    conn.close()

@task
def calculate_metrics(i):
    # 2. Slice de la période courante (inchangé)
    raw_data_slice = raw_data[
        (raw_data.lpep_pickup_datetime >= (begin_date + datetime.timedelta(i))) 
        & (raw_data.lpep_pickup_datetime < (begin_date + datetime.timedelta(i + 1)))
    ]

    # 3. Ajout des prédictions (modèle sur les features)
    raw_data_slice['prediction'] = model.predict(
        raw_data_slice[num_features + cat_features].fillna(0)
    )

    # 4. NOUVELLE API : DataDefinition pour regression ; Dataset Evidently
    data_def = DataDefinition(
        numerical_columns=num_features,
        categorical_columns=cat_features,
        regression=[Regression(target=target, prediction="prediction")]
    )
    ref_dataset = Dataset.from_pandas(reference_data, data_definition=data_def)
    curr_dataset = Dataset.from_pandas(raw_data_slice, data_definition=data_def)

    # 5. Générer le rapport de drift (nouveau preset)
    report = Report([DataDriftPreset()])
    snapshot = report.run(ref_dataset, curr_dataset)
    result = snapshot.dict()

    # 6. Extraire les métriques spécifiques depuis la structure (liste de métriques)
    prediction_drift = None
    num_drifted_columns = None
    share_missing_values = None

    for metric in result['metrics']:
        if metric['metric_name'].startswith('DriftedColumnsCount'):
            num_drifted_columns = metric['value']['count']
        # Correction : le drift 'prediction' n'est disponible que si la colonne existe dans ValueDrift
        elif 'ValueDrift' in metric['metric_name'] and 'prediction' in metric['metric_name']:
            prediction_drift = metric['value']
        # Valeurs manquantes non gérées dans DataDriftPreset — prévoir un TestPreset ou metric à part
        # else if with 'MissingValues' in metric['metric_name']...

    # Liberté : simulation de la part manquante (à remplacer par un vrai metric si besoin)
    share_missing_values = float(raw_data_slice.isna().sum().sum()) / raw_data_slice.size

    # 7. Retourne l'index et toutes les valeurs nécessaires à insérer en base
    return i, prediction_drift, num_drifted_columns, share_missing_values

@flow
def batch_monitoring_backfill():
    # Préparation de la base
    prepare_db()
    conn = psycopg.connect("host=localhost port=5432 dbname=test user=postgres password=example", autocommit=True)
    last_send = datetime.datetime.now() - datetime.timedelta(seconds=10)

    for i in range(0, 27):
        result = calculate_metrics(i)
        with conn.cursor() as curr:
            curr.execute(
                "insert into dummy_metrics(timestamp, prediction_drift, num_drifted_columns, share_missing_values) values (%s, %s, %s, %s)",
                (begin_date + datetime.timedelta(i), result[1], result[2], result[3])
            )
        new_send = datetime.datetime.now()
        seconds_elapsed = (new_send - last_send).total_seconds()
        if seconds_elapsed < SEND_TIMEOUT:
            time.sleep(SEND_TIMEOUT - seconds_elapsed)
        while last_send < new_send:
            last_send = last_send + datetime.timedelta(seconds=10)
        logging.info("data sent")
    conn.close()

if __name__ == '__main__':
    reference_data_path = 'data/reference.parquet'
    model_path = 'models/lin_reg.bin'
    raw_data_path = 'data/green_tripdata_2022-02.parquet'

    begin_date = datetime.datetime(2022, 2, 1, 0, 0)
    target = "duration_min"
    num_features = ['passenger_count', 'trip_distance', 'fare_amount', 'total_amount']
    cat_features = ['PULocationID', 'DOLocationID']

    # Chargement des datasets, modèle et base de référence
    reference_data = load_data(reference_data_path)
    model = load_model(model_path)
    raw_data = load_data(raw_data_path)

    # Démarre la pipeline monitoring batch
    batch_monitoring_backfill()
