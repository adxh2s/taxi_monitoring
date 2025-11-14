import joblib
import pandas as pd
import logging
import datetime
from evidently import DataDefinition, Dataset, Report, Regression
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.ui.workspace import Workspace, CloudWorkspace

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)

def load_model(path: str):
    with open(path, 'rb') as f_in:
        return joblib.load(f_in)

def prepare_data(df: pd.DataFrame, num_features: list, cat_features: list) -> pd.DataFrame:
    filtered_data = df.loc[
        (df.lpep_pickup_datetime >= datetime.datetime(2022, 2, 2, 0, 0)) &
        (df.lpep_pickup_datetime < datetime.datetime(2022, 2, 3, 0, 0))
    ]
    return filtered_data[num_features + cat_features]

def add_prediction_column(model, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['prediction'] = model.predict(df.fillna(0))
    return df

def create_and_run_report(reference_data, current_data, data_definition, save_file=True):
    """
    Report Evidently : drift + missing + tests auto intégrés.
    """
    ref_dataset = Dataset.from_pandas(reference_data, data_definition=data_definition)
    curr_dataset = Dataset.from_pandas(current_data, data_definition=data_definition)
    report = Report(
        [DataDriftPreset(), DataSummaryPreset()],
        include_tests=True
    )
    snapshot = report.run(ref_dataset, curr_dataset)
    if save_file:
        snapshot.save_html("data_report.html")
    return snapshot

def add_report_to_workspace_cloud(workspace_name, project_name, project_description, report):
    """Cloud ONLY"""
    ws = CloudWorkspace(
        token="dG9rbgF72XVs2tpMtoLy66hwYdUwgSixgtuatTwxSmrlFJCuCABQJMKuO1uR7eN42BEYO/KYsURPqPDpZn9unNkI75QqHz4GPzWEYPJWBeHHy3VOLf/qugtw9F0jZKzduaesumiua0PeDVxb17Io12SWBeySvnmrR30c",
        url="https://app.evidently.cloud/v2"
    )
    project = ws.create_project(project_name, org_id="019a8187-897b-7ba4-9f84-b45b4354378d")
    project.description = project_description
    project.save()
    ws.add_run(project.id, report)

def add_report_to_workspace_local(workspace_name, project_name, project_description, report):
    """Local WORKSPACE (cours, open-source UI)"""
    ws = Workspace.create(workspace_name)
    project = ws.create_project(project_name)
    project.description = project_description
    ws.add_run(project.id, report)

if __name__ == "__main__":
    WORKSPACE_NAME = "NYC-monitoring-workspace"
    PROJECT_NAME = "monitoring_test_suite_and_report"
    PROJECT_DESCRIPTION = "Evidently Dashboards"

    reference_data_path = 'data/reference.parquet'
    current_data_path = 'data/green_tripdata_2022-02.parquet'
    model_path = 'models/lin_reg.bin'

    target = "duration_min"
    num_features = [
        "passenger_count", "trip_distance", "fare_amount", "total_amount"
    ]
    cat_features = ["PULocationID", "DOLocationID"]

    data_def = DataDefinition(
        numerical_columns=num_features,
        categorical_columns=cat_features,
        regression=[Regression(target=target, prediction='prediction')]
    )

    logging.info('Loading datasets...')
    current_data = load_data(current_data_path)
    reference_data = load_data(reference_data_path)
    logging.info('Data loaded successfully.')

    logging.info('Loading the model...')
    model = load_model(model_path)
    logging.info('Model loaded successfully.')

    logging.info('Filtering current data...')
    filtered_data = prepare_data(current_data, num_features, cat_features)
    logging.info('Data prepared successfully.')

    logging.info('Computing predictions...')
    filtered_data = add_prediction_column(model, filtered_data)
    logging.info('Predictions computed successfully.')

    logging.info('Creating and running report...')
    report_snapshot = create_and_run_report(reference_data, filtered_data, data_def)
    logging.info('Report generated successfully.')

    # ------- Mode CLOUD (upload Evidently Cloud) -------
    logging.info('Adding report to Cloud workspace...')
    add_report_to_workspace_cloud(WORKSPACE_NAME, PROJECT_NAME, PROJECT_DESCRIPTION, report_snapshot)
    logging.info('Report added to Cloud workspace.')

    # ------- Mode LOCAL (usage Evidently OSS UI locale) -------
    logging.info('Adding report to local Evidently workspace...')
    add_report_to_workspace_local(WORKSPACE_NAME, PROJECT_NAME, PROJECT_DESCRIPTION, report_snapshot)
    logging.info('Report added to local Evidently workspace.')

    # Extraction métriques/tests
    result = report_snapshot.dict()
    for metric in result['metrics']:
        if 'drift' in str(metric).lower() or 'missing' in str(metric).lower():
            print("Métrique :", metric.get('metric_name'), 'Valeur :', metric.get('value'))
    if 'tests' in result and isinstance(result['tests'], list):
        for test in result['tests']:
            print(f"Test : {test.get('name')} — Status : {test.get('status')}")
