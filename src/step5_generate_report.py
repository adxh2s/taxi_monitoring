from evidently import DataDefinition, Dataset, Report, Regression
from evidently.presets import DataDriftPreset

def generate_report(train_data, val_data, num_features, cat_features):
    """
    Génére un rapport Evidently pour une tâche de régression.
    Utilise le preset DataDriftPreset (pour le drift global),
    et mappe explicitement target/prediction.

    Parameters
    ----------
    train_data : pd.DataFrame
        Dataset de référence (train)
    val_data : pd.DataFrame
        Dataset actuel (validation/test)
    num_features : list[str]
        Noms des colonnes numériques
    cat_features : list[str]
        Noms des colonnes catégorielles

    Returns
    -------
    ReportRunResult
        Objet résultat du rapport Evidently
    """
    data_def = DataDefinition(
        numerical_columns=num_features,
        categorical_columns=cat_features,
        regression=[Regression(target="target", prediction="prediction")]
    )

    ref_dataset = Dataset.from_pandas(train_data, data_definition=data_def)
    curr_dataset = Dataset.from_pandas(val_data, data_definition=data_def)

    report = Report([DataDriftPreset()])

    result = report.run(ref_dataset, curr_dataset)
    return result

if __name__ == "__main__":
    pass
