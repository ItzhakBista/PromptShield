"""Freeze PromptShield's default model using Validation results only.

Run after the five model-training scripts. This does not inspect Test data.
"""

from pathlib import Path
import hashlib
import json
import math

import joblib
import numpy as np
import pandas as pd
from datasets import load_from_disk
from sklearn.metrics import confusion_matrix

DATASET_DIR = Path('data/cleaned_dataset')
OUTPUT_DIR = Path('outputs/models')
THRESHOLD_PROBABILITY = 0.50
THRESHOLD_MARGIN = 0.0

# Fixed cross-model tie-breaking order from the assignment.
MODEL_SPECS = [
    ('majority_baseline', None, 'baseline_validation.json', None),
    ('multinomial_naive_bayes', 'naive_bayes_validation.csv', 'naive_bayes_selection.json', 'naive_bayes_pipeline.joblib'),
    ('l1_logistic_regression', 'logistic_validation.csv', 'logistic_selection.json', 'logistic_pipeline.joblib'),
    ('linear_svm', 'linear_svm_validation.csv', 'linear_svm_selection.json', 'linear_svm_pipeline.joblib'),
    ('random_forest', 'random_forest_validation.csv', 'random_forest_selection.json', 'random_forest_pipeline.joblib'),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing required file: {path}')
    with path.open('r', encoding='utf-8') as stream:
        return json.load(stream)


def evaluate(y_true, y_pred):
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel())
    def div(a, b):
        return a / b if b else None
    return {
        'n': len(y_true), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'accuracy': div(tp + tn, len(y_true)),
        'precision': div(tp, tp + fp),
        'recall': div(tp, tp + fn),
        'f1': div(2 * tp, 2 * tp + fp + fn),
        'false_positive_rate': div(fp, fp + tn),
    }


def verify_saved_metrics(model_name, saved, calculated):
    for field in ('n', 'tn', 'fp', 'fn', 'tp'):
        if field in saved and int(saved[field]) != calculated[field]:
            raise ValueError(f'{model_name}: {field} differs from saved Validation results')
    for field in ('accuracy', 'precision', 'recall', 'f1', 'false_positive_rate'):
        old, new = saved.get(field), calculated[field]
        if old is None and new is None:
            continue
        if old is None or new is None or not math.isclose(
            float(old), new, rel_tol=1e-10, abs_tol=1e-10
        ):
            raise ValueError(f'{model_name}: {field} differs: saved={old}, recomputed={new}')


def choose_candidate(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f'Missing required file: {csv_path}')
    frame = pd.read_csv(csv_path)
    for column in ('candidate_order', 'f1', 'false_positive_rate'):
        if column not in frame or frame[column].isna().any():
            raise ValueError(f'Missing or invalid candidate field {column} in {csv_path}')
    if frame.empty:
        raise ValueError(f'No candidates found in {csv_path}')
    ordered = frame.sort_values(
        ['f1', 'false_positive_rate', 'candidate_order'],
        ascending=[False, True, True], kind='mergesort'
    )
    return ordered.iloc[0].to_dict()


def validate_selection(model_name, chosen, metadata):
    if 'selected_candidate_order' in metadata:
        if int(metadata['selected_candidate_order']) != int(chosen['candidate_order']):
            raise ValueError(f'{model_name}: selected candidate does not match saved metadata')
    if model_name == 'multinomial_naive_bayes':
        expected, actual = metadata['selected_alpha'], chosen['alpha']
    elif model_name in ('l1_logistic_regression', 'linear_svm'):
        expected, actual = metadata['selected_C'], chosen['C']
    else:
        return
    if not math.isclose(float(expected), float(actual), abs_tol=1e-12):
        raise ValueError(f'{model_name}: selected hyperparameter mismatch')


def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f'Missing cleaned dataset: {DATASET_DIR}')

    dataset = load_from_disk(str(DATASET_DIR))
    x_val = list(dataset['validation']['text'])
    y_val = np.asarray(dataset['validation']['label'])
    if len(y_val) == 0 or set(np.unique(y_val)) != {0, 1}:
        raise ValueError('Validation must contain both labels 0 and 1')

    comparison = []
    frozen_models = []

    for fixed_order, (model_name, candidates_file, metadata_file, pipeline_file) in enumerate(MODEL_SPECS):
        metadata = read_json(OUTPUT_DIR / metadata_file)

        if candidates_file is None:
            selected = metadata
            majority = int(metadata['majority_class'])
            y_pred = np.full(len(y_val), majority, dtype=int)
            configuration = f'majority_class={majority}'
            saved_pipeline_path = None
            digest = None
        else:
            selected = choose_candidate(OUTPUT_DIR / candidates_file)
            validate_selection(model_name, selected, metadata)

            saved_pipeline_path = Path(metadata['pipeline_path'])
            expected_name = pipeline_file
            if saved_pipeline_path.name != expected_name or not saved_pipeline_path.is_file():
                raise FileNotFoundError(f'Pipeline not found as expected: {saved_pipeline_path}')
            pipeline = joblib.load(saved_pipeline_path)  # Load only files we created ourselves.

            if model_name == 'linear_svm':
                if list(pipeline.classes_) != [0, 1]:
                    raise ValueError('SVM class order is not [0, 1]')
                scores = pipeline.decision_function(x_val)
                y_pred = (np.asarray(scores) >= THRESHOLD_MARGIN).astype(int)
            else:
                class_list = list(pipeline.classes_)
                if class_list != [0, 1]:
                    raise ValueError(f'{model_name}: unexpected class order')
                scores = pipeline.predict_proba(x_val)[:, class_list.index(1)]
                y_pred = (np.asarray(scores) >= THRESHOLD_PROBABILITY).astype(int)

            if model_name == 'multinomial_naive_bayes':
                configuration = f"alpha={metadata['selected_alpha']}"
            elif model_name in ('l1_logistic_regression', 'linear_svm'):
                configuration = f"C={metadata['selected_C']}"
            else:
                configuration = (
                    f"depth={metadata['selected_max_depth']}, "
                    f"leaf={metadata['selected_min_samples_leaf']}, "
                    f"trees={metadata['n_estimators']}"
                )
            digest = sha256_file(saved_pipeline_path)

        actual = evaluate(y_val, y_pred)
        verify_saved_metrics(model_name, selected, actual)
        if 'validation_f1' in metadata and not math.isclose(
            metadata['validation_f1'], actual['f1'], abs_tol=1e-10
        ):
            raise ValueError(f'{model_name}: metadata F1 does not match')
        if 'validation_false_positive_rate' in metadata and not math.isclose(
            metadata['validation_false_positive_rate'], actual['false_positive_rate'], abs_tol=1e-10
        ):
            raise ValueError(f'{model_name}: metadata FPR does not match')

        comparison.append({
            'model': model_name,
            'configuration': configuration,
            'split': 'validation',
            **actual,
            'fixed_tie_order': fixed_order,
        })
        frozen_models.append({
            'model': model_name,
            'configuration': configuration,
            'pipeline_path': str(saved_pipeline_path) if saved_pipeline_path else None,
            'pipeline_sha256': digest,
        })
        print(f"Verified {model_name}: F1={actual['f1']:.6f}, FPR={actual['false_positive_rate']:.6f}")

    ranked = sorted(comparison, key=lambda r: (
        -r['f1'], r['false_positive_rate'], r['fixed_tie_order']
    ))
    winner = ranked[0]

    print('\n=== FULL VALIDATION COMPARISON ===')
    print(pd.DataFrame(ranked)[[
        'model', 'configuration', 'accuracy', 'precision', 'recall',
        'f1', 'false_positive_rate', 'tn', 'fp', 'fn', 'tp'
    ]].to_string(index=False))
    print('\n=== DEFAULT MODEL SELECTED ===')
    print('Model:', winner['model'])
    print('Settings:', winner['configuration'])
    print(f"Validation F1: {winner['f1']:.6f}")
    print(f"Validation FPR: {winner['false_positive_rate']:.6f}")

    # Save only after checking all candidates and their validation predictions.
    pd.DataFrame(ranked).to_csv('validation_results.csv', index=False)
    manifest = {
        'version': 1,
        'chosen_using': 'validation_only',
        'primary_metric': 'positive_class_f1_unrounded',
        'tie_breakers': ['lowest_false_positive_rate', 'fixed_model_order'],
        'fixed_model_order': [spec[0] for spec in MODEL_SPECS],
        'default_model': winner['model'],
        'default_configuration': winner['configuration'],
        'default_validation_f1': winner['f1'],
        'test_was_not_used_for_selection': True,
        'models': frozen_models,
    }
    with Path('selection_manifest.json').open('w', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print('\nSaved validation_results.csv and selection_manifest.json')
    print('No Test data was accessed.')


if __name__ == '__main__':
    main()
