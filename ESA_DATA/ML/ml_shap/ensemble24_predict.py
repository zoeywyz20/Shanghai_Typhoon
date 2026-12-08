"""Apply a saved all-24 surrogate to normalized HEVA inputs."""
import argparse
import json
import numpy as np
import pandas as pd
from .ensemble24_comparison import DIRECTORIES, load_estimator, model_directory, model_path, predict as predict_model


def predict(frame, feature_set='dimension', algorithm='XGB', threads=8):
    folder = model_directory(algorithm, feature_set)
    card_path = folder / 'model_card.json'
    if not card_path.exists() and algorithm != 'XGB':
        card_path = folder / 'final_all24.json'
    card = json.loads(card_path.read_text())
    table = frame.copy()
    for original, feature in {'FHI': 'F_H', 'FEI': 'F_E', 'FVI': 'F_V', 'FAI': 'F_A'}.items():
        if feature not in table and original in table:
            table[feature] = table[original]
    if feature_set == 'indicator':
        for name in card['features']:
            if name not in table and name + '_norm' in table:
                table[name] = table[name + '_norm']
    x = table[card['features']]
    if len(x) == 0 or not np.isfinite(x).all().all():
        raise ValueError('Input must contain finite normalized features')
    if x.min().min() < 0 or x.max().max() > 1:
        raise ValueError('Expected normalized features in [0,1] on the 24-case reference scale')
    model = load_estimator(algorithm, model_path(folder, algorithm, 0), threads)
    if algorithm == 'LGBM':
        return predict_model(algorithm, model, x, threads)
    return model.predict(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--feature-set', choices=['dimension', 'indicator'], default='dimension')
    parser.add_argument('--model', choices=DIRECTORIES, default='XGB')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    frame['HEVA_surrogate_prediction'] = predict(frame, args.feature_set, args.model, args.threads)
    frame['HEVA_surrogate_negative'] = frame.HEVA_surrogate_prediction < 0
    frame.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
