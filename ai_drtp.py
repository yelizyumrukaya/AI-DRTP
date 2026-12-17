"""AI-DRTP: literature-derived prototype. Demo values are not PC1 observations."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, precision_recall_curve,
    auc, confusion_matrix, brier_score_loss)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
    cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
WEIGHTS = (0.4, 0.3, 0.3)
FEATURES = ('LOC', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i',
    'e', 'b', 't', 'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment',
    'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd', 'branchCount')
RISK_FIELDS = ['P', 'S', 'C', 'I']


def risk_scores(components, weights=WEIGHTS):
    """Validate input, then compute bounded priority index."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Three finite nonnegative weights required')
    if not np.isclose(w.sum(), 1.0):
        raise ValueError('Weights must sum to one')
    result = components.copy()
    if result.empty or result['component'].isna().any():
        raise ValueError('Missing component identifier')
    if result['component'].duplicated().any():
        raise ValueError('Duplicate component identifier')
    values = result[RISK_FIELDS].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError('Missing or non-finite risk factor')
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError('Risk factors must be in [0, 1]')
    result[RISK_FIELDS] = values
    result['impact'] = values[['S', 'C', 'I']].to_numpy() @ w
    result['risk'] = values['P'] * result['impact']
    return result.sort_values(['risk', 'component'], ascending=[False, True])


def prioritize(tests, mapping, risks):
    """One test can map to several components; max aggregation."""
    if tests.empty or tests['test'].isna().any():
        raise ValueError('Missing test identifier')
    if tests['test'].duplicated().any():
        raise ValueError('Duplicate test identifier')
    if mapping[['test', 'component']].isna().any().any():
        raise ValueError('Missing mapping identifier')
    if not set(mapping['test']).issubset(set(tests['test'])):
        raise ValueError('Mapping refers to unknown test')
    if not set(mapping['component']).issubset(set(risks['component'])):
        raise ValueError('Mapping refers to unknown component')
    joined = mapping.drop_duplicates().merge(
        risks[['component', 'risk']], on='component', validate='many_to_one')
    aggregate = joined.groupby('test')['risk'].max().rename('risk')
    out = tests.merge(aggregate, on='test', how='left', validate='one_to_one')
    if out['risk'].isna().any():
        raise ValueError('Unmapped test requires manual review')
    out = out.sort_values(['risk', 'test'], ascending=[False, True])
    out.insert(0, 'rank', range(1, len(out) + 1))
    return out.reset_index(drop=True)


def demo_inputs():
    components = pd.DataFrame([
        ('M01', .70, .90, .80, .60),
        ('M02', .85, .40, .40, .60),
        ('M03', .45, .95, .95, .80),
        ('M04', .60, .70, .65, .90),
        ('M05', .25, .50, .90, .30),
    ], columns=['component', 'P', 'S', 'C', 'I'])
    tests = pd.DataFrame([
        ('TC01', 'Arayüz doğrulama', True),
        ('TC02', 'Sınır değer testi', False),
        ('TC03', 'Hata sonrası toparlanma', True),
        ('TC04', 'Regresyon testi', False),
        ('TC05', 'Veri tutarlılığı', True),
        ('TC06', 'Bileşenler arası entegrasyon', False),
    ], columns=['test', 'description', 'mandatory'])
    mapping = pd.DataFrame([
        ('TC01', 'M01'), ('TC02', 'M02'), ('TC03', 'M03'),
        ('TC04', 'M04'), ('TC05', 'M05'),
        ('TC06', 'M02'), ('TC06', 'M04'),
    ], columns=['test', 'component'])
    return components, tests, mapping


def plot_bar(frame, label, value, title, path):
    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    ax.bar(frame[label], frame[value], color='#3b6280')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Risk puanı (0–1)')
    ax.set_title(title, fontsize=12)
    ax.grid(axis='y', alpha=.2)
    for i, v in enumerate(frame[value]):
        ax.text(i, v+.025, f'{v:.3f}', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_demo(out):
    out.mkdir(parents=True, exist_ok=True)
    c, t, m = demo_inputs()
    r = risk_scores(c)
    p = prioritize(t, m, r)
    variants = {'base': WEIGHTS, 'equal': (1/3, 1/3, 1/3),
                'severity': (.6, .2, .2), 'change': (.2, .2, .6)}
    sensitivity = pd.DataFrame({key: risk_scores(c, w).set_index('component')['risk']
                                for key, w in variants.items()}).sort_index()
    for name, frame in [('components', c), ('tests', t), ('mapping', m),
                        ('component_risk', r), ('test_priority', p)]:
        frame.to_csv(out / f'demo_{name}.csv', index=False)
    sensitivity.to_csv(out / 'demo_sensitivity.csv')
    plot_bar(r, 'component', 'risk', 'Senaryo: bileşen risk puanları',
             out / 'demo_components.png')
    plot_bar(p, 'test', 'risk', 'Senaryo: test öncelik sırası',
             out / 'demo_tests.png')
    ax = sensitivity.plot(kind='bar', figsize=(7.1, 3.7), rot=0,
        color=['#3b6280','#9aadb9','#bb8054','#637b63'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Risk puanı (0–1)')
    ax.set_xlabel('Bileşen')
    ax.legend(['Temel', 'Eşit', 'Şiddet', 'Değişiklik'], fontsize=8)
    ax.grid(axis='y', alpha=.2)
    ax.figure.tight_layout()
    ax.figure.savefig(out / 'demo_sensitivity.png', dpi=180)
    plt.close(ax.figure)
    return r, p


def read_pc1(path):
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    lookup = {c.lower(): c for c in raw.columns}
    if len(lookup) != len(raw.columns):
        raise ValueError('Ambiguous column names')
    labels = [lookup[x] for x in ('defects','defective','defect','class','bug')
              if x in lookup]
    if len(labels) != 1:
        raise ValueError('Exactly one recognised target column required')
    target = labels[0]
    y = raw[target].astype(str).str.strip().str.lower().map({
        'true':1, 'false':0, 'yes':1, 'no':0, '1':1, '0':0,
        '1.0':1, '0.0':0, 'y':1, 'n':0, 'buggy':1, 'clean':0,
        'defective':1, 'non-defective':0})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError('Unsupported or missing binary target')
    # Strict whitelist: unknown or potentially leaked columns are not used.
    selected = [lookup[x.lower()] for x in FEATURES if x.lower() in lookup]
    if not selected:
        raise ValueError('No recognised PC1 metrics')
    X = raw[selected].apply(pd.to_numeric, errors='raise')
    X = X.replace([np.inf, -np.inf], np.nan)
    dataset = X.assign(_target=y.astype(int))
    # Same-feature contradictory labels cannot be resolved from this file.
    grouped = dataset.groupby(selected, dropna=False)['_target']
    conflict = grouped.transform('nunique') > 1
    nonconflicting = dataset.loc[~conflict].copy()
    clean = nonconflicting.drop_duplicates().copy()
    if clean['_target'].nunique() != 2:
        raise ValueError('Both classes required after cleaning')
    audit = {'raw_rows': len(raw), 'raw_positive': int(y.sum()),
             'conflict_groups': int(dataset.loc[conflict, selected].drop_duplicates().shape[0]),
             'conflict_rows_removed': int(conflict.sum()),
             'conflict_positive_removed': int(dataset.loc[conflict, '_target'].sum()),
             'duplicate_rows_removed_after_conflicts': len(nonconflicting) - len(clean),
             'clean_rows': len(clean), 'clean_positive': int(clean['_target'].sum()),
             'policy': 'Remove all conflicting feature groups, then exact duplicates'}
    return clean[selected], clean['_target'], target, audit


def classifiers():
    return {
        'Dummy': Pipeline([('fill', SimpleImputer(strategy='median')),
                           ('model', DummyClassifier(strategy='prior'))]),
        'LR': Pipeline([('fill', SimpleImputer(strategy='median')),
                        ('scale', StandardScaler()),
                        ('model', LogisticRegression(max_iter=3000,
                         class_weight='balanced', random_state=SEED))]),
        'RF': Pipeline([('fill', SimpleImputer(strategy='median')),
                        ('model', RandomForestClassifier(n_estimators=300,
                         min_samples_leaf=2, class_weight='balanced_subsample',
                         random_state=SEED, n_jobs=-1))])}


def evaluate(y, score):
    pred = (score >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, score)
    return {'accuracy': accuracy_score(y, pred),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0),
            'f1': f1_score(y, pred, zero_division=0),
            'roc_auc': roc_auc_score(y, score),
            'ap': average_precision_score(y, score),
            'pr_auc': auc(recall, precision),
            'brier': brier_score_loss(y, score),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def run_pc1(path, out):
    out.mkdir(parents=True, exist_ok=True)
    X, y, target, audit = read_pc1(path)
    print(json.dumps(audit, indent=2))
    (out / 'pc1_cleaning.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.20,
        stratify=y, random_state=SEED)
    # Drop empty features using training data only.
    keep = Xtr.columns[Xtr.notna().any()]
    if len(keep) == 0 or ytr.value_counts().min() < 5:
        raise ValueError('Insufficient training data for five-fold validation')
    Xtr, Xte = Xtr[keep], Xte[keep]
    models = classifiers()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cvrows = []
    for name, model in models.items():
        scores = cross_val_score(model, Xtr, ytr, cv=cv,
                                 scoring='average_precision', error_score='raise')
        cvrows.append({'model': name, 'cv_ap_mean': scores.mean(),
                       'cv_ap_sd': scores.std(ddof=1)})
    cvtable = pd.DataFrame(cvrows)
    candidates = cvtable[cvtable['model'] != 'Dummy']
    chosen = candidates.sort_values(['cv_ap_mean','model'],
                                     ascending=[False,True]).iloc[0]['model']
    rows, predictions = [], pd.DataFrame({'row':Xte.index, 'actual':yte.to_numpy()})
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    for name, model in models.items():
        fitted = clone(model).fit(Xtr, ytr)
        score = fitted.predict_proba(Xte)[:, 1]
        predictions[name] = score
        rows.append({'model':name, **evaluate(yte, score)})
        precision, recall, _ = precision_recall_curve(yte, score)
        ax.plot(recall, precision, label=name)
    ax.axhline(yte.mean(), color='gray', ls='--', label='Pozitif oranı')
    ax.set(xlabel='Recall', ylabel='Precision', xlim=(0,1), ylim=(0,1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'pc1_pr.png', dpi=180)
    plt.close(fig)
    cvtable.to_csv(out / 'pc1_cv.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'pc1_metrics.csv', index=False)
    predictions.to_csv(out / 'pc1_predictions.csv', index=False)
    # Demonstration only: map five held-out scores to the scenario fixture.
    if len(Xte) >= 5:
        c, t, m = demo_inputs()
        c['P'] = predictions[chosen].iloc[:5].to_numpy()
        c['source_row'] = predictions['row'].iloc[:5].to_numpy()
        r = risk_scores(c)
        p = prioritize(t, m, r)
        r.to_csv(out / 'pc1_scenario_risk.csv', index=False)
        p.to_csv(out / 'pc1_scenario_priority.csv', index=False)
        plot_bar(r, 'component', 'risk', 'PC1 tahmini + örnek risk girdileri',
                 out / 'pc1_scenario_risk.png')
    meta = {'file':str(path),
        'raw_rows':audit['raw_rows'], 'clean_rows':len(X), 'cleaning':audit, 'target':target,
        'train_rows':len(Xtr), 'test_rows':len(Xte), 'train_positive':int(ytr.sum()),
        'test_positive':int(yte.sum()), 'features':list(keep), 'chosen':chosen,
        'seed':SEED, 'python':platform.python_version(), 'sklearn':sklearn.__version__,
        'pandas':pd.__version__, 'numpy':np.__version__,
        'risk_metadata':'Illustrative, not PC1 observations'}
    (out / 'pc1_manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'Chosen model: {chosen}; outputs: {out.resolve()}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pc1', type=Path, help='Local PC1 CSV file')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    run_demo(args.out)
    if args.pc1 is not None:
        run_pc1(args.pc1, args.out)


if __name__ == '__main__':
    main()
