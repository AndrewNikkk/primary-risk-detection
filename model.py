# model.py — обучение CatBoost и артефакты (time_split_stratified)
from pathlib import Path

import pandas as pd
import numpy as np
import json
from catboost import CatBoostClassifier, Pool
from paths import ARTIFACTS_DIR
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_features(path='features.csv'):
    df = pd.read_csv(path, parse_dates=['date'])
    # Убедимся, что данные отсортированы по дате для временного разделения
    df = df.sort_values('date').reset_index(drop=True)
    return df

def find_project_by_keyword(projects, keyword):
    for p in projects:
        if keyword in p.lower():
            return p
    return None

def add_noise_to_features(X, noise_level=0.02, seed=42):
    rng = np.random.default_rng(seed)
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X_noisy = X.copy()
    for col in numeric_cols:
        if X[col].std() > 1e-6:
            noise = rng.normal(0, noise_level * X[col].std(), size=len(X))
            X_noisy[col] = X[col] + noise
    return X_noisy

def time_split_stratified(data, feats, y_col, test_size=0.2):
    """
    Разделяет данные по времени (первые 80% - train, оставшиеся - test),
    гарантируя, что в тренировочной части присутствуют оба класса.
    Если в train нет положительного класса, split_idx сдвигается,
    чтобы захватить первый положительный пример.
    """
    n = len(data)
    split_idx = int(n * (1 - test_size))
    # Проверим наличие положительного класса в train
    y_train_part = y_col.iloc[:split_idx]
    if y_train_part.sum() == 0:
        pos_indices = np.where(y_col == 1)[0]
        if len(pos_indices) > 0:
            # Сдвигаем разделение так, чтобы включить первый положительный пример
            # и небольшой буфер после него (минимум 5 точек или 5% данных)
            split_idx = min(pos_indices[0] + max(5, int(n * 0.05)), n - 1)
    X_train = feats.iloc[:split_idx]
    X_test = feats.iloc[split_idx:]
    y_train = y_col.iloc[:split_idx]
    y_test = y_col.iloc[split_idx:]
    return X_train, X_test, y_train, y_test

def prepare_data(df, target_risk, keyword=None):
    target_cols = ['risk_budget_14d', 'risk_defect_14d', 'risk_supplier_14d', 'risk_any_14d']
    drop_cols = ['date', 'valid_target'] + target_cols
    feature_df = df.drop(columns=drop_cols, errors='ignore')
    
    cat_features = ['stage', 'component_type', 'supplier_category', 'project_id']
    y = df[target_risk].astype(int)
    
    projects = df['project_id'].unique()
    test_project = None
    if keyword:
        test_project = find_project_by_keyword(projects, keyword)
    
    if test_project is not None:
        mask_test = df['project_id'] == test_project
        X_train = feature_df[~mask_test]
        X_test = feature_df[mask_test]
        y_train = y[~mask_test]
        y_test = y[mask_test]
        if len(y_train.unique()) < 2:
            print(f"Проектное разделение для '{test_project}' дало только один класс в train. Применяю временной стратифицированный сплит.")
            X_train, X_test, y_train, y_test = time_split_stratified(df, feature_df, y)
        else:
            print(f"Тестовый проект: {test_project}, train: {len(X_train)}, test: {len(X_test)}")
    else:
        if len(projects) > 1:
            suitable = None
            for proj in projects:
                mask = df['project_id'] == proj
                if len(y[~mask].unique()) >= 2:
                    suitable = proj
                    break
            if suitable:
                mask_test = df['project_id'] == suitable
                X_train, X_test = feature_df[~mask_test], feature_df[mask_test]
                y_train, y_test = y[~mask_test], y[mask_test]
                print(f"Тестовый проект (авто): {suitable}, train: {len(X_train)}, test: {len(X_test)}")
            else:
                print("Невозможно разделить по проектам. Использую временной стратифицированный сплит.")
                X_train, X_test, y_train, y_test = time_split_stratified(df, feature_df, y)
        else:
            X_train, X_test, y_train, y_test = time_split_stratified(df, feature_df, y)
            print(f"Один проект, временной стратифицированный сплит: train={len(X_train)} test={len(X_test)}")
    
    if len(y_train.unique()) < 2:
        raise ValueError(f"В обучающей выборке только один класс: {y_train.unique()}. Невозможно обучить модель риска {target_risk}.")
    
    # Добавляем небольшой шум к числовым признакам для предотвращения идеального переобучения
    X_train = add_noise_to_features(X_train, noise_level=0.02)
    
    return X_train, X_test, y_train, y_test, cat_features

def train_model(X_train, y_train, cat_features):
    pos_ratio = y_train.mean()
    print(f"Доля положительного класса: {pos_ratio:.3f}")
    auto_weights = 'Balanced' if pos_ratio < 0.2 or pos_ratio > 0.8 else None
    
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    train_pool = Pool(X_tr, y_tr, cat_features=cat_features)
    val_pool = Pool(X_val, y_val, cat_features=cat_features)
    
    model = CatBoostClassifier(
        iterations=200,
        learning_rate=0.03,
        depth=6,
        loss_function='Logloss',
        eval_metric='AUC',
        cat_features=cat_features,
        random_seed=42,
        verbose=50,
        early_stopping_rounds=20,
        auto_class_weights=auto_weights,
        min_data_in_leaf=10,
        l2_leaf_reg=3,
        grow_policy='SymmetricTree'
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    
    if model.tree_count_ < 10:
        print(f"Модель имеет всего {model.tree_count_} деревьев, принудительно увеличиваю до 10 для стабильности SHAP.")
        model = CatBoostClassifier(
            iterations=10,
            learning_rate=0.05,
            depth=6,
            loss_function='Logloss',
            cat_features=cat_features,
            random_seed=42,
            verbose=False,
            auto_class_weights=auto_weights
        )
        model.fit(train_pool, eval_set=val_pool)
    return model

def evaluate_model(model, X_test, y_test, cat_features, risk_name, artifacts_dir: Path):
    if len(y_test) == 0:
        print("Тестовая выборка пуста — пропускаем оценку.")
        return None
    test_pool = Pool(X_test, y_test, cat_features=cat_features)
    preds = model.predict_proba(test_pool)[:, 1]
    pred_class = model.predict(test_pool)
    
    print(f"\n=== Отчёт для {risk_name} ===")
    print(classification_report(y_test, pred_class, zero_division=0))
    if len(np.unique(y_test)) > 1:
        print("ROC AUC:", roc_auc_score(y_test, preds))
    else:
        print("ROC AUC: невозможно вычислить (только один класс в тесте)")
    
    if 0 < len(X_test) <= 500:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        shap.summary_plot(shap_values, X_test, show=False)
        import matplotlib.pyplot as plt
        plt.tight_layout()
        plt.savefig(artifacts_dir / f'shap_summary_{risk_name}.png')
        plt.close()
        return explainer
    elif len(X_test) > 0:
        print("Тестовая выборка >500, SHAP пропущен, explainer сохранён.")
        return shap.TreeExplainer(model)
    return None

def build_control_charts(df, healthy_projects):
    """
    Строит control charts в более промышленном формате:
    - отдельные базовые линии для каждой стадии (Design/Testing),
    - устойчивые оценки (trimmed window по квантилям),
    - one-sided границы там, где вниз отклонение не считается риском.
    """
    healthy = df[df['project_id'].isin(healthy_projects)].copy()
    charts = {}
    metric_cfg = {
        'budget_ratio': {
            'col': 'budget_ratio',
            'one_sided': 'upper',
            'min_value': 0.0
        },
        'defects_found_mean_7d': {
            'col': 'num_defects_found_daily_mean_7d',
            'one_sided': 'upper',
            'min_value': 0.0
        },
        'test_pass_rate': {
            'col': 'test_pass_rate_daily',
            'one_sided': 'lower',
            'min_value': 0.0
        },
        'supplier_delay_mean_7d': {
            'col': 'supplier_delay_daily_mean_7d',
            'one_sided': 'upper',
            'min_value': 0.0
        }
    }

    for metric_name, cfg in metric_cfg.items():
        col = cfg['col']
        if col not in healthy.columns:
            continue

        stage_limits = {}
        for stage, stage_df in healthy.groupby('stage'):
            values = stage_df[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) < 20:
                # Для стабильных SPC-границ нужен минимум наблюдений.
                continue

            # Trimmed baseline: убираем 2.5% хвосты для устойчивости к выбросам.
            q_low, q_high = values.quantile([0.025, 0.975])
            trimmed = values[(values >= q_low) & (values <= q_high)]
            if len(trimmed) < 10:
                trimmed = values

            mean = float(trimmed.mean())
            std = float(trimmed.std())
            if std < 1e-9:
                std = 1e-9

            ucl = float(mean + 3 * std)
            lcl = float(mean - 3 * std)
            min_value = cfg.get('min_value', None)
            if min_value is not None:
                lcl = max(min_value, lcl)

            stage_limits[str(stage)] = {
                'mean': mean,
                'std': std,
                'ucl': ucl,
                'lcl': lcl,
                'n_baseline': int(len(trimmed)),
                'one_sided': cfg['one_sided']
            }

        if stage_limits:
            charts[metric_name] = {
                'column': col,
                'by_stage': stage_limits
            }

    return charts

def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_features()
    if 'valid_target' in df.columns:
        before = len(df)
        df = df[df['valid_target']].copy()
        print(f"Оставлено валидных строк для обучения: {len(df)} из {before}")

    projects = df['project_id'].unique()
    print("Доступные проекты:", projects)
    
    healthy = [p for p in projects if 'normal' in p.lower()]
    if not healthy:
        healthy = [projects[0]]
        print(f"Здоровый проект не найден, используется {healthy[0]}")
    
    risk_keywords = {
        'risk_budget_14d': 'overrun',
        'risk_defect_14d': 'avalanche',
        'risk_supplier_14d': 'delay'
    }
    models = {}
    explainers = {}
    last_X_train = None  # сохраним для feature_names
    
    for risk, keyword in risk_keywords.items():
        print(f"\n===== Обучение модели: {risk} =====")
        try:
            X_train, X_test, y_train, y_test, cat_feat = prepare_data(df, risk, keyword=keyword)
            last_X_train = X_train
            model = train_model(X_train, y_train, cat_feat)
            models[risk] = model
            explainer = evaluate_model(
                model, X_test, y_test, cat_feat, risk, artifacts_dir=ARTIFACTS_DIR
            )
            explainers[risk] = explainer
            joblib.dump(model, ARTIFACTS_DIR / f'model_{risk}.pkl')
            if explainer is not None:
                joblib.dump(explainer, ARTIFACTS_DIR / f'explainer_{risk}.pkl')
        except ValueError as e:
            print(f"Не удалось обучить модель для {risk}: {e}")
            models[risk] = None
            explainers[risk] = None
    
    charts = build_control_charts(df, healthy)
    with open(ARTIFACTS_DIR / 'control_charts.json', 'w', encoding='utf-8') as f:
        json.dump(charts, f, indent=2)
    print(f"\nControl charts сохранены в {ARTIFACTS_DIR / 'control_charts.json'}")
    
    if last_X_train is not None:
        feature_names = last_X_train.columns.tolist()
        with open(ARTIFACTS_DIR / 'feature_names.json', 'w', encoding='utf-8') as f:
            json.dump(feature_names, f)

if __name__ == "__main__":
    main()