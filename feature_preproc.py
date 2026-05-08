# features_refactored.py
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from scipy.stats import linregress


class FeatureEngineer:
    """
    Признаковая инженерия для прогноза рисков разработки РЭП.
    Генерирует ежедневные признаки и целевые метки на горизонт target_horizon.
    """

    def __init__(self,
                 window_sizes: List[int] = (7, 14, 30),
                 target_horizon: int = 14,
                 budget_threshold: float = 1.2,
                 defect_spike_factor: float = 2.0,
                 supplier_delay_threshold: float = 3.0):
        self.window_sizes = list(window_sizes)
        self.target_horizon = target_horizon
        self.budget_threshold = budget_threshold
        self.defect_spike_factor = defect_spike_factor
        self.supplier_delay_threshold = supplier_delay_threshold

    @staticmethod
    def _validate_input(df: pd.DataFrame) -> pd.DataFrame:
        required = {'project_id', 'date', 'stage', 'actual_budget_cum', 'planned_budget_cum',
                    'num_defects_found_daily', 'num_defects_fixed_daily', 'supplier_delay_days_cum',
                    'elapsed_days', 'planned_duration_days'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Входной DataFrame не содержит колонок: {missing}")
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values(by=['project_id', 'date'], inplace=True)
        return df

    @staticmethod
    def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
        def _slope(x):
            if len(x) < 2:
                return 0.0
            return linregress(np.arange(len(x)), x)[0]
        return series.rolling(window, min_periods=2).apply(_slope, raw=True)

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._validate_input(df)
        df = self._add_base_ratios(df)
        df = self._add_window_features(df)
        df = self._add_lag_features(df)
        df = self._add_derived_indicators(df)
        return df

    def _add_base_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        # Плановая дневная стоимость (защита от diff() для первого дня)
        df['daily_cost_planned'] = df.groupby('project_id')['planned_budget_cum'].diff()
        # Для первого дня используем ближайший валидный diff внутри проекта.
        df['daily_cost_planned'] = df.groupby('project_id')['daily_cost_planned'].transform(
            lambda s: s.bfill()
        )
        # Резервный путь, если весь проект некорректен: оценка от полной длительности.
        fallback = df['planned_budget_cum'] / (df['elapsed_days'].replace(0, np.nan))
        df['daily_cost_planned'] = df['daily_cost_planned'].fillna(fallback)
        df['daily_cost_planned'] = df['daily_cost_planned'].fillna(1e-6).clip(lower=1e-6)

        # Безопасное значение бюджета для расчёта ratio (без нулей)
        # Заменяем planned_budget_cum = 0 на daily_cost_planned (характерно для первого дня)
        safe_planned = df['planned_budget_cum'].where(df['planned_budget_cum'] > 0, df['daily_cost_planned'])
        safe_planned = safe_planned.replace(0, np.nan).fillna(1e-6)
        df['budget_ratio'] = df['actual_budget_cum'] / safe_planned

        # Индекс соблюдения графика
        time_ratio = df['elapsed_days'] / (df['planned_duration_days'] + 1e-9)
        df['schedule_index'] = time_ratio / (df['budget_ratio'] + 1e-9) - 1

        # Зрелость и отставание по дефектам
        cum_found = df.groupby('project_id')['num_defects_found_daily'].cumsum()
        cum_fixed = df.groupby('project_id')['num_defects_fixed_daily'].cumsum()
        df['maturity_index'] = cum_fixed / (cum_found + 1e-9)
        df['defect_backlog'] = cum_found - cum_fixed

        # Плотность запросов на изменения
        df['change_density'] = df['num_change_requests_daily'] / (df['num_defects_found_daily'] + 1)

        return df

    def _add_window_features(self, df: pd.DataFrame) -> pd.DataFrame:
        key_metrics = [
            'num_change_requests_daily', 'num_defects_found_daily',
            'num_defects_fixed_daily', 'test_pass_rate_daily',
            'supplier_delay_daily', 'complaints_count_daily',
            'daily_cost_actual'
        ]
        for col in key_metrics:
            if col not in df.columns:
                continue
            for w in self.window_sizes:
                roll = df.groupby('project_id')[col].rolling(w, min_periods=2)
                mean_s = roll.mean().reset_index(level=0, drop=True)
                std_s = roll.std().reset_index(level=0, drop=True)
                trend_s = df.groupby('project_id')[col].transform(
                    lambda x: self._rolling_slope(x, w)
                )
                df[f'{col}_mean_{w}d'] = mean_s
                df[f'{col}_std_{w}d'] = std_s
                df[f'{col}_trend_{w}d'] = trend_s
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        lag_cols = ['budget_ratio', 'maturity_index', 'defect_backlog', 'test_pass_rate_daily']
        existing = [c for c in lag_cols if c in df.columns]
        for col in existing:
            for lag in (1, 2):
                df[f'{col}_lag{lag}'] = df.groupby('project_id')[col].shift(lag)
        return df

    def _add_derived_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        for w in self.window_sizes:
            found_col = f'num_defects_found_daily_mean_{w}d'
            fixed_col = f'num_defects_fixed_daily_mean_{w}d'
            if found_col in df.columns and fixed_col in df.columns:
                df[f'defect_resolution_ratio_{w}d'] = (
                    df[fixed_col] / (df[found_col] + 1e-9)
                )
        return df

    def label_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Добавляет бинарные метки рисков и флаг валидности цели."""
        df = self._validate_input(df)
        H = self.target_horizon
        gp = df.groupby('project_id')

        # Флаг: можно ли вычислить будущее окно (не за границей проекта)
        max_date = gp['date'].transform('max')
        df['valid_target'] = (df['date'] + pd.Timedelta(days=H) <= max_date).astype(bool)

        # Бюджетный риск: проверка превышения порога в любой из H будущих дней
        # Используем безопасный бюджетный соотношение
        safe_planned = df['planned_budget_cum'].where(df['planned_budget_cum'] > 0, df['daily_cost_planned'])
        safe_planned = safe_planned.replace(0, np.nan).fillna(1e-6)
        budget_ratio = df['actual_budget_cum'] / safe_planned  # совпадает с признаком budget_ratio

        future_ratios = pd.DataFrame({
            f'budget_shift_{k}': (
                gp['actual_budget_cum'].shift(-k) /
                (gp['planned_budget_cum'].shift(-k).where(
                    gp['planned_budget_cum'].shift(-k) > 0,
                    gp['daily_cost_planned'].shift(-k)
                ).replace(0, np.nan).fillna(1e-6))
            )
            for k in range(1, H + 1)
        })
        df['risk_budget_14d'] = (future_ratios > self.budget_threshold).any(axis=1).astype(int)
        # Для невалидных строк (конец проекта) метка будет 0 (но они будут отфильтрованы по valid_target)

        # Дефектный риск: среднее дефектов за будущее H > фактор * среднее за прошлое H
        defect_col = 'num_defects_found_daily'
        past_mean = gp[defect_col].transform(
            lambda x: x.rolling(H, min_periods=1).mean().shift(1)
        )
        cum_def = gp[defect_col].cumsum()
        future_sum = (cum_def.shift(-H) - cum_def).fillna(0)
        future_mean = future_sum / H
        df['risk_defect_14d'] = (
            (future_mean > self.defect_spike_factor * past_mean) & (past_mean > 0)
        ).astype(int)

        # Риск поставщика: прирост кумулятивной задержки > порога
        supplier_cum = 'supplier_delay_days_cum'
        delay_now = df[supplier_cum]
        delay_future = gp[supplier_cum].shift(-H)
        delta = (delay_future - delay_now).fillna(0)
        df['risk_supplier_14d'] = (delta > self.supplier_delay_threshold).astype(int)

        # Комбинация
        df['risk_any_14d'] = (df['risk_budget_14d'] | df['risk_defect_14d'] | df['risk_supplier_14d']).astype(int)

        return df

    def fit_transform(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        df = self.build_features(raw_df)
        df = self.label_targets(df)
        return df


if __name__ == "__main__":
    import os
    from pathlib import Path

    samples_dir = Path(__file__).resolve().parent / "data" / "samples"
    files = sorted(samples_dir.glob("synthetic_project_*.csv"))
    if not files:
        files = sorted(Path(".").glob("synthetic_project_*.csv"))
    if not files:
        print("CSV файлы проектов не найдены. Сначала запустите генератор (python generator.py).")
        exit(1)

    dfs = []
    for f in files:
        f = str(f)
        # Извлекаем имя сценария из имени файла (например, synthetic_project_REP-001_normal.csv -> normal)
        base = os.path.splitext(os.path.basename(f))[0]  # synthetic_project_REP-001_normal
        parts = base.split('_')
        # Ожидаем формат synthetic_project_REP-001_SCENARIO
        scenario = parts[-1] if len(parts) >= 4 else "unknown"
        df = pd.read_csv(f)
        # Назначаем уникальный project_id, чтобы разные сценарии не склеивались
        df['project_id'] = f"REP-001_{scenario}"
        dfs.append(df)

    all_data = pd.concat(dfs, ignore_index=True)
    print(f"Загружено {len(all_data)} записей из {len(files)} файлов")

    fe = FeatureEngineer(window_sizes=[7, 14, 30], target_horizon=14)
    result = fe.fit_transform(all_data)

    # Сохраняем полный файл (можно будет отфильтровать valid_target при обучении)
    result.to_csv('features.csv', index=False)
    print(f"Признаки сохранены в features.csv, строк: {len(result)}, столбцов: {len(result.columns)}")
    print("Пример целевых меток (с флагом valid_target):")
    target_cols = ['project_id', 'date', 'stage', 'risk_budget_14d', 'risk_defect_14d',
                   'risk_supplier_14d', 'risk_any_14d', 'valid_target']
    print(result[target_cols].tail(10))

    # Покажем распределение валидных меток
    valid = result[result['valid_target']]
    print(f"\nРаспределение меток на валидных данных ({len(valid)} строк):")
    for col in ['risk_budget_14d', 'risk_defect_14d', 'risk_supplier_14d', 'risk_any_14d']:
        print(f"{col}: {valid[col].value_counts().to_dict()}")