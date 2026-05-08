import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple, Optional

SAMPLES_DIR = Path(__file__).resolve().parent / "data" / "samples"


class REPDataGenerator:
    """
    Генератор синтетических временных рядов для проекта радиоэлектронной промышленности.
    Этапы: Design → Testing. Поддерживает сценарии рисков:
    budget_overrun, budget_collapse, defect_avalanche, supplier_delay.
    """

    COMPONENT_TYPES = ['FPGA', 'Power_Module', 'RF_Chain', 'Processor']
    COMPONENT_PROBS = [0.35, 0.3, 0.2, 0.15]
    SUPPLIER_CATEGORIES = ['trusted', 'new', 'risky']
    SUPPLIER_PROBS = [0.6, 0.25, 0.15]

    DESIGN_BUDGET = 5_000_000       # руб.
    TESTING_BUDGET = 3_000_000

    def __init__(self, project_id: str, start_date: str = "2025-01-06",
                 design_days: int = 60, testing_days: int = 50,
                 risk_scenario: Optional[str] = None, seed: int = 42):
        self.project_id = project_id
        self.start_date = datetime.strptime(start_date, "%Y-%m-%d")
        self.design_days = design_days
        self.testing_days = testing_days
        self.risk_scenario = risk_scenario
        self.rng = np.random.default_rng(seed)

        valid = {None, 'budget_overrun', 'budget_collapse', 'defect_avalanche', 'supplier_delay'}
        if risk_scenario not in valid:
            raise ValueError(f"risk_scenario должен быть одним из {valid}")

    # ------------------------------------------------------------------ #
    #  Внутренние утилиты                                                 #
    # ------------------------------------------------------------------ #
    def _make_date_range(self, start_offset: int, days: int):
        base = self.start_date + timedelta(days=start_offset)
        return [base + timedelta(days=i) for i in range(days)]

    def _generate_daily_costs(self, planned_budget: float, days: int,
                              noise_pct: float) -> Tuple[float, np.ndarray, np.ndarray]:
        planned_daily = planned_budget / days
        actual_daily = planned_daily + self.rng.normal(0, planned_daily * noise_pct, days)
        actual_daily = np.clip(actual_daily, 0, None)
        planned_cum = np.linspace(0, planned_budget, days)
        return planned_daily, actual_daily, planned_cum

    def _add_common_fields(self, df: pd.DataFrame, days: int) -> pd.DataFrame:
        df['component_type'] = self.rng.choice(self.COMPONENT_TYPES, size=days,
                                              p=self.COMPONENT_PROBS)
        df['supplier_category'] = self.rng.choice(self.SUPPLIER_CATEGORIES, size=days,
                                                  p=self.SUPPLIER_PROBS)
        df['complaints_count_daily'] = self.rng.poisson(0.05, days)
        return df

    # ------------------------------------------------------------------ #
    #  Генерация этапов                                                   #
    # ------------------------------------------------------------------ #
    def _base_stage(self, stage: str, days: int, planned_budget: float,
                    start_offset: int, initial_cum_actual: float = 0.0,
                    change_lam_base: float = 3.0, change_slope: float = 0.02,
                    defect_curve: Optional[np.ndarray] = None,
                    supplier_lam: float = 0.1,
                    test_pass_curve: Optional[np.ndarray] = None) -> pd.DataFrame:
        t = np.arange(days)

        # Затраты
        _, daily_cost, planned_cum_base = self._generate_daily_costs(
            planned_budget, days, noise_pct=0.05 if stage == 'Design' else 0.07
        )
        actual_cum = initial_cum_actual + np.cumsum(daily_cost)
        planned_cum = planned_cum_base + initial_cum_actual

        # Изменения требований
        change_rate = change_lam_base - change_slope * t
        change_requests = self.rng.poisson(np.clip(change_rate, 0.5, None))

        # Дефекты
        if defect_curve is not None:
            defects_found = self.rng.poisson(np.clip(defect_curve, 0.5, None))
        else:
            defects_found = np.zeros(days, dtype=int)

        if stage == 'Design':
            fix_ratio = np.clip(0.7 + self.rng.normal(0, 0.05, days), 0.3, 0.95)
        else:
            fix_ratio = np.clip(0.6 + 0.005 * t + self.rng.normal(0, 0.08, days), 0.3, 0.9)
        defects_fixed = np.round(defects_found * fix_ratio).astype(int)

        # Задержки поставщиков (теперь float для совместимости с exponential)
        supplier_daily = self.rng.poisson(supplier_lam, days).astype(float)
        supplier_cum = np.cumsum(supplier_daily)

        # Прохождение тестов
        if test_pass_curve is not None:
            test_pass = test_pass_curve + self.rng.normal(0, 0.03, days)
            test_pass = np.clip(test_pass, 0, 1)
        else:
            test_pass = np.full(days, np.nan)

        df = pd.DataFrame({
            'date': self._make_date_range(start_offset, days),
            'stage': stage,
            'project_id': self.project_id,
            'planned_budget_cum': planned_cum,
            'actual_budget_cum': actual_cum,
            'daily_cost_actual': daily_cost,
            'planned_duration_days': days,
            'elapsed_days': t + 1,
            'num_change_requests_daily': change_requests,
            'num_defects_found_daily': defects_found,
            'num_defects_fixed_daily': defects_fixed,
            'supplier_delay_daily': supplier_daily,
            'supplier_delay_days_cum': supplier_cum,
            'test_pass_rate_daily': test_pass,
        })
        self._add_common_fields(df, days)
        return df

    def _base_design(self) -> pd.DataFrame:
        t = np.arange(self.design_days)
        defect_curve = 1 + t * 0.08
        return self._base_stage(
            stage='Design',
            days=self.design_days,
            planned_budget=self.DESIGN_BUDGET,
            start_offset=0,
            change_lam_base=3.0,
            change_slope=0.02,
            defect_curve=defect_curve,
            supplier_lam=0.1,
            test_pass_curve=None
        )

    def _base_testing(self, prev_actual_cum: float, open_defects: int) -> pd.DataFrame:
        t = np.arange(self.testing_days)
        peak_day = self.testing_days * 0.3
        defect_curve = 10 * np.exp(-0.03 * (t - peak_day)**2) + 2

        if open_defects > 0 and self.testing_days > 0:
            background = (open_defects / self.testing_days) * np.exp(-0.01 * t)
            defect_curve = defect_curve + background

        test_pass_curve = 0.5 + 0.4 * (t / self.testing_days)

        return self._base_stage(
            stage='Testing',
            days=self.testing_days,
            planned_budget=self.TESTING_BUDGET,
            start_offset=self.design_days,
            initial_cum_actual=prev_actual_cum,
            change_lam_base=0.5,
            change_slope=0.0,
            defect_curve=defect_curve,
            supplier_lam=0.2,
            test_pass_curve=test_pass_curve
        )

    # ------------------------------------------------------------------ #
    #  Применение рисков                                                  #
    # ------------------------------------------------------------------ #
    def _apply_risk_scenario(self, df_design: pd.DataFrame,
                             df_testing: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.risk_scenario == 'budget_overrun':
            mask_d = (df_design['elapsed_days'] >= 20) & (df_design['elapsed_days'] <= 40)
            if mask_d.any():
                extra_factor = np.linspace(0, 0.40, mask_d.sum())
                df_design.loc[mask_d, 'daily_cost_actual'] *= (1 + extra_factor)

            mask_t = (df_testing['elapsed_days'] >= 10) & (df_testing['elapsed_days'] <= 30)
            if mask_t.any():
                extra_factor_t = np.linspace(0, 0.30, mask_t.sum())
                df_testing.loc[mask_t, 'daily_cost_actual'] *= (1 + extra_factor_t)

        elif self.risk_scenario == 'budget_collapse':
            # Гарантированный срыв по бюджету:
            # 1) В Design резко увеличиваем дневные затраты после 2-й недели
            # 2) В Testing поддерживаем перерасход повышенным фоном
            mask_d = df_design['elapsed_days'] >= 15
            if mask_d.any():
                ramp_d = np.linspace(0.35, 0.95, mask_d.sum())
                df_design.loc[mask_d, 'daily_cost_actual'] *= (1 + ramp_d)

            mask_t = df_testing['elapsed_days'] >= 1
            if mask_t.any():
                ramp_t = np.linspace(0.20, 0.70, mask_t.sum())
                df_testing.loc[mask_t, 'daily_cost_actual'] *= (1 + ramp_t)

            # Дополнительный фиксированный перерасход в конце проекта
            tail_t = df_testing['elapsed_days'] >= int(self.testing_days * 0.6)
            if tail_t.any():
                df_testing.loc[tail_t, 'daily_cost_actual'] += (
                    self.TESTING_BUDGET / self.testing_days * 0.4
                )

        elif self.risk_scenario == 'defect_avalanche':
            mask = df_testing['elapsed_days'] >= 15
            if mask.any():
                df_testing.loc[mask, 'num_defects_found_daily'] = (
                    df_testing.loc[mask, 'num_defects_found_daily'] * 2 +
                    self.rng.poisson(3, mask.sum())
                )
                df_testing.loc[mask, 'test_pass_rate_daily'] -= 0.15
                df_testing['test_pass_rate_daily'] = df_testing['test_pass_rate_daily'].clip(0, 1)

            mask_d = df_design['elapsed_days'] > 40
            if mask_d.any():
                df_design.loc[mask_d, 'num_defects_found_daily'] = (
                    df_design.loc[mask_d, 'num_defects_found_daily'] * 1.2
                ).astype(int)

        elif self.risk_scenario == 'supplier_delay':
            mask_d = (df_design['supplier_category'] == 'risky') & (df_design['elapsed_days'] > 30)
            if mask_d.any():
                df_design.loc[mask_d, 'supplier_delay_daily'] += self.rng.exponential(2, mask_d.sum())
            mask_t = df_testing['supplier_category'] == 'risky'
            if mask_t.any():
                df_testing.loc[mask_t, 'supplier_delay_daily'] += self.rng.exponential(1.5, mask_t.sum())

        # Пересчёт кумулятивных показателей
        def _recompute_cumulative(df: pd.DataFrame, initial_budget: float = 0.0,
                                  initial_supplier: float = 0.0) -> pd.DataFrame:
            df['actual_budget_cum'] = initial_budget + df['daily_cost_actual'].cumsum()
            df['supplier_delay_days_cum'] = initial_supplier + df['supplier_delay_daily'].cumsum()
            return df

        # Design: начальные остатки 0
        df_design = _recompute_cumulative(df_design, 0.0, 0.0)
        # Testing: продолжаем от итогов Design
        prev_actual = df_design['actual_budget_cum'].iloc[-1]
        prev_supplier = df_design['supplier_delay_days_cum'].iloc[-1]
        df_testing = _recompute_cumulative(df_testing, prev_actual, prev_supplier)

        return df_design, df_testing

    # ------------------------------------------------------------------ #
    #  Публичный метод                                                    #
    # ------------------------------------------------------------------ #
    def generate(self) -> pd.DataFrame:
        df_design = self._base_design()
        df_testing = self._base_testing(
            prev_actual_cum=df_design['actual_budget_cum'].iloc[-1],
            open_defects=int(df_design['num_defects_found_daily'].sum() -
                             df_design['num_defects_fixed_daily'].sum())
        )

        if self.risk_scenario is not None:
            df_design, df_testing = self._apply_risk_scenario(df_design, df_testing)

        df_full = pd.concat([df_design, df_testing], ignore_index=True)

        money_cols = ['planned_budget_cum', 'actual_budget_cum', 'daily_cost_actual']
        df_full[money_cols] = df_full[money_cols].round(2)

        ordered_cols = [
            'date', 'stage', 'project_id', 'elapsed_days', 'planned_duration_days',
            'planned_budget_cum', 'actual_budget_cum', 'daily_cost_actual',
            'num_change_requests_daily', 'num_defects_found_daily', 'num_defects_fixed_daily',
            'test_pass_rate_daily', 'supplier_delay_daily', 'supplier_delay_days_cum',
            'complaints_count_daily', 'component_type', 'supplier_category'
        ]
        return df_full[ordered_cols]


if __name__ == "__main__":
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for scenario in [None, 'budget_overrun', 'budget_collapse', 'defect_avalanche', 'supplier_delay']:
        gen = REPDataGenerator(project_id='REP-003', risk_scenario=scenario)
        data = gen.generate()
        fname = SAMPLES_DIR / f'synthetic_project_REP-003_{scenario or "normal"}.csv'
        data.to_csv(fname, index=False)
        print(f'{fname} сохранён ({len(data)} записей)')
        print(data.head(3), '\n')