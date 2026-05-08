# Каталог метрик и расчетов

## Budget
- `budget_ratio = actual_budget_cum / safe_planned`.
- `safe_planned` берется как `planned_budget_cum`, но если оно `<= 0`, используется `daily_cost_planned`.
- Риск бюджета (`risk_budget_14d`) срабатывает, если в любом из следующих 14 дней отношение `actual/planned` превысило `budget_threshold` (по умолчанию 1.2).

## Defect
- `defect_backlog = cumsum(found) - cumsum(fixed)`.
- `maturity_index = cumsum(fixed) / (cumsum(found) + eps)`.
- Риск дефектов (`risk_defect_14d`) срабатывает, если среднее найденных дефектов в будущем окне 14 дней больше `defect_spike_factor * past_mean_14d` (по умолчанию фактор 2.0), и при этом `past_mean_14d > 0`.

## Supplier
- `supplier_delay_daily` и кумулятивная `supplier_delay_days_cum`.
- Риск поставщика (`risk_supplier_14d`) срабатывает, если прирост кумулятивной задержки за 14 дней больше `supplier_delay_threshold` (по умолчанию 3.0).

## SPC / Control Charts
- Карты строятся по healthy-проектам, отдельно по стадиям (`Design`/`Testing`).
- Границы: `UCL = mean + 3*std`, `LCL = mean - 3*std`.
- Для устойчивости baseline из выборки удаляются хвосты 2.5% и 97.5%.
- One-sided логика:
  - для `budget_ratio`, `defects_found_mean_7d`, `supplier_delay_mean_7d` критичен выход вверх;
  - для `test_pass_rate` критично падение вниз.
