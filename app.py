# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import shap
from feature_preproc import FeatureEngineer  # используем ваш модуль признаков
from llm_client import generate_gigachat_report
from paths import ARTIFACTS_DIR

st.set_page_config(page_title="Прогноз рисков РЭП", layout="wide")

if not (ARTIFACTS_DIR / "model_risk_budget_14d.pkl").exists():
    st.error(
        f"Нет артефактов в `{ARTIFACTS_DIR}`. Сначала выполните: "
        "`python feature_preproc.py` → `python model.py`."
    )
    st.stop()

# ---------------- Загрузка артефактов ----------------
@st.cache_resource
def load_artifacts():
    models = {}
    explainers = {}
    for risk in ['risk_budget_14d', 'risk_defect_14d', 'risk_supplier_14d']:
        models[risk] = joblib.load(ARTIFACTS_DIR / f'model_{risk}.pkl')
        try:
            explainers[risk] = joblib.load(ARTIFACTS_DIR / f'explainer_{risk}.pkl')
        except Exception:
            explainers[risk] = None
    with open(ARTIFACTS_DIR / 'control_charts.json', encoding='utf-8') as f:
        control_charts = json.load(f)
    with open(ARTIFACTS_DIR / 'feature_names.json', encoding='utf-8') as f:
        feature_names = json.load(f)
    return models, explainers, control_charts, feature_names

models, explainers, control_charts, feature_names = load_artifacts()

st.markdown(
    """
    <style>
    .main {background-color: #f6f8fb;}
    .block-container {padding-top: 1.4rem; padding-bottom: 2.0rem;}
    h1, h2, h3 {color: #0f172a;}
    .stMetric {background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.6rem;}
    [data-testid="stMetricLabel"] {color: #334155 !important;}
    [data-testid="stMetricValue"] {color: #0f172a !important; font-weight: 700;}
    [data-testid="stMetricDelta"] {color: #475569 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Прогноз рисков проекта РЭП")
st.caption("Production dashboard: прогноз вероятности рисков на горизонте 14 дней")

# ---------------- Боковая панель: загрузка данных ----------------
st.sidebar.header("Данные проекта")
st.sidebar.header("LLM (GigaChat)")
gigachat_model = st.sidebar.text_input("Модель GigaChat", value="GigaChat-2-Max")
uploaded_file = st.sidebar.file_uploader("Загрузите производственный CSV", type=["csv"])
if not uploaded_file:
    st.info("Загрузите CSV с ежедневными метриками проекта.")
    st.stop()
raw_df = pd.read_csv(uploaded_file)

# ---------------- Признаки и прогноз ----------------
st.header("Предобработка и признаки")
# Инициализируем FeatureEngineer на всём датафрейме
engine = FeatureEngineer()
features_df = engine.build_features(raw_df)

# Для прогноза по горизонту 14 дней не используем последние 14 дней ряда:
# для них будущий горизонт неполный, и прогнозы становятся менее информативными.
if len(features_df) == 0:
    st.error("Датафрейм пуст после расчёта признаков.")
    st.stop()

lookahead_days = 14
warmup_days = 14
effective_df = features_df.iloc[:-lookahead_days].copy() if len(features_df) > lookahead_days else features_df.copy()
if 'elapsed_days' in effective_df.columns:
    effective_df = effective_df[effective_df['elapsed_days'] >= warmup_days].copy()
if len(effective_df) == 0:
    st.error("Недостаточно данных для прогноза: нужна история не менее 14 дней и запас 14 дней вперёд.")
    st.stop()

latest = features_df.tail(1).copy()
st.caption("Прогноз строится по последнему доступному срезу.")

st.write(f"Анализируемый срез: **{latest['date'].iloc[0].strftime('%Y-%m-%d')}**, стадия: **{latest['stage'].iloc[0]}**")

# Убедимся, что порядок и состав признаков соответствуют обучению
model_feature_names = feature_names  # из JSON
# Оставляем только признаки, которые были при обучении (столбцы, кроме date и project_id)
missing_features = [c for c in model_feature_names if c not in latest.columns]
if missing_features:
    st.error(
        "Невозможно сделать прогноз: во входных данных нет части признаков, ожидаемых моделью. "
        "Пересоберите pipeline: generator.py -> feature_preproc.py -> model.py"
    )
    st.code("\n".join(missing_features[:20]) + ("\n..." if len(missing_features) > 20 else ""))
    st.stop()
X_latest = latest[model_feature_names].copy()
# Приводим типы категориальных колонок к строке, если нужно
cat_cols = ['stage', 'component_type', 'supplier_category', 'project_id']
for col in cat_cols:
    if col in X_latest.columns:
        X_latest[col] = X_latest[col].astype(str)

# Прогноз для каждого риска
st.header("Вероятности рисков")
probas = {}
for risk in ['risk_budget_14d', 'risk_defect_14d', 'risk_supplier_14d']:
    proba = models[risk].predict_proba(X_latest)[0, 1]
    probas[risk] = proba

col1, col2, col3 = st.columns(3)
col1.metric("Бюджетный риск", f"{probas['risk_budget_14d']:.1%}")
col2.metric("Дефектный риск", f"{probas['risk_defect_14d']:.1%}")
col3.metric("Риск поставщика", f"{probas['risk_supplier_14d']:.1%}")

# ---------------- Контрольные карты (детерминированные сигналы) ----------------
st.header("Контрольные карты (SPC)")
SPC_LABELS = {
    'budget_ratio': 'Отношение факт/план по бюджету',
    'defects_found_mean_7d': 'Дефекты (среднее за 7 дней)',
    'test_pass_rate': 'Доля прохождения тестов',
    'supplier_delay_mean_7d': 'Задержки поставщика (среднее за 7 дней)',
}
selected_metric = st.selectbox(
    "Метрика для карты",
    list(control_charts.keys()),
    format_func=lambda k: SPC_LABELS.get(k, k),
)
metric_info = control_charts[selected_metric]
metric_col = metric_info.get("column")
current_stage = str(latest['stage'].iloc[0]) if 'stage' in latest.columns else None
stage_limits = metric_info.get("by_stage", {}).get(current_stage) if current_stage else None

if metric_col in features_df.columns and stage_limits:
    stage_series = features_df[features_df['stage'].astype(str) == current_stage].copy()
    with plt.rc_context({'font.size': 11, 'axes.titlesize': 13}):
        fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120, facecolor='#fafafa')
        ax.set_facecolor('#fafafa')

        dates = pd.to_datetime(stage_series['date'])
        y = pd.to_numeric(stage_series[metric_col], errors='coerce')
        mean_v = float(stage_limits['mean'])
        ucl = float(stage_limits['ucl'])
        lcl = float(stage_limits['lcl'])
        one_sided = stage_limits.get('one_sided', 'upper')
        y_valid = y[np.isfinite(y)]

        # Зона между границами (лёгкая подсветка)
        if len(y_valid) > 0:
            y_lo, y_hi = float(y_valid.min()), float(y_valid.max())
        else:
            y_lo, y_hi = lcl, ucl
        y_min = min(y_lo, lcl, mean_v)
        y_max = max(y_hi, ucl, mean_v)
        pad = (y_max - y_min) * 0.08 + 1e-9
        ax.set_ylim(y_min - pad, y_max + pad)
        lo_span, hi_span = (lcl, ucl) if lcl <= ucl else (ucl, lcl)
        ax.axhspan(lo_span, hi_span, facecolor='#e8f4ea', edgecolor='none', zorder=0, alpha=0.85)

        ax.axhline(ucl, color='#c0392b', linestyle='--', linewidth=1.2, label='UCL', zorder=1)
        ax.axhline(mean_v, color='#27ae60', linestyle='-', linewidth=1.5, label='Центральная линия (среднее)', zorder=1)
        if one_sided != 'upper' or lcl > 0:
            ax.axhline(lcl, color='#c0392b', linestyle='--', linewidth=1.2, label='LCL', zorder=1)

        ax.plot(
            dates, y,
            color='#2980b9', linewidth=2.0, marker='o', markersize=3,
            markerfacecolor='white', markeredgewidth=1.2, markeredgecolor='#2980b9',
            label='Факт', zorder=3,
        )

        title = SPC_LABELS.get(selected_metric, selected_metric)
        ax.set_title(title, fontweight='600', pad=12, color='#2c3e50')
        ax.set_xlabel('Дата', color='#5d6d7e')
        ax.set_ylabel('Значение', color='#5d6d7e')
        ax.grid(True, linestyle='-', alpha=0.35, color='#bdc3c7')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#bdc3c7')
        ax.spines['bottom'].set_color('#bdc3c7')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, ha='center')

        ax.legend(
            loc='upper left', frameon=True, fancybox=True, shadow=False,
            framealpha=0.95, edgecolor='#dfe6e9', fontsize=9,
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        f"База SPC: healthy-проекты, стадия={current_stage}, n={stage_limits.get('n_baseline', 0)}. "
        f"one-sided={one_sided}, σ≈{stage_limits.get('std', 0):.4g}, UCL={ucl:.4g}, LCL={lcl:.4g}, μ={mean_v:.4g}."
    )
else:
    st.warning(
        f"Недостаточно baseline-данных для метрики `{selected_metric}` на стадии `{current_stage}` "
        "или метрика отсутствует во входных данных."
    )

# ---------------- SHAP-объяснения ----------------
st.header("Объяснение прогноза (SHAP)")
selected_risk = st.selectbox("Выберите риск для объяснения", 
                              ['risk_budget_14d', 'risk_defect_14d', 'risk_supplier_14d'])
explainer = explainers.get(selected_risk)
top_feature = None
top_impact = None
if explainer is not None and len(X_latest) > 0:
    shap_values = explainer.shap_values(X_latest)
    # Визуализация waterfall для одного наблюдения
    fig2, ax2 = plt.subplots()
    shap.waterfall_plot(shap.Explanation(values=shap_values[0],
                                        base_values=explainer.expected_value,
                                        data=X_latest.iloc[0],
                                        feature_names=X_latest.columns.tolist()))
    st.pyplot(fig2)
    # Текстовое резюме
    top_feature_idx = np.argmax(np.abs(shap_values[0]))
    top_feature = X_latest.columns[top_feature_idx]
    top_impact = float(shap_values[0][top_feature_idx])
    st.markdown(f"**Основной фактор:** `{top_feature}` (вклад {top_impact:.3f})")
else:
    st.info("SHAP-объяснитель недоступен для этого риска.")

# ---------------- Текстовая интерпретация (шаблон) ----------------
st.header("Текстовое заключение")
def generate_text_explanation(probas, top_feature=None):
    text = "Анализ текущего состояния проекта:\n\n"
    if probas['risk_budget_14d'] > 0.3:
        text += f"- ⚠️ **Бюджетный риск** ({probas['risk_budget_14d']:.0%}): вероятно превышение бюджета. "
        if top_feature and 'budget' in top_feature:
            text += f"Основной фактор: {top_feature}."
        text += "\n"
    if probas['risk_defect_14d'] > 0.3:
        text += f"- ⚠️ **Риск дефектов** ({probas['risk_defect_14d']:.0%}): ожидается рост числа дефектов. "
        if top_feature and 'defect' in top_feature:
            text += f"Основной фактор: {top_feature}."
        text += "\n"
    if probas['risk_supplier_14d'] > 0.3:
        text += f"- ⚠️ **Риск задержки поставщика** ({probas['risk_supplier_14d']:.0%}): возможны задержки компонентов. "
        if top_feature and 'supplier' in top_feature:
            text += f"Основной фактор: {top_feature}."
        text += "\n"
    if all(p < 0.3 for p in probas.values()):
        text += "✅ Значимых рисков не обнаружено.\n"
    text += "\nРекомендуется мониторинг в течение 14 дней."
    return text

st.write(generate_text_explanation(probas))

if st.button("Сгенерировать заключение через GigaChat"):
    latest_row = latest.iloc[0]
    core_metrics = {
        "budget_ratio": float(latest_row["budget_ratio"]) if "budget_ratio" in latest.columns else None,
        "schedule_index": float(latest_row["schedule_index"]) if "schedule_index" in latest.columns else None,
        "defect_backlog": float(latest_row["defect_backlog"]) if "defect_backlog" in latest.columns else None,
        "test_pass_rate_daily": float(latest_row["test_pass_rate_daily"]) if "test_pass_rate_daily" in latest.columns else None,
        "supplier_delay_daily": float(latest_row["supplier_delay_daily"]) if "supplier_delay_daily" in latest.columns else None,
        "supplier_delay_days_cum": float(latest_row["supplier_delay_days_cum"]) if "supplier_delay_days_cum" in latest.columns else None,
        "num_defects_found_daily": float(latest_row["num_defects_found_daily"]) if "num_defects_found_daily" in latest.columns else None,
        "num_defects_fixed_daily": float(latest_row["num_defects_fixed_daily"]) if "num_defects_fixed_daily" in latest.columns else None,
    }

    # Краткая динамика последних 14 дней для причинно-следственного анализа
    history = features_df.tail(14).copy()
    trend_metrics = {}
    trend_cols = [
        "budget_ratio",
        "defect_backlog",
        "test_pass_rate_daily",
        "supplier_delay_daily",
        "num_defects_found_daily",
        "num_defects_fixed_daily",
    ]
    for col in trend_cols:
        if col in history.columns:
            series = pd.to_numeric(history[col], errors="coerce").dropna()
            if len(series) >= 2:
                trend_metrics[col] = {
                    "last": float(series.iloc[-1]),
                    "mean_14d": float(series.mean()),
                    "delta_14d": float(series.iloc[-1] - series.iloc[0]),
                }

    # Top-факторы по каждому риску, чтобы LLM объяснял причину, а не общие фразы
    shap_root_causes = {}
    for risk_name, explainer_obj in explainers.items():
        if explainer_obj is None:
            continue
        try:
            risk_shap = explainer_obj.shap_values(X_latest)[0]
            pairs = list(zip(X_latest.columns.tolist(), risk_shap))
            pairs_sorted = sorted(pairs, key=lambda x: abs(float(x[1])), reverse=True)[:5]
            shap_root_causes[risk_name] = [
                {"feature": name, "impact": float(value)}
                for name, value in pairs_sorted
            ]
        except Exception:
            continue

    llm_context = {
        "slice_date": latest['date'].iloc[0].strftime('%Y-%m-%d'),
        "stage": str(latest['stage'].iloc[0]),
        "probabilities": {k: float(v) for k, v in probas.items()},
        "selected_risk_for_explanation": selected_risk,
        "top_feature": top_feature,
        "top_feature_impact": top_impact,
        "core_metrics": core_metrics,
        "trend_metrics_14d": trend_metrics,
        "root_causes_by_risk_from_shap": shap_root_causes,
    }
    try:
        with st.spinner("GigaChat анализирует текущий срез..."):
            llm_text = generate_gigachat_report(llm_context, model=gigachat_model.strip() or "GigaChat-2-Max")
        st.subheader("Заключение GigaChat")
        st.write(llm_text)
    except Exception as e:
        st.error(
            "Не удалось получить ответ от GigaChat. "
            "Проверьте переменные GIGACHAT_CLIENT_ID/GIGACHAT_CLIENT_SECRET и имя модели."
        )
        st.caption(str(e))

st.sidebar.markdown("---")
st.sidebar.info("Production dashboard для превентивного контроля рисков РЭП.")