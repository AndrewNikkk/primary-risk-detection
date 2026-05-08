# REP Risk Forecast

Превентивное прогнозирование рисков проекта РЭП на горизонте 14 дней: признаки, CatBoost, Streamlit, SHAP, SPC и RAG-подсказки для GigaChat.

## Структура репозитория

```
├── app.py                 # Streamlit UI
├── model.py               # Обучение CatBoost, SPC
├── paths.py               # PROJECT_ROOT, ARTIFACTS_DIR, DATA_SAMPLES_DIR
├── feature_preproc.py     # Признаки и метки
├── generator.py           # Синтетические CSV в data/samples/
├── llm_client.py          # GigaChat + RAG в промпте
├── rag/
│   ├── retriever.py       # FAISS + GigaChatEmbeddings
│   └── knowledge/         # Markdown-база для RAG
├── data/samples/          # Примеры сырых рядов (после generator.py)
├── artifacts/             # После model.py: модели, explainers, JSON, SHAP PNG (не в git)
├── requirements.txt
├── .env.example           # Шаблон секретов (скопировать в .env)
└── .gitignore             # Артефакты и секреты не в git
```

Сгенерированные файлы: `features.csv` в корне и всё содержимое `artifacts/` в репозиторий не кладутся — их получают локально после обучения (`python model.py`).

## Быстрый старт

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Заполните .env своими ключами GigaChat (не коммитьте .env)
```

## Порядок пайплайна

```powershell
python generator.py
python feature_preproc.py
python model.py
streamlit run app.py
```

Артефакты после `model.py` лежат в каталоге **`artifacts/`** (модели, explainers, `control_charts.json`, `feature_names.json`, опционально `shap_summary_*.png`). Старые файлы в корне проекта можно удалить после переобучения.

В UI загрузите CSV с той же схемой колонок, что и файлы в `data/samples/`, либо экспортируйте один из них.

## Переменные окружения

См. `.env.example`. Кратко:

- `GIGACHAT_CLIENT_ID` / `GIGACHAT_CLIENT_SECRET` — для чата в `llm_client.py`.
- `GIGACHAT_CREDENTIALS` — для RAG (`GigaChatEmbeddings`); без него retrieval не поднимется.
- `GIGACHAT_SCOPE`, `GIGACHAT_VERIFY_SSL`, при необходимости `GIGACHAT_CA_BUNDLE`.

## RAG

База знаний: `rag/knowledge/*.md` (метрики, playbook, SOP, формат ответа). При нажатии «Сгенерировать заключение через GigaChat» релевантные фрагменты подмешиваются в промпт.

Стек: `langchain-gigachat` (`GigaChatEmbeddings`) + `FAISS`. Индекс строится при первом запросе к LLM (ленивая инициализация в процессе приложения).

## Пуш в репозиторий

- Убедитесь, что не коммитите `.env` и артефакты обучения (они в `.gitignore`).
- Если секреты когда-либо попадали в git — удалите их из истории и перевыпустите ключи.
- Примеры данных лежат в `data/samples/`; при необходимости обновите их командой `python generator.py`.

## Замечания

- Несовпадение признаков в UI: заново выполните `feature_preproc.py` → `model.py`.
- Проблемы с SSL к API Сбера: включите проверку и укажите `GIGACHAT_CA_BUNDLE` согласно документации GigaChat.
