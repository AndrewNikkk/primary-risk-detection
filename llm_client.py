import base64
import os
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import requests

try:
    from rag.retriever import retrieve_knowledge
except Exception:
    retrieve_knowledge = None


def _load_env_file() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file()


def _build_prompt(context: Dict, rag_knowledge: str = "") -> str:
    knowledge_block = (
        f"\nНормативная база и правила анализа (RAG):\n{rag_knowledge}\n"
        if rag_knowledge
        else "\nНормативная база и правила анализа (RAG): отсутствует\n"
    )
    return f"""
Ты аналитик рисков проекта РЭП.
Сформируй техническое заключение на русском языке по структуре:
1) Причинно-следственная диагностика (почему риск возник именно сейчас)
2) Корневые причины по каждому риску (budget/defect/supplier) с опорой на SHAP и метрики
3) Точечные действия на 7-14 дней, каждое действие должно быть привязано к причине

Ограничения:
- Не выдумывай данные.
- Опирайся только на переданный контекст.
- Не пиши общие фразы вроде "усилить контроль" без конкретного параметра.
- Для каждой причины укажи сигнал: признак/метрика и направление (растет/падает/выше нормы).
- Если риск низкий, объясни почему он низкий через конкретные метрики/SHAP.

Формат ответа (строго):
- Диагноз:
- Корневые причины:
  - Бюджет:
  - Дефекты:
  - Поставщик:
- Действия 7-14 дней:
  - [Причина] -> [Действие] -> [Ожидаемый эффект]

Контекст:
{context}
{knowledge_block}
""".strip()


def _verify_ssl() -> bool:
    return os.getenv("GIGACHAT_VERIFY_SSL", "true").lower() in {"1", "true", "yes"}


def _ssl_verify_option():
    ca_bundle = os.getenv("GIGACHAT_CA_BUNDLE", "").strip()
    if ca_bundle:
        return ca_bundle
    return _verify_ssl()


def _get_access_token() -> str:
    client_id = os.getenv("GIGACHAT_CLIENT_ID")
    client_secret = os.getenv("GIGACHAT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError("Нужны GIGACHAT_CLIENT_ID и GIGACHAT_CLIENT_SECRET.")

    auth_url = os.getenv("GIGACHAT_AUTH_URL", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth")
    scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
    # Поддерживаем два формата секрета:
    # 1) raw secret -> кодируем "client_id:client_secret" в base64
    # 2) уже готовый base64(client_id:secret) -> используем как есть
    auth_value = ""
    try:
        decoded_secret = base64.b64decode(client_secret).decode("utf-8", errors="ignore")
    except Exception:
        decoded_secret = ""

    if ":" in decoded_secret:
        auth_value = client_secret
    else:
        auth_value = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("utf-8")

    response = requests.post(
        auth_url,
        data={"scope": scope},
        headers={
            "Authorization": f"Basic {auth_value}",
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
        },
        timeout=30,
        verify=_ssl_verify_option(),
    )
    if response.status_code != 200:
        raise RuntimeError(f"GigaChat auth error {response.status_code}: {response.text[:300]}")

    token = response.json().get("access_token")
    if not token:
        raise RuntimeError("GigaChat не вернул access_token.")
    return token


def list_gigachat_models() -> List[str]:
    token = _get_access_token()
    models_url = os.getenv("GIGACHAT_MODELS_URL", "https://gigachat.devices.sberbank.ru/api/v1/models")
    response = requests.get(
        models_url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
        verify=_ssl_verify_option(),
    )
    if response.status_code != 200:
        raise RuntimeError(f"GigaChat models error {response.status_code}: {response.text[:300]}")

    payload = response.json()
    data = payload.get("data", payload if isinstance(payload, list) else [])
    names: List[str] = []
    for item in data:
        model_id = item.get("id")
        if model_id:
            names.append(model_id)
    return sorted(set(names))


def generate_gigachat_report(context: Dict, model: str = "GigaChat-2-Max") -> str:
    token = _get_access_token()
    chat_url = os.getenv("GIGACHAT_CHAT_URL", "https://gigachat.devices.sberbank.ru/api/v1/chat/completions")
    rag_knowledge = ""
    if retrieve_knowledge is not None:
        try:
            rag_knowledge = retrieve_knowledge(context, k=6)
        except Exception:
            rag_knowledge = ""

    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "Ты аккуратный аналитик проектных рисков. Пиши по-русски, четко и прикладно."},
            {"role": "user", "content": _build_prompt(context, rag_knowledge=rag_knowledge)},
        ],
    }
    response = requests.post(
        chat_url,
        json=payload,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        timeout=60,
        verify=_ssl_verify_option(),
    )
    if response.status_code != 200:
        raise RuntimeError(f"GigaChat API error {response.status_code}: {response.text[:300]}")

    data = response.json()
    content: Optional[str] = None
    choices = data.get("choices", [])
    if choices:
        content = choices[0].get("message", {}).get("content")
    if not content:
        raise RuntimeError("GigaChat вернул пустой ответ.")
    return content
