"""Local chat assistant with optional PC access.

Runs on 127.0.0.1 only. LLM calls go to Mistral API with the key
supplied by the user (env var MISTRAL_API_KEY or typed in the UI).
Shell commands suggested by the model are executed only after an
explicit confirmation from the user in the web interface.
"""
import os
import subprocess

import requests
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder="static", static_url_path="")

API_URL = "https://api.mistral.ai/v1/chat/completions"
MODEL = os.environ.get("CHAT_MODEL", "mistral-small-latest")

SYSTEM_PROMPT = (
    "Ты — ассистент, работающий локально на компьютере пользователя. "
    "У тебя есть один инструмент: выполнение shell-команд на машине пользователя. "
    "Чтобы выполнить команду, ответь СТРОГО одним блоком кода с языком tool в таком формате:\n"
    "```tool\n{\"command\": \"<команда>\"}\n```\n"
    "В ответ на команду ты получишь её вывод в сообщении с ролью tool. "
    "Используй команды аккуратно: только чтение (ls, cat, pwd, ...) — без спроса, "
    "но всё изменяющее состояние (создание файлов, установка, удаление) — объясни "
    "перед этим, что собираешься сделать. Никогда не выполняй команды, которые могут "
    "удалить данные пользователя, без явного подтверждения. Отвечай на русском."
)


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(force=True)
    api_key = data.get("api_key") or os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        return jsonify({"error": "Не задан API-ключ. Вставь его в настройках или в переменную MISTRAL_API_KEY."}), 400

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + data.get("messages", [])
    try:
        resp = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": MODEL, "messages": messages, "temperature": 0.2},
            timeout=90,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        return jsonify({"error": f"Ошибка запроса к Mistral API: {exc}"}), 502

    return jsonify(resp.json().get("choices", [{}])[0].get("message", {}))


@app.post("/api/run")
def run():
    data = request.get_json(force=True)
    if not data.get("confirm"):
        return jsonify({"error": "Команда не подтверждена"}), 403
    command = (data.get("command") or "").strip()
    if not command:
        return jsonify({"error": "Пустая команда"}), 400

    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = proc.stdout
        if proc.stderr:
            output += ("\n[stderr]\n" + proc.stderr)
        return jsonify({"output": (output or "(нет вывода)").strip()[:20000], "code": proc.returncode})
    except subprocess.TimeoutExpired:
        return jsonify({"output": "[команда прервана по таймауту 30 с]", "code": 124})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False)
