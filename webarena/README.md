# WebArena — отдельная папка, MiniWob не трогаем

## Структура

```
C:\DIPLOM\webagent_rl_plus\              ← репо (MiniWob UNTOUCHED)
│
├── train_miniwob.py                      ← как было
├── webagent_rl_plus/                     ← общий пакет
│   ├── env/
│   │   ├── browser_env.py               ← ДОБАВИТЬ (один файл)
│   │   └── webarena_env.py              ← ДОБАВИТЬ (один файл)
│   └── [всё остальное без изменений]
│
└── webarena/                             ← ВСЯ ЭТА ПАПКА — НОВАЯ
    ├── Dockerfile
    ├── docker-compose.yml
    ├── entrypoint.sh
    ├── requirements.txt
    ├── smoke_test.py
    ├── train_webarena.py
    ├── eval_webarena.py
    ├── config/
    │   └── webarena.yaml
    ├── checkpoints/                      ← создаётся автоматически
    └── outputs/                          ← создаётся автоматически
```

## Что добавляется в общий пакет (2 файла)

1. `webagent_rl_plus/env/browser_env.py` — константы ACTION_CLICK/TYPE/SCROLL.
   MiniWob их определяет inline в train_miniwob.py:290, этот файл его не трогает.

2. `webagent_rl_plus/env/webarena_env.py` — WebArena adapter (WebArenaAdapter,
   extract_bg_elements, build_webarena_task_pool). Новый файл, ничего не заменяет.

## Команды (из папки webarena/)

```powershell
cd C:\DIPLOM\webagent_rl_plus\webarena

# 1. Сборка образа
docker compose build agent

# 2. Smoke test
docker compose run --rm agent python smoke_test.py

# 3. Интерактивный шелл (отладка)
docker compose run --rm agent bash

# 4. Обучение (default command)
docker compose up

# 5. Eval
docker compose run --rm agent python eval_webarena.py \
    --checkpoint checkpoints/webarena_shopping_10k/policy_iter_00050.pt
```

## Важно: путь к моделям

В docker-compose.yml строка:
```yaml
- //c/DIPLOM/models:/models
```
Это для Docker Desktop на Windows. Если путь другой — поменяй.

## Как это работает в Docker

```
Volume mount:  ..  →  /workspace       (весь репо)
PYTHONPATH:    /workspace              (from webagent_rl_plus.xxx работает)
Working dir:   /workspace/webarena     (train_webarena.py здесь)
```

Entrypoint автоматически:
- Запускает Xvfb (виртуальный дисплей для Playwright)
- Создаёт __init__.py если забыли
- Проверяет импорты и GPU

## Исправления относительно черновика предшественника

| Баг | Было | Стало |
|-----|------|-------|
| browser_env.py не существовал | ImportError при запуске | Создан модуль |
| extract_bg_elements упрощён | Терял 70% элементов | Полная логика из train_miniwob |
| fill() хардкодил "test" | Агент вбивал "test" везде | Извлечение текста из task/subgoal |
| Windows путь в docker-compose | `C:\DIPLOM\models` | `//c/DIPLOM/models` |
