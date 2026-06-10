# WebAgent-RL+

**Дипломная работа**: «Обучение веб-агентов с адаптивным куррикулумом и градуированным вознаграждением»  
Санкт-Петербургский политехнический университет Петра Великого, 2026

## Описание

WebAgent-RL+ — фреймворк обучения веб-агентов на бенчмарке MiniWoB++ (25 задач), работающий на одной потребительской GPU (RTX 5060 Ti 16 ГБ). Три ключевых компонента:

1. **Адаптивный куррикулум по неопределённости критика** — задачи приоритизируются по дисперсии оценок value-функции (выше дисперсия = критик не уверен = задача семплируется чаще)
2. **Reward Fusion** — градуированное вознаграждение: ORM-оценка (0.5) + DOM-верификация (0.3) + waypoint-сигналы (0.2) − штрафы
3. **Иерархическая архитектура** — замороженный LLM-планировщик (Qwen3-8B, 4-bit NF4) + обучаемый PPO-исполнитель (DeBERTa-v3-small + Transformer + GRU + pointer attention)

## Результаты (прогон v25f, 50k env-шагов)

| Метрика | Значение |
|---|---|
| Средний SR (фаза 3) | 42% |
| Финальный SR (последние 10 итер) | 61.7% |
| Задач с SR > 0 | 20 из 25 |
| Лучшие задачи | click-dialog 100%, focus-text 100%, click-button 60% |

## Архитектура

```
LLM-планировщик (Qwen3-8B, frozen, 4-bit NF4)
        ↓ подцель (JSON)
PPO-исполнитель:
  DeBERTa-v3-small (frozen) → Transformer(2L,4H) → GRU(256)
        → actor_type (4 действия) + pointer attention (выбор элемента)
        ↓ действие (CLICK / TYPE / SCROLL / SELECT)
BrowserGym / MiniWoB++ (Playwright + Chromium)
        ↓ reward
RewardFusion: 0.5·ORM + 0.3·R_DOM + 0.2·R_waypoint − штрафы
        ↓ обратная связь
Адаптивный куррикулум (SQLite, value_variance-based sampling)
```

## Быстрый старт

### Требования
- Docker Desktop + NVIDIA Container Toolkit
- GPU ≥ 10 ГБ VRAM (тестировалось: RTX 5060 Ti 16 ГБ)
- Модель Qwen3-8B (скачать в `models/Qwen3-8B/`)

### 1. Запустить MiniWoB++ сервер
```bash
docker run -d --name miniwob -p 8082:8080 petrock/miniwob-standalone
```

### 2. Собрать демонстрации + SFT
```bash
docker run --gpus all \
  -v $(pwd):/workspace/webagent_rl_plus \
  -v /path/to/models:/models \
  webagent_rl_plus-agent:latest \
  python collect_and_sft.py --phase both --n_episodes 50
```

### 3. Запустить RL-обучение (Windows PowerShell)
```powershell
docker run -d --name ppo_run --gpus all `
  -e MINIWOB_URL=http://host.docker.internal:8082/miniwob/html/miniwob/ `
  -e PYTHONPATH=/workspace -e DISPLAY=:99 `
  -v C:\DIPLOM\webagent_rl_plus:/workspace/webagent_rl_plus `
  -v C:\DIPLOM\models:/models `
  webagent_rl_plus-agent:latest bash -c `
  "Xvfb :99 -screen 0 1280x1024x24 -ac & sleep 2; `
   cd /workspace/webagent_rl_plus; `
   python train_miniwob.py --config-path config --config-name v25f `
   sft_checkpoint=outputs/sft_v5.pt"
```

### 4. Мониторинг
```powershell
docker logs ppo_run -f 2>$null | Select-String "\[Iter"
```

### 5. Per-task статистика
```powershell
docker exec ppo_run bash -lc "cd /workspace/webagent_rl_plus && PERTASK_RUN=v25f python3 pertask_split.py"
```

## Структура проекта

```
webagent_rl_plus/
├── train_miniwob.py          # Главный цикл обучения
├── collect_and_sft.py        # Сбор демонстраций + SFT
├── parallel_collect.py       # Параллельный сбор (4 воркера)
├── pertask_split.py          # Per-task статистика из БД
├── audit_mechanisms.py       # Верификация механизмов для диплома
├── config/
│   ├── multirun.yaml         # Базовые гиперпараметры
│   └── v25f.yaml             # Конфиг финального прогона (rollout=144)
├── executor/
│   ├── policy.py             # Политика: DeBERTa + Transformer + GRU + pointer
│   └── popart.py             # PopArt нормализация value
├── planner/
│   └── llm_planner.py        # Qwen3-8B планировщик (frozen)
├── reward/
│   └── reward_fusion.py      # Reward Fusion (ORM + DOM + waypoint)
├── curriculum/
│   └── task_sampler.py       # Куррикулум по неопределённости критика (SQLite)
├── env/
│   ├── browser_env.py
│   ├── dom_utils.py
│   ├── verifier.py
│   └── waypoint_detector.py
└── outputs/
    ├── v25f.csv              # Логи прогона (347 итераций, 50k шагов)
    └── demos_v5_merged.json  # 1205 демонстраций для SFT
```

## Доказательства работы механизмов

Верифицировано из артефактов прогона v25f:

| Механизм | Доказательство |
|---|---|
| Куррикулум по value_variance | value_var: 0.0 (click-link) → 0.00274 (social-media), разброс 2740× |
| RewardFusion | 100 различных значений reward (−8.4 … +0.92), не бинарный |
| Фазовый куррикулум | Три волны введения: 0 / 242 / 1055 мин (easy/medium/hard) |
| Архитектура критика | value_net 256→256→128→1 в чекпойнте |

## Гиперпараметры прогона v25f

| Параметр | Значение |
|---|---|
| rollout_size | 144 |
| mini_batch_size | 48 |
| ppo_epochs | 3 |
| learning_rate | 3e-5 |
| clip_epsilon | 0.1 |
| entropy_coeff | 0.25 → 0.01 |
| KL-коэффициент | 0.05 |
| gamma / lambda | 0.99 / 0.95 |
| n_parallel_envs | 4 |

## Известные ограничения

- **choose-date / book-flight**: jQuery datepicker накапливает element-id при перерисовке DOM — длинная навигация ненадёжна
- **enter-date / enter-time**: shared bid=14 на трёх spinbutton; `fill()` не работает в текущей версии среды (дрейф версий)
- **PopArt persistence**: mu/sigma не сохраняются в чекпойнт, пересчитываются при resume
- **Reasoning-задачи**: email-inbox, search-engine превышают возможности pointer-политики

## Зависимости

```
browsergym[miniwob]==0.14.3
torch>=2.7
transformers==4.51.0
accelerate==1.6.0
hydra-core>=1.3
playwright>=1.44
sentencepiece
protobuf
```
