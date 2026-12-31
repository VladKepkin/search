# Швидка перевірка за 2 хвилини

## Встановлення в 1 клік

### Варіант 1: Тільки MCP-сервер (легке встановлення для AI-клієнтів)

Якщо потрібен лише MCP без Web UI, FastAPI та ярлика програми:

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/VladKepkin/search/main/install-mcp.sh | bash
# або локально:
./install-mcp.sh        # або ./install.sh --mcp-only
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/VladKepkin/search/main/install-mcp.ps1 | iex
```

### Варіант 2: Повна програма (PTE Workbench + MCP + Batch)

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/VladKepkin/search/main/install.sh | bash
# або локально:
./install.sh            # базове встановлення: .[api,batch]
./install.sh --full     # повне встановлення: .[api,batch,live,vision,llm]
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/VladKepkin/search/main/install.ps1 | iex
```

Корисні прапорці `install.sh`: `--mcp-only`, `--full`, `--no-mcp`, `--no-desktop`, `--mcp-target <target>`, `--dir <install_dir>`.

## Запуск як програми

```bash
pte-app       # запуск настільного вікна PTE Workbench (або ярлик «PTE Workbench»)
pte serve     # запуск локального веб-інтерфейсу / API
```

## Імпорт MCP в 1 клік

Автоматично або для конкретного AI-клієнта:

```bash
pte install-mcp --target auto
pte install-mcp --target gemini
pte install-mcp --target antigravity
pte install-mcp --target claude-desktop
pte install-mcp --target cursor
pte install-mcp --target codex
```

Також MCP можна підключити в один клік прямо в інтерфейсі Workbench через кнопку **`MCP`**.

## Діагностика

```bash
pte doctor    # перевірка Python, залежностей, браузера/рантайму та конфігів MCP
```

---

## Ручний запуск і перевірка (офлайн-демо / тести / live)

```bash
git clone -b claude/product-data-parser-g61ar7 https://github.com/XXXDoriXXX/search.git && cd search
pip install -r requirements.txt

# 1. Офлайн-демо з пастками (копії помилки, сусідня модель, конфлікт гарантії). Працює без мережі та ключів.
python3 fixtures/demo/build.py
python3 -m pte "Шуруповерт Bosch GSR 12V-35 FC Professional solo" --offline --fixtures fixtures/demo/index.json --trace --json out.json

# 2. Тести та метрики прийняття
python3 -m pytest -q
python3 eval/run_eval.py

# 3. Live: реальний веб (DuckDuckGo + Wikidata працюють без ключів)
python3 -m pte "Bosch GSR 12V-35 FC" --tier-a bosch-professional.com --tier-b icecat.biz --trace --json live.json

# 4. Live з Google (serper.dev) і Brave, плюс LLM-екстрактор для сторінок виробника
export SERPER_API_KEY=... BRAVE_API_KEY=... ANTHROPIC_API_KEY=...
python3 -m pte "Makita DGA504Z" --tier-a makita.de makita.com --mode deep --json live.json

# 5. Порівняння з Perplexity на тому самому golden set
export PERPLEXITY_API_KEY=...
python3 eval/baselines/perplexity.py
python3 eval/run_eval.py --live --baseline eval/baselines/out/perplexity.jsonl
```

Готовий результат кроку 1 лежить у `examples/demo-run.json` (повний JSON з доказами) та `examples/demo-run.txt` (консольний підсумок і trace).
