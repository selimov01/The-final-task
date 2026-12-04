# Вариант 14 — радиолокационная модель

## Структура проекта

- `src/radar_variant14/` — код модели, обработка сигнала, эксперименты и сопровождение.
- `notebooks/` — интерактивный анализ модели по этапам.
- `results_variant14/` — графики и текстовые результаты расчетов.
- `docs/` — исходное задание и отчет.
- `variant14_radar.py` — точка входа для запуска проекта.

## Запуск

Создать виртуальное окружение и установить зависимости:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Запустить полный расчет:

```powershell
python variant14_radar.py
```

Для быстрой проверки:

```powershell
$env:QUICK = "1"
python variant14_radar.py
```

Нужны Python 3.9+, NumPy, Matplotlib и IPython kernel для ноутбука. Результаты сохраняются в `results_variant14/`.

Откройте `notebooks/variant14_analysis.ipynb` и выберите ядро из `.venv`, чтобы запускать этапы анализа отдельно.
