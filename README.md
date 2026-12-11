# THz three-mirror scanner design

Аналитический проект оптической системы для λ = 1 мм: восстановление исходной трёхзеркальной схемы по STEP, оценка сканирования плоским зеркалом S и подготовка модели для Zemax OpticStudio.

## Быстрый старт

1. analysis/scan_design.md — исходные данные, бюджет пучка, закон сканирования, сравнение архитектур, стартовая 4f-прескрипция и план Zemax.
2. analysis/scan_design.py — расчёт гауссова бюджета, ABCD, сканирования и 64 полей.
3. analysis/conic_raytrace.py — точные пересечения лучей с квадриками, нормали, отражения и качающийся плоский сканер.
4. analysis/results/scan_sweep.csv — 320 строк для 64 пикселей и пяти положений сканера.
5. data/mirror_equations.md — исходный файл уравнений M1/M3/M2, перенесён без пересчёта.
6. data/step_baseline.md — дополнительные проверенные исходные параметры, переданные в постановке задачи.
7. data/data.step — исходная STEP-модель, переименованная в data.step.
8. reports/receiver_layout.png — схема приёмной линейки.
9. zemax/README.md — краткая последовательность сборки модели в OpticStudio.
10. docs/design_choice_bioscan3.pdf — исходный документ с выбором оптической схемы.
11. docs/technical_specification_bioscan3.docx — исходное ТЗ «Биоскан-3».
12. legacy/ — прежние скрипты, сохранённые как архив.

## Запуск

Требуется Python 3.10+ и NumPy:

    pip install -r requirements.txt
    python analysis/scan_design.py
    python analysis/conic_raytrace.py

Первый скрипт пересоздаёт analysis/results/scan_sweep.csv. Второй выполняет самопроверку точного решателя квадрик и закона 2φ.

## Ограничения

ABCD-модель проверяет первый порядок, сканирование и апертурные оценки. conic_raytrace.py умеет точно пересекать луч с поверхностью квадрики и отражать его от плоского S, но окончательные глобальные координаты M4/M5/M6 пока не определены. Поэтому реальные RMS spot, OPD, coma, astigmatism и виньетирование полной новой системы ещё не рассчитаны. Это нельзя заменять нулевым RMS идеальной параксиальной модели.

## Структура

    analysis/
      scan_design.md
      scan_design.py
      conic_raytrace.py
      results/scan_sweep.csv
    data/
      data.step
      mirror_equations.md
      step_baseline.md
    docs/
      design_choice_bioscan3.pdf
      technical_specification_bioscan3.docx
    legacy/
      README.md
      make_zemax_package.py
      mirror_equations.py
      mirror_hypotheses.py
      thz_raytrace.py
      thz_receiver_trace.py
    reports/receiver_layout.png
    zemax/README.md
    README.md
    requirements.txt
