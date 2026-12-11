# Legacy scripts

Здесь сохранены прежние скрипты анализа STEP и генерации Zemax-пакета. Они не входят в новый воспроизводимый расчёт analysis/scan_design.py.

Скрипты перенесены без изменения алгоритмов. В исходной версии репозитория некоторые зависимости отсутствовали: src/mirrorlib.py, src/stepcore.py и quadric_tests.py. Поэтому прежние команды запуска нельзя считать рабочими в текущем состоянии. Для восстановления старого контура нужно вернуть и проверить эти модули, затем отдельно проверить построение точной области B-spline и экспорт Grid Sag.

- mirror_equations.py — генерация уравнений коник/квадрик; зависит от mirror_hypotheses и quadric_tests.
- mirror_hypotheses.py — проверка гипотез материнских коник; зависит от stepcore и mirrorlib.
- thz_raytrace.py — прежний трассировщик B-spline поверхностей и F.
- thz_receiver_trace.py — реверс-трассировка от 64 карманов приёмника.
- make_zemax_package.py — генератор Zemax Grid Sag; требует отсутствующие модули.

Результаты реверс-инжиниринга находятся в data/mirror_equations.md и data/step_baseline.md; STEP-файл — data/data.step.
