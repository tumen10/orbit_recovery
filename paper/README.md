[← Главная](../README.md)

# Исходники статей

Для сборки используется XeLaTeX. В каталоге находятся основной текст `main.tex`, записка о локализованных моментах `localized_moments.tex`, выбор областей `adaptive_regions.tex`, режимы шума `noise_regimes.tex`, рисунки и ранние записки в `notes/`.

## Сборка основного текста

Правьте шаблоны в `experiments/tpl/`. Скрипт `experiments/make_main_tex.py` перезаписывает `main.tex`, используя `first_order_simple.json` и `highdim_numbers.json`.

Для приложения со страницами статей поместите PDF из списка `experiments/src_pages.py` в `paper/materials/` и запустите `python make_main_tex.py` из каталога экспериментов. Нужны pypdfium2 и Pillow. Сторонние PDF и изображения страниц исключены из Git.

Для сборки без приложения установите `\sourcesfalse` в шаблоне `experiments/tpl/00_preamble.tex` и заново создайте основной текст. Для ранней записки `explain_fisher_mra.tex` файл `explain_numbers.tex` создаёт скрипт `experiments/explain_calcs.py`. Сборка статей в этой редакции не проверялась.
