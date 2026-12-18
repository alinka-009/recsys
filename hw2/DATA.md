# RecSys Домашнее задание 2

Баклыкова Алина, Б05-322

Скачайте [архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0). Из корня репозитория распакуйте нужные файлы в `raw/`:

```bash
mkdir -p raw
tar -xzf zen_dataset.tar.gz -C raw --strip-components=1 zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

В `raw/` должны лежать `user_ratings.gz` и `item_meta.gz`.

## Запуск

Откройте `hw2/experiments.ipynb` и выберите ядро Python 3.13. Установите зависимости:

```python
%pip install -r requirements.txt
```

После установки перезапустите ядро и выполните все ячейки по порядку. 

## Структура

- `experiments.ipynb` — основной ноутбук с выполненными ячейками, графиками и таблицами результатов
- `models/` — построение i2i-списков, расчёт признаков, модели релевантности, аттрактивности и финального ранжирования
- `requirements.txt` — зависимости
- `DATA.md` — данные и инструкция запуска

