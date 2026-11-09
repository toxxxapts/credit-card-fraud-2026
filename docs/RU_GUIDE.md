# Как работать с проектом

## Что мы решаем

Модель получает данные об операции и возвращает вероятность мошенничества. В Kaggle нужно отправлять не готовые ответы `0/1`, а вероятности — например `0.013` или `0.87`.

## Почему Accuracy здесь плохая

Если мошеннических операций около 1–2%, модель может всегда отвечать «не мошенничество» и получить примерно 98–99% Accuracy. Практической пользы от неё не будет.

Поэтому мы смотрим:

- **ROC AUC** — насколько хорошо модель ранжирует fraud выше normal;
- **PR AUC** — насколько хорошо модель работает именно с редким положительным классом;
- **Recall** — сколько мошеннических операций нашли;
- **Precision** — сколько тревог действительно оказались мошенничеством.

## Что делает код

1. Загружает `train.csv` и `test.csv`.
2. Создаёт дополнительные признаки.
3. Делит train на несколько stratified folds.
4. Обучает CatBoost несколько раз.
5. Получает out-of-fold predictions для честной оценки.
6. Усредняет test predictions разных folds.
7. Создаёт `submissions/submission_catboost.csv`.

## Почему CatBoost

В данных есть числовые, категориальные и логические признаки. CatBoost умеет работать с категориями напрямую и хорошо изучает нелинейные взаимодействия.

## Что объяснить преподавателю или на интервью

> I used stratified cross-validation because the target is highly imbalanced. The official metric is ROC AUC, but I also report PR AUC because it focuses more on the rare fraud class. CatBoost was selected because it handles mixed tabular data and categorical variables naturally. I generated out-of-fold probabilities to avoid evaluating the model on observations it had already seen.

## Как запустить на Kaggle

1. Join Competition и принять правила.
2. Code → New Notebook.
3. Добавить competition data.
4. Загрузить notebook из папки `notebooks`.
5. Run All.
6. Save Version → Save & Run All.
7. В Output выбрать `submission.csv` и нажать Submit to Competition.
