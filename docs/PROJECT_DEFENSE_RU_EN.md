# Project Defense Preparation

## Thirty second explanation in English

This project studies credit card fraud detection under severe class imbalance. In a separate benchmark on the public Worldline and ULB dataset, I compare logistic regression and gradient boosting using chronological training, validation and test partitions. The evaluation selects the model and decision threshold on validation data before examining test performance. The selected model achieves 0.9829 ROC AUC and 0.7859 average precision on the temporal test set. I also examine the tradeoff between missed fraud and false alerts, and document why these results should not be treated as production bank performance.

Use first-person claims only after you have run the work and can explain it. The new code and experiment were prepared with AI assistance; do not imply that an assistant-generated implementation is work you completed unaided. State your actual contribution when asked.

## Рассказ по русски

Проект посвящён обнаружению мошеннических транзакций при сильном дисбалансе классов. В отдельном эксперименте на открытом наборе Worldline и ULB сравниваются логистическая регрессия и градиентный бустинг. Данные разделены по времени: модель обучается на ранних транзакциях, выбор модели и порога проводится на следующем периоде, итоговая проверка — на самом позднем. На test выбранная модель получила ROC AUC 0.9829 и average precision 0.7859. При выбранном по validation пороге она обнаружила 56 из 74 fraud и дала 15 ложных тревог. Это исследовательский результат на историческом наборе; он не показывает качество в действующем банке.

## Questions and expected reasoning

### Why is accuracy insufficient

RU: В test всего 74 fraud на 56746 строк. Если всегда предсказывать обычную операцию, accuracy будет примерно 99.87%, но recall fraud равен нулю. Поэтому нужны ROC AUC, AP, precision, recall и число ложных тревог.

EN: A classifier that always predicts non-fraud would have about 99.87% test accuracy but zero fraud recall. Accuracy alone hides failure on the minority class.

### What does ROC AUC measure

RU: Насколько часто положительному примеру присваивается более высокая оценка, чем отрицательному. Это характеристика ранжирования по всем порогам. ROC AUC 0.9829 не означает, что найдено 98.29% мошеннических операций.

EN: ROC AUC measures ranking across thresholds. It does not mean that 98.29% of frauds were detected at the chosen threshold.

### Why report average precision

RU: AP учитывает precision при увеличении recall. При редком fraud небольшое число ложных тревог может сильно влиять на качество уведомлений. В этом проекте используется sklearn average_precision_score, а не площадь по трапециям.

EN: Average precision summarizes precision as recall increases. It helps expose the quality of alerts when the positive class is rare. Here it is the non-interpolated scikit-learn metric.

### Why split chronologically

RU: Так обучение использует ранние события, а проверка — более поздние. Это ближе к последовательному использованию модели. Но двух дней исторических данных недостаточно, чтобы доказать устойчивость через месяцы или годы.

EN: A temporal split respects the direction in which data would become available. A short historical period still cannot establish long-term deployment performance.

### Why use separate validation and test sets

RU: По validation выбираются модель и порог. Test оценивает уже зафиксированное решение. Если много раз менять модель после просмотра test, он перестанет быть независимой проверкой.

EN: Validation is used to make choices; test assesses the frozen choices. Repeatedly optimizing after seeing test results compromises that assessment.

### Where could leakage occur

RU: Например, если медианы для пропусков или scaler вычислены до разделения, если таргет попал в признаки, если одинаковые записи лежат в разных частях, либо если порог выбирается на test. В старом competition-коде медианы вычислялись до CV. Это исправлено. Для reference-данных точные дубли удалены, scaler обучается на train, порог выбирается по validation.

EN: Leakage can come from preprocessing fitted on all rows, labels embedded in features, duplicate observations across partitions, or thresholds optimized on test data. The revised pipeline keeps learned preprocessing inside the training portion.

### What exactly did the selected threshold change

RU: При 0.5 HGB на test обнаружил 51 fraud, дал 9 ложных тревог и пропустил 23 fraud. При пороге 0.0967 найдено 56 fraud, ложных тревог 15, пропусков 18. То есть дополнительно найдено 5 fraud ценой 6 дополнительных ложных тревог.

EN: Relative to threshold 0.5, the validation-selected threshold detected five additional frauds and generated six additional false alerts on this test set.

### Why is the cost ratio 20 to 1

RU: Это заранее указанное учебное допущение, а не полученные от банка затраты. Оно позволяет показать способ выбора порога. Для реального применения нужны реальные расходы, ограничения очереди проверки и повторная оценка на соответствующих данных.

EN: It is an illustrative assumption, not measured banking economics. It demonstrates a decision rule; changing the ratio should be treated as a separate policy analysis.

### What are the main limitations

RU: Исторический европейский набор, отсутствие идентификаторов клиентов, upstream PCA, только 74 fraud в test, один временной split, непроверенная калибровка. Указанные метрики нельзя переносить на Казахстан без новой проверки.

EN: The data is historical, customer identifiers are unavailable, PCA was applied upstream, there are only 74 positive test cases, and probability calibration is unverified.

### What would you improve next

RU: Сначала воспроизвести эксперимент без изменений. Затем заранее определить новый протокол: несколько последовательных временных окон, проверка калибровки на отдельном отрезке и анализ ошибок. Новый выбор модели должен проверяться на новом финальном периоде.

EN: First reproduce the existing result. Then preregister a new evaluation using multiple forward windows, separate calibration data and error analysis, reserving a new final period for assessment.

## Reproduction checklist

- Explain every input feature used by the reference model.
- Locate the temporal cutoffs in metrics.json.
- Compute precision 56 / 71 and recall 56 / 74 by hand.
- Explain the difference between validation AP and test AP.
- Locate the source checksum and verify the downloaded file.
- Run the tests and understand which original bugs they cover.
- Explain why the reference metrics cannot be called Kaggle S6E11 results.
- Describe the parts you personally reviewed, changed or reproduced.
