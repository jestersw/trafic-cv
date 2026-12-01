# traffic-cv

Детекция, трекинг и подсчёт транспорта на видео с дорожных камер: YOLO11s, дообученный на UA-DETRAC, собственные ByteTrack, SORT и DeepSORT с ReID-сетью своей архитектуры на PyTorch, счётчик пересечений линии по классам и направлениям, экспорт в ONNX / TensorRT FP16 / INT8, своё CUDA-ядро препроцессинга, перенос инференса на Rust и воспроизводимое окружение на Nix.

![demo](assets/demo.gif)

![weather](assets/weather.gif)

*Один и тот же пайплайн (YOLO11s finetune + ByteTrack + счётчик линии) на четырёх test-видео: солнце, облачно, дождь, ночь.*

Полное демо (три ролика из test: день, ночь, перекрёсток с зоной остановки) лежит в DVC: `dvc pull assets/demo.mp4`.

## Результаты

| Что | Метрика | Значение |
| --- | --- | --- |
| Детекция, test | mAP@0.5 baseline → finetune | 0.667 → **0.682** |
| Трекинг, test | MOTA / IDF1, ByteTrack vs SORT vs DeepSORT | **0.733 / 0.799** vs 0.719 / 0.717 vs 0.701 / 0.761 |
| ReID (своя сеть, 2.4 млн параметров), test | rank-1 / mAP, FP32 → INT8 | 0.389 / 0.355 → 0.385 / 0.350, в 1.5 раза быстрее |
| Подсчёт, 40 test-видео | ошибка суммарного счёта, ByteTrack | **2.2%** |
| Подсчёт, демо-ролик MVI_39031 | авто vs эталон | 39 vs 40, **2.5%** |
| Скорость, T4 | TensorRT INT8 / FP16 / PyTorch, кадров/с | **209** / 195 / 95 при ΔmAP −2.0% / −0.4% |
| Скорость, Apple M5 CPU | Rust vs Python, весь пайплайн | **119** vs 26 кадров/с |
| Препроцессинг, T4 | своё CUDA-ядро vs cv2 на CPU, мс на кадр | **0.55** vs 6.6 (кадр целиком −19%) |

Все цифры пересчитываются командами из раздела «Как запустить», отчёты лежат в `reports/`.

## Задача

По видео с дорожной камеры найти транспорт, дать каждому объекту постоянный ID, посчитать пересечения линии по классам и направлениям и уложиться в реальное время после оптимизации под edge.

## Данные

[UA-DETRAC](https://detrac-db.rit.albany.edu/): 100 видео с камер над дорогами Пекина и Тяньцзиня, 960×540, 25 кадров/с, 140 тыс. кадров, рамки и треки для каждого кадра. В разметке четыре класса: `car`, `bus`, `van`, `others`. Пешеходов и отдельного класса `truck` в датасете нет (грузовики попадают в `others`), поэтому модель обучена на этих четырёх классах.

- **Разбиение по видео, не по кадрам.** Официальные 40 test-видео оставлены как test, из 60 train-видео 9 ушли в val со стратификацией по погоде. Кадры одного ролика никогда не попадают в разные выборки.
- **Прореживание.** Соседние кадры почти одинаковые, поэтому в YOLO-датасет взят каждый 5-й кадр train и каждый 10-й val/test. Для трекинга и подсчёта используются все кадры test-видео.
- **Игнорируемые области.** В DETRAC есть зоны без разметки (дальние парковки, пробки). Они закрашены серым на кадрах для обучения, а в оценке трекинга и подсчёта объекты в них не учитываются ни в разметке, ни в предсказаниях.
- **DVC.** Сконвертированный датасет, веса и демо-видео лежат в DVC-хранилище на DagsHub (S3-совместимое).

| split | видео | кадров | кадров в YOLO | треков | рамок |
| --- | --- | --- | --- | --- | --- |
| train | 51 | 70 751 | 14 153 | 4 841 | 104 998 |
| val | 9 | 13 040 | 1 305 | 1 111 | 6 984 |
| test | 40 | 56 340 | 5 640 | 2 337 | 63 757 |

| класс | рамок | доля |
| --- | --- | --- |
| car | 146 495 | 83.4% |
| van | 14 082 | 8.0% |
| bus | 12 841 | 7.3% |
| others | 2 321 | 1.3% |

Условия съёмки (видео train / val / test): облачно 16/3/11, ночь 14/2/12, дождь 8/2/9, солнце 13/2/8. Подробнее: [`reports/eda/stats.md`](reports/eda/stats.md), графики: [`reports/eda/eda.png`](reports/eda/eda.png).

## Архитектура

```
видео ─► Detector (YOLO11s: .pt / .onnx / .engine) ─► dets (x1,y1,x2,y2,score,cls)
      ─► [ReID: своя CNN на PyTorch, эмбеддинг 128-d + тип ТС] (только для DeepSORT)
      ─► Tracker (ByteTrack | SORT | DeepSORT, свой код: Kalman + венгерский алгоритм)
      ─► tracks (x1,y1,x2,y2,id,score,cls)
      ─► LineCounter (по классам и направлениям) + DwellZone (остановка дольше N секунд)
      ─► events.csv / .jsonl, tracks.txt, summary.json, видео с разметкой
```

| Модуль | Где |
| --- | --- |
| конвертация DETRAC → YOLO и MOT, разбиение, EDA | `src/traffic_cv/data/` |
| обучение, аугментации, оценка детекции | `src/traffic_cv/detection/` |
| Kalman, ByteTrack, SORT, DeepSORT, оценка MOTA/IDF1, подбор параметров | `src/traffic_cv/tracking/` |
| ReID: кропы из треков DETRAC, архитектура, обучение, метрики, ONNX | `src/traffic_cv/reid/` |
| CUDA-ядро letterbox + нормализация, бенчмарк | `src/traffic_cv/cuda/` |
| счётчик линии, зона, запись событий, оценка подсчёта | `src/traffic_cv/events/` |
| экспорт ONNX / INT8 / TensorRT, бенчмарк, сверка с Rust | `src/traffic_cv/export/` |
| CLI | `run.py` |
| Rust: ядро (ByteTrack, SORT, DeepSORT, счётчик), бинарник (ort + opencv + ReID), модуль PyO3 | `rust-infer/{core,infer,py}` |
| пайплайн DVC | `dvc.yaml`, параметры в `configs/` |
| окружение и сборка Rust-бинарника | `flake.nix` |
| CI: ruff, pytest, clippy, cargo test, nix flake check, dvc dag | `.github/workflows/ci.yml` |

## Решения и почему

- **YOLO11s.** Small-модель держит реальное время на edge-GPU и даже на CPU, а у Ultralytics готовый экспорт в ONNX и TensorRT с INT8-калибровкой.
- **Аугментации подобраны под скорость, а не только под качество.** Первая версия (дождь, туман, defocus, JPEG-артефакты) считалась на CPU и замедлила эпоху в 5 раз: 16 минут против 3 на T4. Оставлены яркость/контраст, гамма, размытие, шум, ToGray и горизонтальный флип. Эпоха вернулась к 3 минутам, а mAP@0.5 на test вырос на 1.5 п.п.
- **Свои трекеры вместо готовых.** Их нужно было переносить на Rust и сверять бит в бит, поэтому ByteTrack и SORT написаны с нуля на numpy с общим фильтром Калмана. Rust-версия даёт те же MOTA и IDF1 до последнего знака.
- **ByteTrack — основной трекер.** Второй проход по детекциям с низким score и буфер потерянных треков дают на 8 п.п. выше IDF1 и в 3.5 раза меньше смен ID, чем у SORT.
- **Эталон для подсчёта — разметка DETRAC.** Треки в ней размечены людьми покадрово, поэтому прогон их через ту же линию и есть «ручной подсчёт», только на 40 видео, а не на одном.
- **Линия на каждое видео выбирается правилом:** поперёк основного потока, в нижней половине кадра, где машины крупные. Правило выбрано на val, координаты лежат в `configs/counting.yaml` и правятся руками.
- **Гистерезис у линии есть, но выключен.** На val он давал выигрыш в пределах шума, а на test треки рвутся чаще, и зазор приводит к недосчёту.
- **Своя ReID-сеть, а не готовый backbone.** DeepSORT нужен признак внешнего вида, а готовые ReID-модели (OSNet, FastReID) обучены на людях или на других камерах и весят 2–25 млн параметров. Сеть `ReIDNet` (`src/traffic_cv/reid/model.py`) — 4 стадии из блоков с двумя depthwise-ветками (3×3 и 3×3 с dilation 2, то есть два масштаба), мягким выбором ветки по каналам и squeeze-excitation, затем GeM-пулинг и BNNeck. Две головы: эмбеддинг 128-d (cross-entropy по ID трека + batch-hard triplet) и классификатор car/bus/van/others (взвешенная cross-entropy). Вторая голова целит в слабое место детектора: путаницу van/car.
- **Данные для ReID берутся из той же разметки.** ID трека DETRAC и есть личность машины: 75 тыс. кропов 128×128 по 4 746 трекам train, до 24 кропов на трек равномерно по времени, без сильно обрезанных и мелких (сторона < 16 px). Батчи P×K (32 трека × 4 кропа) нужны для triplet loss. Аугментации — albumentations (яркость, размытие, шум, JPEG) и `torchvision.transforms.v2` (RandomResizedCrop, flip, RandomErasing). Валидация — retrieval внутри видео: запрос — первый кроп трека, галерея — все кропы того же видео, кроме кадров ближе 2 секунд к запросу.
- **DeepSORT написан по оригинальной статье:** Kalman в координатах (x, y, a, h), gating по Махаланобису (χ² 95%), каскад по давности потери трека, затем IoU для новых и только что потерянных. Та же логика повторена в Rust; на одинаковых детекциях Python и Rust дают одинаковые треки покадрово (тест `test_deepsort_rust_matches_python`).
- **Своё CUDA-ядро препроцессинга.** На T4 препроцессинг Ultralytics занимает заметную часть кадра (5.1 мс на кадр целиком против 2.5 мс модели в TensorRT FP16). Ядро `src/traffic_cv/cuda/letterbox.cu` за один проход делает bilinear-resize, паддинг 114, BGR→RGB, /255 и HWC→CHW прямо из uint8-кадра; кадр уходит на GPU через pinned memory. Компилируется `nvcc` через `torch.utils.cpp_extension` при первом вызове, включается `--gpu-preprocess`. На машинах без NVIDIA тот же путь работает через операции torch.
- **Nix для воспроизводимости Rust-сборки.** `flake.nix` даёт dev-shell (Python 3.11, uv, Rust, OpenCV, ONNX Runtime, libclang) и собирает `traffic-infer` с системным ONNX Runtime из nixpkgs: `ort` переведён на `api-27`, скачивание бинарников вынесено в фичу `download-ort`. Сборка и запуск проверены в контейнере `nixos/nix` (aarch64) и в CI (x86_64), счёт на демо-ролике совпадает.
- **Обучение на Kaggle T4, всё остальное локально.** Метрики по эпохам уходят в MLflow на DagsHub, веса — в DVC сразу после обучения, чтобы не потерять их при обрыве сессии.

## Метрики

### Детекция (test, 40 видео)

| модель | mAP@0.5 | mAP@0.5:0.95 | P | R | AP50 car | AP50 bus | AP50 van | AP50 others |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline (COCO → DETRAC, без аугментаций) | 0.667 | 0.481 | 0.696 | 0.652 | 0.879 | 0.827 | **0.604** | 0.359 |
| finetune (albumentations) | **0.682** | **0.492** | **0.718** | **0.664** | **0.905** | **0.841** | 0.582 | **0.400** |

Обе модели — YOLO11s с весами COCO, 640 px, ранняя остановка по val (baseline остановился на 38-й эпохе из 50, finetune обучался 35 эпох). Эксперименты в MLflow на DagsHub.

### Трекинг (test, 56 340 кадров, детекции от finetune)

| трекер | MOTA | IDF1 | смены ID | FP | FN | мс/кадр |
| --- | --- | --- | --- | --- | --- | --- |
| **ByteTrack** | **0.733** | **0.799** | **1 095** | 49 099 | 118 552 | 0.23 |
| SORT | 0.719 | 0.717 | 3 826 | 58 567 | 114 863 | 0.22 |
| DeepSORT + ReID | 0.701 | 0.761 | 2 363 | 53 144 | 133 120 | 1.74 + 16 (ReID на CPU) |

![trackers](assets/trackers.gif)

*Фрагмент test (MVI_40892, дождь, 7 секунд), одни и те же детекции. Фрагмент выбран там, где разница между трекерами видна лучше всего; общие цифры — в таблице выше. Красным подсвечена смена ID, в шапке — счётчик смен с начала фрагмента. SORT путает ID на перекрытиях и пропусках детекций, ByteTrack держит их за счёт слабых детекций, DeepSORT — за счёт внешнего вида.*

ReID-эмбеддинги снижают число смен ID у DeepSORT на 38% относительно SORT, а IDF1 растёт с 0.717 до 0.761. ByteTrack всё равно впереди по всем метрикам. DeepSORT берёт в трекинг только детекции со score ≥ 0.4 и подтверждает трек через 3 кадра, поэтому у него больше FN. ByteTrack добирает слабые детекции (score ≥ 0.1) вторым проходом. На статичных камерах DETRAC машины движутся плавно, и связки «Kalman + IoU + слабые детекции» хватает. Внешний вид помогает там, где движения не хватает (SORT), но не перекрывает выигрыш ByteTrack.

### Подсчёт (test, 40 видео, линия на каждое видео)

| трекер | эталон | авто | суммарная ошибка | ошибка по видео и направлениям | медиана по видео | видео с ошибкой ≤5% |
| --- | --- | --- | --- | --- | --- | --- |
| **ByteTrack** | 1 650 | 1 613 | **2.2%** | **12.3%** | **8.7%** | **40%** |
| SORT | 1 650 | 1 590 | 3.6% | 15.2% | 11.6% | 32.5% |
| DeepSORT + ReID | 1 650 | 1 626 | **1.5%** | 12.7% | **7.6%** | 35% |

По суммарному счёту и медиане DeepSORT немного лучше ByteTrack, но по ошибке в разрезе видео и направлений и по доле точных видео — хуже. Основным трекером остаётся ByteTrack: он стоит 0.2 мс на кадр против ~18 мс у DeepSORT с ReID и лучше по MOTA/IDF1.

### ReID (`ReIDNet`, 2.4 млн параметров, 40 эпох на Apple M5 / MPS)

| выборка | запросов | rank-1 | rank-5 | mAP | точность класса | balanced accuracy | van recall / precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val | 482 | 0.334 | 0.537 | 0.359 | 0.942 | 0.844 | 0.79 / 0.77 |
| test | 2 120 | 0.389 | 0.576 | 0.355 | 0.910 | 0.789 | 0.70 / 0.50 |

![reid](assets/reid.jpg)

*Слева запрос (первый кроп трека), справа 6 ближайших кропов того же видео по косинусной близости эмбеддингов. Зелёная рамка — та же машина, красная — другой трек. Кропы того же трека ближе 50 кадров к запросу исключены. Серые прямоугольники — игнорируемые зоны DETRAC, закрашенные при подготовке данных. Часть «ошибок» — машины той же модели и цвета.*

Retrieval внутри видео: запрос — первый кроп трека, галерея — все кропы того же видео, кроме кропов того же трека ближе 50 кадров (2 с) к запросу. Это жёсткий протокол: машины одного видео часто одной модели и цвета, кропы 128×128 из 960×540. Эмбеддинг ONNX сверен с PyTorch (расхождение 4·10⁻⁷), на CPU сеть тратит 16 мс на кадр (~6 машин). Классификационная голова на test путает van и car (precision van 0.50), поэтому классы для подсчёта по-прежнему берутся из детектора; голова работает как вспомогательный лосс. Метрики по эпохам: [`reports/reid/metrics.json`](reports/reid/metrics.json).

**ReID в INT8** (ONNX Runtime, статическая QDQ-квантизация, калибровка на 512 кропах train, Apple M5 CPU):

| модель | МБ | мс, 6 кропов (кадр) | мс, 64 кропа | rank-1 | mAP | точность класса | DeepSORT MOTA / IDF1 / смены ID, 2 видео |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 6.84 | 16.3 | 169 | 0.389 | 0.355 | 0.910 | 0.884 / 0.937 / 10 |
| **INT8** | **2.62** | **10.9** | **108** | 0.385 | 0.350 | 0.904 | 0.883 / 0.935 / 11 |

Первая версия квантовала всю сеть и теряла 13% mAP (0.355 → 0.310), средний косинус между эмбеддингами FP32 и INT8 был 0.86. Хвост сети — последний 1×1 conv, GeM-пулинг (степень p и корень), линейный слой эмбеддинга, BNNeck, L2-нормировка и классификатор — оставлен в FP32: это 0.4 МБ весов и малая доля вычислений, но именно там INT8-округление сильнее всего сдвигает эмбеддинг. Итог: сеть в 1.5 раза быстрее и в 2.6 раза меньше при потере 1.4% mAP, косинус с FP32 0.985, класс совпадает в 98.4% кропов. Отчёт: [`reports/reid/quantize.md`](reports/reid/quantize.md), стадия DVC `quantize_reid`.

Разбивка по видео: [`reports/counting/compare.md`](reports/counting/compare.md). События пишутся в CSV/JSONL с полями `frame, time_s, track_id, class_id, class_name, event, detail, source`.

### Оптимизация (finetune, 640×640, batch 1)

| устройство | формат | размер, МБ | модель, мс | кадр целиком, мс | кадров/с | mAP@0.5 | mAP@0.5:0.95 | ΔmAP@0.5 | совпадение с .pt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T4 | PyTorch FP32 | 18.3 | 8.1 | 10.5 | 95 | 0.682 | 0.492 | — | эталон |
| T4 | **TensorRT FP16** | 94.8 | 2.5 | 5.1 | 195 | 0.679 | 0.483 | −0.4% | 98.8% |
| T4 | **TensorRT INT8** | 48.0 | **2.2** | **4.8** | **209** | 0.668 | 0.470 | −2.0% | 95.8% |
| Kaggle CPU (Xeon 2.0 ГГц) | ONNX FP32 | 36.2 | 224.6 | 228.4 | 4 | 0.680 | 0.484 | −0.4% | 98.9% |
| Kaggle CPU (Xeon 2.0 ГГц) | ONNX INT8 | **12.0** | 117.6 | 121.8 | 8 | 0.684 | 0.478 | +0.3% | 94.2% |
| Apple M5, GPU | PyTorch (MPS) | 18.3 | 2.3 | 8.3 | 121 | 0.682 | 0.492 | — | эталон |
| Apple M5, CPU | PyTorch FP32 | 18.3 | 28.2 | 28.9 | 34 | 0.682 | 0.492 | — | эталон |
| Apple M5, CPU | ONNX FP32 | 36.2 | 31.8 | 32.9 | 30 | 0.680 | 0.484 | −0.4% | 98.9% |
| Apple M5, CPU | ONNX INT8 | 12.0 | 25.1 | 26.2 | 38 | 0.680 | 0.484 | −0.2% | 96.6% |

- **ONNX совпадает с PyTorch:** 98.9% рамок, mAP −0.4%. Остаток разницы — из-за того, что PyTorch на валидации использует прямоугольный letterbox (640×384), а статический ONNX — квадратный 640×640.
- **TensorRT INT8** (калибровка на 326 кадрах val через ModelOpt) теряет 2.0% mAP@0.5 и укладывается в бюджет 2–3%. Модель ускоряется в 3.7 раза, весь кадр с пре- и постобработкой — в 2.2 раза.
- **ONNX INT8 на слабом CPU** (QDQ, статическая калибровка на 300 кадрах, голова Detect оставлена в FP32) даёт ускорение в 1.9 раза без потери mAP, а файл становится в 3 раза меньше.
- Размер `.engine` больше `.onnx`: в файл входят скомпилированные под T4 ядра. Движок привязан к GPU и версии TensorRT, на другом устройстве его нужно собрать заново.
- ONNX Runtime с CUDA на Kaggle не запустился: pip-сборка `onnxruntime-gpu` несовместима с cuDNN 9.27 из образа. Для GPU используется TensorRT.

ΔmAP считается относительно PyTorch FP32 на той же машине. «Совпадение с .pt» — доля рамок PyTorch (score ≥ 0.25), для которых у оптимизированной модели есть рамка того же класса с IoU ≥ 0.5. Полные отчёты: [`reports/export/`](reports/export/).

### CUDA-ядро препроцессинга (Kaggle T4, CUDA 13.0, 640×640)

Ядро собрано `nvcc` на Kaggle и проверено тестами (`tests/test_cuda_preprocess.py`: 7 пройдено, ни одного пропуска), ноутбук `notebooks/kaggle_cuda`.

| способ | мс на кадр, p50 | отличие от cv2 |
| --- | --- | --- |
| cv2 на CPU + копирование float32 на GPU | 6.60 | эталон |
| операции torch на GPU | 0.80 | 0.0025 |
| **своё CUDA-ядро** | **0.55** | 0.0025 |
| своё CUDA-ядро, выход FP16 | 0.55 | 0.0027 |
| пакет 16 кадров, torch | 0.236 | — |
| **пакет 16 кадров, CUDA-ядро** | **0.031** | — |

Кадр 960×540 uint8 копируется на GPU через pinned memory и превращается во вход сети за один проход ядра. Это в 12 раз быстрее препроцессинга на CPU и в 1.45 раза быстрее той же цепочки из операций torch (resize, pad, permute, деление — четыре прохода по памяти и промежуточные тензоры). На пакете из 16 кадров разница с torch — 7.6 раза. Отличие от cv2 в 0.0025 (меньше 1/255) — разное округление bilinear-интерполяции.

Весь пайплайн (`run.py`, YOLO11s PyTorch FP32, ByteTrack, MVI_39031, 1 470 кадров): детектор с препроцессингом 19.2 → **15.5 мс**, кадр целиком 20.1 → **16.3 мс** (−19%). Счёт на линии тот же: 23 in / 16 out. Число строк в треках отличается на 1% (9 115 и 9 022) из-за того же округления на границе порога score. Отчёты: [`reports/cuda/`](reports/cuda/).

### Rust vs Python (MVI_39031, 1 470 кадров, Apple M5, CPU, одна и та же ONNX-модель)

| пайплайн | кадров/с | кадр p50, мс | кадр p95, мс | детектор p50, мс | трекер p50, мс | пиковая память, МБ | счёт in/out |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python (Ultralytics + onnxruntime) | 25.6 | 38.3 | 41.0 | 37.6 | 0.30 | 715 | 23/16 |
| **Rust** (ort + opencv) | **118.7** | **8.4** | **8.6** | **8.0** | **0.00** | **326** | 23/16 |

- Совпадение: 99.6% рамок Python найдены в Rust (IoU ≥ 0.5, тот же класс), средний IoU 0.98, счёт на линии одинаковый.
- Размеры: бинарник 19.0 МБ (ONNX Runtime слинкован статически), из Nix — 1.5 МБ (ONNX Runtime подключается динамически). Docker-образ Rust — 248 МБ, Python с CUDA — 9.7 ГБ.
- Основной выигрыш даёт не язык, а сборка ONNX Runtime: та же модель через `ort` считается за 8 мс даже в одном потоке, а через pip-пакет `onnxruntime` — за 30–39 мс. Обвязка вокруг модели (пре- и постобработка, трекер, отрисовка) в Python занимает около 13 мс на кадр, в Rust — около 3 мс.
- Трекеры из Rust подключены к Python через PyO3 (`bytetrack-rs`, `sort-rs`, `deepsort-rs`). На всём test они дают те же MOTA и IDF1, что и Python-версии, и работают в 20 раз быстрее: [`reports/rust/trackers.md`](reports/rust/trackers.md).

### Эффективность кода (Apple M5)

Все ускорения проверены на совпадение результата: метрики, счёт и рамки те же, что до изменений.

| что | было | стало | за счёт чего |
| --- | --- | --- | --- |
| Rust, весь пайплайн, кадров/с | 84 | **119** | вход и выход ONNX без копий, argmax по классам подряд в памяти, отдельные потоки чтения и записи видео, Kalman predict без перемножения 7×7, плоская матрица в венгерском алгоритме |
| Python, `.pt` на MPS с записью видео, кадров/с | 64 | **85** | чтение кадров и кодирование видео в фоновых потоках, полупрозрачные оверлеи только по ROI |
| Python, ONNX на CPU, кадров/с | 21.8 | **25.6** | то же |
| подбор параметров трекеров на val, 96 конфигураций | 257 с | **48 с** | процессы вместо цикла и OpenBLAS в один поток на процесс (иначе 10 процессов × 10 потоков на матрицах 4×4 почти не продвигались) |
| DeepSORT, мс на кадр | 0.83 (Python) | **0.10** (Rust через PyO3) | |

В оценке трекинга разметка группируется по кадрам одной сортировкой (было O(кадры × строки)), кэш детекций хранится одним массивом вместо тысяч ключей npz, детекция идёт батчами с чтением кадров в потоках. Выбор линии подсчёта считается векторно по всем трекам сразу: 2.3 с на 40 видео.

## Ограничения

- **Классы.** В UA-DETRAC нет пешеходов и отдельного класса грузовиков, поэтому модель их не различает. `others` и `van` — слабые места: AP50 0.40 и 0.58, ошибка подсчёта по этим классам 83% и 54%, в основном из-за путаницы van/car.
- **Ночь.** На ночных роликах детектор пропускает заметно больше машин; худший пример — MVI_40761, где автоматический счёт на треть ниже эталона (43 против 65).
- **Суммарная ошибка подсчёта 2.2% частично держится на компенсации** недосчёта и пересчёта между видео. По отдельному видео медианная ошибка 8.7%.
- **Одна линия на ролик.** На перекрёстках с несколькими потоками нужно несколько линий (CLI это поддерживает, оценка — нет).
- **Без компенсации движения камеры.** Камеры в DETRAC статичны; на дрожащей камере Kalman без CMC будет терять треки.
- **Скорость CPU зависит от сборки ONNX Runtime** (см. Rust vs Python). Цифры GPU сняты на Kaggle T4; на Jetson TensorRT-движок нужно собирать заново на самом устройстве.

## Как запустить

Нужны Python 3.11+ и [uv](https://docs.astral.sh/uv/). Для Rust — `rustup`, OpenCV 4.x/5.x и libclang: на macOS `brew install opencv llvm pkg-config`, на Debian/Ubuntu `apt install libopencv-dev clang libclang-dev`.

### 1. Установка

```bash
git clone https://github.com/jestersw/trafic-cv.git && cd trafic-cv
uv sync --all-extras
uv run pytest -q
```

### 2. Данные и модели

Через DVC (нужен бесплатный аккаунт DagsHub и токен из Settings → Tokens):

```bash
uv run dvc remote modify dagshub --local access_key_id <dagshub-token>
uv run dvc remote modify dagshub --local secret_access_key <dagshub-token>
uv run dvc pull data/processed/detrac models/baseline.pt models/finetune.pt models/finetune.onnx models/finetune_int8.onnx assets/demo.mp4
```

Или с нуля из оригинального датасета. Архивы `DETRAC-Images.zip`, `DETRAC-Train-Annotations-XML.zip` и `DETRAC-Test-Annotations-XML.zip` скачиваются скриптом (Google Drive может отдать «too many users», тогда он напечатает ссылки для браузера):

```bash
uv run python -m traffic_cv.data.download
uv run dvc repro convert eda
```

Сырые кадры (`data/raw/UA-DETRAC`, 9.4 ГБ) нужны только для трекинга и подсчёта: там используются все кадры test-видео.

### 3. Обучение (GPU)

`notebooks/train_gpu.ipynb` — Kaggle или Colab. В секретах `DAGSHUB_USER` и `DAGSHUB_TOKEN`, затем Save & Run All. Ноутбук скачивает данные через DVC, обучает модели (`dvc repro -s train_baseline` / `train_finetune`), пишет метрики в MLflow на DagsHub и отправляет веса в DVC. Параметры обучения — `configs/train.yaml`.

ReID-сеть обучается отдельно. Текущие веса обучены локально на Apple M5 (MPS, 40 эпох по ~2.5 мин): Kaggle-очередь GPU держала ядро часами. Тот же конфиг на Kaggle T4:

```bash
uv run python -m traffic_cv.reid.prepare
kaggle kernels push -p notebooks/kaggle_reid --accelerator NvidiaTeslaT4
```

`prepare` режет кропы из YOLO-датасета в `data/processed/reid` (стадия DVC `reid_crops`). Ядро ждёт их в приватном Kaggle-датасете `traffic-cv-reid-crops` (tar каталога `reid`), обучает (`configs/reid.yaml`), экспортирует `reid.onnx`, а заодно собирает CUDA-ядро препроцессинга, гоняет его тест и бенчмарк на T4. Локально то же самое — `uv run dvc repro -s train_reid` (устройство выбирается автоматически: CUDA, затем MPS, затем CPU).

Только тест и бенчмарк CUDA-ядра, без обучения (около 5 минут T4):

```bash
kaggle kernels push -p notebooks/kaggle_cuda --accelerator NvidiaTeslaT4
kaggle kernels output jestersw/traffic-cv-cuda -p outputs/kaggle_cuda
```

### 4. Оценка

```bash
uv run dvc repro -s compare_detection eval_tracking eval_counting
```

Или по отдельности:

```bash
uv run python -m traffic_cv.detection.evaluate --weights models/baseline.pt models/finetune.pt
uv run python -m traffic_cv.tracking.evaluate --weights models/finetune.pt --trackers bytetrack sort
uv run python -m traffic_cv.tracking.evaluate --weights models/finetune.pt --trackers deepsort --reid models/reid.onnx
uv run python -m traffic_cv.events.evaluate --weights models/finetune.pt
```

INT8-версия ReID собирается и сравнивается с FP32 стадией `uv run dvc repro -s quantize_reid` (`models/reid_int8.onnx`, отчёт в `reports/reid/quantize.md`) и подставляется вместо FP32 везде, где есть `--reid`.

### 5. Запуск на видео

```bash
uv run python run.py --video input.mp4 --model models/finetune.pt --line 0,324,960,324 --device 0
uv run python run.py --video input.mp4 --model models/finetune_fp16.engine --line 0,324,960,324 \
    --zone "480,380;960,380;960,540;480,540" --dwell 5 --tracker bytetrack --gpu-preprocess
uv run python run.py --video input.mp4 --model models/finetune.pt --line 0,324,960,324 \
    --tracker deepsort --reid models/reid.onnx
```

`--device`: `0` — NVIDIA GPU, `mps` — Apple GPU, `cpu`; без него Ultralytics выбирает CUDA, если она есть, иначе CPU. Для проверки без своих видео подойдёт демо-ролик `assets/demo.mp4`. Вместо файла можно передать последовательность кадров: `--video "data/raw/UA-DETRAC/DETRAC-Images/MVI_39031/img%05d.jpg"`. Результат в `outputs/<имя>/`: `video.mp4`, `events.csv`, `tracks.txt` (формат MOT) и `summary.json` со счётчиками и задержками. Линия задаётся как `x1,y1,x2,y2` в пикселях кадра. Направление `in` — переход на ту сторону, куда указывает нормаль слева направо вдоль линии (для горизонтальной линии слева направо — сверху вниз).

Гифки и картинки для README пересобираются из отчётов трекинга, кропов ReID и `run.py`:

```bash
uv run python -m traffic_cv.showcase trackers
uv run python -m traffic_cv.showcase weather --device mps
uv run python -m traffic_cv.showcase reid
```

### 6. Экспорт и бенчмарк

```bash
uv run python -m traffic_cv.export.export --formats onnx onnx-int8
uv run python -m traffic_cv.export.benchmark --models models/finetune.pt@mps models/finetune.onnx@cpu models/finetune_int8.onnx@cpu
```

TensorRT (`--formats engine-fp16 engine-int8`) собирается только на NVIDIA GPU. Готовый Kaggle-скрипт с экспортом и бенчмарком на T4: `notebooks/kaggle_export/` (`kaggle kernels push -p notebooks/kaggle_export`; данные для него — приватный Kaggle-датасет с весами и val/test кадрами).

### 7. Docker

```bash
docker build -f docker/Dockerfile -t traffic-cv .
docker run --gpus all --rm -v $PWD/models:/app/models -v $PWD/outputs:/app/outputs -v /path/to/videos:/videos \
    traffic-cv --video /videos/input.mp4 --model models/finetune.pt --line 0,324,960,324 --device 0
```

Образ основан на `nvidia/cuda` с cuDNN; на x86_64 в него дополнительно ставятся `onnxruntime-gpu` и TensorRT, так что работают `.pt`, `.onnx` и `.engine`.

### 8. Nix

```bash
nix develop
nix build .#traffic-infer
nix run .#traffic-infer -- --video input.mp4 --model models/finetune.onnx --line 0,324,960,324
nix build .#docker && docker load < result
```

`nix develop` даёт всё для Python и Rust сразу: `uv sync --all-extras`, а Rust внутри шелла собирается с `cargo build --release --no-default-features` (ONNX Runtime из nixpkgs). Пакеты собираются для x86_64-linux, aarch64-linux и aarch64-darwin.

### 9. Rust

```bash
cd rust-infer
export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix llvm)/lib"
cargo test -p traffic-core
cargo run --release -- --video input.mp4 --model ../models/finetune.onnx --line 0,324,960,324 --out-dir ../outputs/rust
cargo run --release -- --video input.mp4 --model ../models/finetune.onnx --line 0,324,960,324 \
    --tracker deepsort --reid ../models/reid.onnx
```

Строка с `DYLD_FALLBACK_LIBRARY_PATH` нужна только на macOS: без неё крейт `opencv` не находит `libclang` при сборке. Флаги `--ep cuda|tensorrt|coreml` включаются фичами при сборке (`cargo build --release --features tensorrt`). `--dump-dets` пишет детекции по кадрам для сверки с Python:

```bash
uv run python -m traffic_cv.export.compare_rust
```

Вся сверка (сборка, прогон Rust и Python, сравнение) — одна стадия DVC: `uv run dvc repro -s rust_parity`.

Rust-образ: `docker build -f docker/Dockerfile.rust -t traffic-cv-rust .` (248 МБ).

Модуль трекеров для Python:

```bash
uvx maturin build --release -m rust-infer/py/Cargo.toml -i .venv/bin/python
uv pip install rust-infer/target/wheels/*.whl
uv run python run.py --video input.mp4 --model models/finetune.pt --line 0,324,960,324 --tracker bytetrack-rs
```

## Структура

```
configs/          параметры данных, обучения и линий подсчёта
data/             raw (DETRAC) и processed (YOLO + MOT), под DVC
src/traffic_cv/   data, detection, tracking, reid, cuda, events, export, pipeline, viz
run.py            CLI
notebooks/        обучение на Kaggle/Colab, обучение ReID и бенчмарк CUDA, экспорт TensorRT на Kaggle
reports/          EDA, детекция, трекинг, подсчёт, экспорт, Rust
rust-infer/       core (ByteTrack, SORT, DeepSORT, счётчик), infer (бинарник + ReID), py (PyO3)
docker/           Dockerfile (Python + CUDA) и Dockerfile.rust
flake.nix         dev-shell, сборка Rust-бинарника и Docker-образа через Nix
.github/          CI
tests/            pytest
```
