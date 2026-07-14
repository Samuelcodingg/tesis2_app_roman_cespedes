# Tesis NLP Español

Sistema reproducible para clasificación binaria de textos en español con posibles signos lingüísticos asociados a depresión. Usa MentalRiskES - Depression y un dataset X-Perú supervisado y etiquetado para comparar modelos entrenados con MentalRiskES, X y la combinación MentalRiskES+X.

## Estructura

- `services/`: anonimización, normalización peruana y filtros reutilizables.
- `scripts/pipeline/run_pipeline.py`: fases secuenciales de preparación, entrenamiento, evaluación y reportes.
- `backend/app.py`: API Flask mínima con `/predict`.
- `frontend/`: React/Vite mínimo para clasificar texto manual.
- `data/processed/`: CSVs procesados.
- `outputs/models/`: modelos y configuraciones.
- `outputs/metrics/`: métricas, matriz de confusión resumida y análisis de errores.
- `outputs/reports/`: reportes de datasets.

## Instalación Python

```bash
python -m pip install -r requirements.txt
```

Para ejecutar solo el baseline y backend bastan:

```bash
python -m pip install pandas numpy scikit-learn joblib flask flask-cors
```

Las dependencias `transformers`, `datasets` y `torch` solo son necesarias para fine-tuning real de BETO.

## Pipeline Por Fases

Fase 0 verifica y prepara datasets:

```bash
python scripts/pipeline/run_pipeline.py --phase 0
```

Salidas:

- `data/processed/mentalriskes_depression_phase0.csv`
- `data/processed/x_peru_labeled.csv`
- `outputs/reports/dataset_preparation_report.md`

Fase 1 corresponde a los módulos:

- `services/anonymizer.py`
- `services/normalizer.py`
- `services/filters.py`

Fase 2 genera los datasets supervisados finales:

```bash
python scripts/pipeline/run_pipeline.py --phase 2
```

Salida:

- `data/processed/mentalriskes_depression_supervised.csv`
- `data/processed/x_peru_supervised.csv`
- `data/processed/mentalriskes_x_supervised.csv`
- `outputs/metrics/supervised_split_counts.csv`

Fase 3 entrena tres variantes Logistic Regression + TF-IDF y deja las tres variantes BETO configuradas en dry-run:

```bash
python scripts/pipeline/run_pipeline.py --phase 3
```

Fine-tuning real de BETO:

```bash
python scripts/pipeline/run_pipeline.py --phase 3 --train-beto-live --epochs 3
```

Fase 4 evalúa el baseline y resume BETO si está en dry-run:

```bash
python scripts/pipeline/run_pipeline.py --phase 4
```

Fase 8 genera reportes finales:

```bash
python scripts/pipeline/run_pipeline.py --phase 8
```

Ejecución completa reproducible:

```bash
python scripts/pipeline/run_pipeline.py --phase all
```

## Estado Actual Verificado

- MentalRiskES - Depression procesado: 486 sujetos útiles.
- Split estratificado: train 340, dev 73, test 73.
- X-Perú supervisado: 1000 textos, columnas correctas, anonimización validada y etiqueta `label_binary`.
- X-Perú distribución: `contexto_peruano` 350, `geo_peru` 300, `jerga_peruana` 350.
- X-Perú etiquetas: clase 0 = 567, clase 1 = 433.
- Variantes Logistic Regression + TF-IDF: `logreg_tfidf_mentalrisk_only`, `logreg_tfidf`, `logreg_tfidf_x_only`.
- Cada variante usa n-gramas de palabras `1-3`, n-gramas de caracteres `3-5` y umbral elegido en dev.
- Métricas LogReg en test combinado: MentalRiskES F1 `0.635`, MentalRiskES+X F1 `0.933`, X F1 `0.908`.
- Métricas BETO en test combinado: MentalRiskES F1 `0.772`, MentalRiskES+X F1 `0.917`, X F1 `0.918`.
- Variantes BETO entrenadas: `beto_mentalrisk_only`, `beto_mentalrisk_x`, `beto_x_only`.

## Backend Flask

```bash
python backend/app.py
```

Endpoint:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"@usuario me siento cansado y sin ganas de hacer nada xq no puedo dormir","normalize":true}'
```

Respuesta:

- `class`
- `label`
- `score`
- `threshold`
- `confidence_margin`
- `text_anonymized`
- `text_normalized`
- `disclaimer`

El backend no almacena textos ni datos de usuarios.

Interpretación rápida:

- `score` es la probabilidad estimada de clase positiva.
- `threshold` es el punto de corte elegido con el set dev; actualmente no es `0.5`, sino `0.66`.
- `confidence_margin` es la distancia entre `score` y `threshold`.
- Si el margen es bajo, por ejemplo menor a `0.05`, la predicción debe tratarse como incierta aunque la clase salga positiva o negativa.

## Frontend React

```bash
cd frontend
npm install
npm run dev
```

Por defecto consume `http://127.0.0.1:5000`. Se puede cambiar con `VITE_API_URL`.

Build verificado:

```bash
cd frontend
npm run build
```

## X-Perú

Puede construirse directamente desde el script de X, en modo de dataset supervisado:

```bash
python scripts/experiments/collect_x_peru.py --build-dataset
```

El CSV usado por la comparación es:

```bash
data/processed/x_peru_labeled.csv
```

Columnas:

```text
id_internal, query_group, context_signal, source_dataset, text_anonymized, text_normalized, word_count, label_binary
```

Ese modo conserva los tres grupos originales de consulta (`contexto_peruano`, `geo_peru`, `jerga_peruana`), la proporción 35/30/35, agrega `label_binary` y aplica filtro de n-gramas para reducir patrones detectables en los textos finales.

El colector de X real se mantiene como trazabilidad histórica:

```bash
scripts/experiments/collect_x_peru.py
```

Dry-run:

```bash
python scripts/experiments/collect_x_peru.py --target-total 30 --dry-run
```

Live-run:

```bash
python scripts/experiments/collect_x_peru.py --target-total 30 --live --max-api-calls 3
```

La nueva comparación usa X-Perú para las variantes `logreg_tfidf_x_only`, `beto_mentalrisk_x` y `beto_x_only`.
