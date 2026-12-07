# 01 · GEPA con fotos de comida

**Objetivo:** optimizar el prompt de un estimador de calorías a partir de fotos con
[GEPA `optimize_anything`](https://github.com/gepa-ai/gepa) y comprobar que la mejora aguanta en un
test que GEPA nunca ve.

**Tiempo:** 2–4 h. **Necesitas:** Python 3.10–3.14 y una API key de un proveedor con un modelo de visión
(OpenAI, Gemini, Anthropic… cualquiera que soporte [LiteLLM](https://docs.litellm.ai/docs/providers)).

**Métrica de éxito:** el error baja en **test**, no solo en validación. GEPA elige el mejor prompt por su
nota en validación, así que parte de esa mejora puede ser ruido de selección (la "maldición del ganador").

## Cómo funciona

```mermaid
flowchart LR
    D[download_data.py<br/>~150 platos] --> S[train 50 · val 50 · test 50]
    S -->|train: feedback<br/>val: selección| O[optimize.py<br/>GEPA optimize_anything]
    O --> P[prompts/optimized_prompt.txt]
    P --> C[compare.py<br/>seed vs optimizado en val y test]
    S -->|test: solo aquí| C
```

| Archivo | Qué hace |
|---|---|
| `download_data.py` | Descarga solo `realsense_overhead/<dish>/rgb.png` y `metadata/dish_metadata_cafe1.csv` del bucket público de Nutrition5k por HTTPS, y divide los platos en train/val/test. Solo usa la librería estándar. |
| `prompts/seed_prompt.txt` | Prompt base: pide `{"kcal": número}`. |
| `common.py` | Llamada al modelo de visión (LiteLLM), parseo del JSON, métrica por plato y caché en disco. |
| `evaluate.py` | Nota de un prompt en un split: error absoluto medio (MAE) y JSON inválidos. |
| `optimize.py` | Lanza `optimize_anything` con train como feedback y val como selección. |
| `compare.py` | Seed vs optimizado en val y test, con intervalo bootstrap y el diff del prompt. |

**Métrica:** por plato, `score = -|kcal_predichas - kcal_reales|`, con tope de 1000. Un JSON inválido
puntúa -1000. Cada error se registra con `oa.log(...)`, y además el modelo que propone cambios ve
los ingredientes reales, la masa y la foto de cada plato de train (puedes quitar la foto con `--no-images`).

## Pasos

```bash
cd 01-gepa-food-calories

# 1. Datos (no van al repo: data/ está en .gitignore). ~150 imágenes, unos 60 MB.
python3 download_data.py

# 2. Entorno
uv sync                      # o: python3 -m venv .venv && .venv/bin/pip install "gepa[full]==0.1.4" python-dotenv
cp .env.example .env         # pon tu API key y los modelos
source .venv/bin/activate

# 3. Línea base
python evaluate.py --split val

# 4. Optimizar (~100 llamadas a la métrica)
python optimize.py --budget 100

# 5. Comparar en test y leer qué cambió
python compare.py            # también se guarda en results/compare.md
```

## Ojo con el presupuesto

En GEPA, `max_metric_calls` cuenta **cada plato evaluado**, no cada prompt. Con 50 platos de validación:

- Evaluar el prompt base en val ya gasta 50 llamadas.
- Cada iteración prueba el candidato en un minibatch de train (3 platos por defecto), y si mejora lo
  evalúa en toda la validación (otras 50).

Con `--budget 100` solo cabe uno o dos candidatos aceptados. Para ver una optimización real, prueba
`--budget 300`–`500`, o baja la validación a ~30 platos con `python download_data.py --n 90` (30/30/30).
Las predicciones se guardan en `.cache/`, así que repetir una evaluación con el mismo prompt no cuesta nada.

## Qué mirar al final

- ¿Baja el MAE en test, y el intervalo del cambio queda por debajo de 0?
- ¿La mejora en val es mucho mayor que en test? Esa diferencia es lo que te comió el ruido de selección.
- Lee el diff: ¿el prompt aprendió reglas generales (tamaño de ración, aceite y salsas, densidad del
  plato) o memorizó platos concretos?
- Los ficheros de `runs/<fecha>/` guardan todos los candidatos que probó GEPA.

## Referencias

- [GEPA](https://github.com/gepa-ai/gepa): README y `gepa/optimize_anything.py` (v0.1.4).
- [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k): dataset, en `gs://nutrition5k_dataset`.
  Alternativa con gsutil: `gsutil cp gs://nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/<dish>/rgb.png .`
