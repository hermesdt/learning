# 02 · PocketRL: RLVR barato en una sola GPU

**Qué es:** [PocketRL](https://github.com/dualverse-ai/pocketrl) (Apache-2.0, publicado el 2026-11-27) entrena
modelos con RLVR, es decir, aprendizaje por refuerzo con recompensas que se comprueban automáticamente.
Según sus autores, entrena un modelo de 7B en una sola RTX 5090 en 7,3 h por 4,71 $, y gasta un 84 % menos de
memoria persistente (113 GiB → 18 GiB) gracias a dos trucos: ActGRA, que comprime el gradiente, y pesos de
16 bits con un "resto de redondeo" en vez de pesos maestros de 32 bits.

**Objetivo:** entender el bucle de RLVR de PocketRL con tu propia tarea y recompensa, y medir tú mismo el
ahorro de memoria.

**Veredicto del research:** vigilar, o probarlo si tienes una GPU de 32 GB. Por eso el proyecto va por niveles:

| Nivel | Qué haces | Hardware | Tiempo aprox. |
|---|---|---|---|
| 0 | Ejecución de juguete para ver el bucle | CPU o Mac | minutos |
| 1 | Tu tarea Countdown con 1.5B y tu recompensa | 1 GPU 32 GB (RTX 5090) u 80 GB (H100) | 1–3 h |
| 2 | Memoria: ActGRA vs dense | La misma GPU | 30 min |
| 3 | Réplica del 7B del paper | 1 RTX 5090 o H100 | 7,3 h según el paper |

Los tiempos de los niveles 1 y 2 son estimaciones mías, no del paper. Si no tienes GPU, se alquila una
RTX 5090 o una H100 por horas en un proveedor de GPUs en la nube.

## Qué hay en la carpeta

| Archivo | Qué hace |
|---|---|
| `setup.sh` | Clona PocketRL en `vendor/` (fijado al commit `ab1aa2d`, no se sube al repo) e instala en `.venv`. |
| `make_task.py` | Genera la tarea **Countdown**: llegar a un número con + − × ÷ y unos números dados. Todas las filas tienen solución. |
| `rewards.py` | Recompensas verificables con la interfaz de PocketRL: `countdown` (1 o 0) y `countdown_shaped` (0,1 si la expresión es válida pero no da el número). |
| `summarize_run.py` | Resume `metrics.jsonl` de una ejecución: recompensa al principio y al final, longitud de respuesta y tiempo. |
| `memwatch.sh` | Mide el pico de memoria de GPU de un comando con `nvidia-smi` (el `metrics.jsonl` de PocketRL no la guarda). |

## Nivel 0 · Ver el bucle en CPU

```bash
cd 02-pocketrl-rlvr
./setup.sh cpu               # o: ./setup.sh mac
source .venv/bin/activate
pocketrl train quickstart    # modelo diminuto, 3 updates, suma módulo 4
python summarize_run.py runs/quickstart
```

Lee `vendor/pocketrl/pocketrl/trainer.py`: cada update muestrea varias respuestas por pregunta, las puntúa con
la recompensa y aplica una actualización Dr. GRPO.

## Nivel 1 · Tu tarea con tu recompensa

```bash
./setup.sh cuda && source .venv/bin/activate
python make_task.py          # data/countdown_train.jsonl (2000) y data/countdown_test.jsonl (200)

# Antes de entrenar: cuánto acierta el modelo base en test
pocketrl eval paper-1.5b --gpus 1 --data data/countdown_test.jsonl --reward rewards.py:countdown \
  --samples 4 --max-new-tokens 1024 --output runs/base-eval.jsonl

# Entrenar 150 updates
pocketrl train paper-1.5b --gpus 1 --data data/countdown_train.jsonl --reward rewards.py:countdown \
  --max-new-tokens 1024 --updates 150 --output runs/countdown-1.5b
python summarize_run.py runs/countdown-1.5b

# Después: lo mismo con el modelo entrenado
pocketrl eval paper-1.5b --gpus 1 --checkpoint runs/countdown-1.5b --data data/countdown_test.jsonl \
  --reward rewards.py:countdown --samples 4 --max-new-tokens 1024 --output runs/trained-eval.jsonl
```

Qué mirar:

- `reward` debería subir. Si `frac_reward_zero_std` se queda cerca de 1, todas las respuestas de cada pregunta
  sacan la misma nota y no hay señal que aprender: la tarea es demasiado fácil o demasiado difícil. Cambia la
  dificultad con `python make_task.py --numbers 3` (más fácil) o `--numbers 5` (más difícil).
- Prueba `--reward rewards.py:countdown_shaped` y compara: ¿el crédito parcial acelera el aprendizaje o hace que
  el modelo se conforme con expresiones válidas pero incorrectas?
- Mira `completions/mean_length`: ¿razona más o menos a medida que entrena?

## Nivel 2 · Medir el ahorro de memoria

```bash
./memwatch.sh runs/mem-actgra.csv -- pocketrl train paper-1.5b --gpus 1 --updates 5 --output runs/mem-actgra
./memwatch.sh runs/mem-dense.csv  -- pocketrl train paper-1.5b --gpus 1 --updates 5 --method dense --output runs/mem-dense
python summarize_run.py runs/mem-actgra runs/mem-dense
```

Compara el pico de memoria y los segundos por paso. El paper lo midió en 7B; aquí lo ves a escala 1.5B, donde
la diferencia será menor en GiB.

## Nivel 3 · Réplica del paper

```bash
pocketrl train paper-7b --gpus 1 --seed 42 --output runs/7b-seed42        # 500 updates, 7,3 h en una RTX 5090 según el paper
pocketrl eval paper-7b --gpus 1 --checkpoint runs/7b-seed42 --samples 8 --output runs/7b-seed42-eval.jsonl
```

El paper da un 79,9 % en MATH-500 para este modelo. Guarda checkpoints cada 50 updates; si se corta, repite el
comando con `--resume`.

## Avisos

- Todo lo que hay aquí está probado sin GPU: el generador, la recompensa (con casos válidos, inválidos y
  trampas como `__import__` o `**`) y el resumen. **PocketRL en sí no se ha ejecutado** al montar este scaffold.
- Las cifras de coste, tiempo y precisión son de los autores. El proyecto salió hace poco y no hay
  reproducciones independientes conocidas.
- La primera ejecución descarga el modelo de Hugging Face (Qwen2.5-Math-1.5B o 7B) y los datos del paper.

## Referencias

- Repo: [dualverse-ai/pocketrl](https://github.com/dualverse-ai/pocketrl) · [web del proyecto](https://dualverse-ai.github.io/pocketrl/)
- Paper: [arXiv 2611.37942](https://arxiv.org/abs/2611.37942)
- Interfaz de recompensas y datos: `vendor/pocketrl/docs/data.md` tras el setup.
