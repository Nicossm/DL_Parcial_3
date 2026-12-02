# Evaluación Parcial 3: RNN y Transformers (DLY0100 Deep Learning)

Dos notebooks de Google Colab, uno por entregable. Ambos se ejecutaron completos en una GPU T4 y se entregan con sus salidas.

| Notebook | Modelo | Datos | Tarea |
|---|---|---|---|
| `Entregable_3_1_runned.ipynb` | LSTM | El Quijote (texto plano) | Predecir el siguiente carácter y generar texto |
| `Entregable_3_2_runned.ipynb` | Transformer encoder-decoder | DailyDialog (CSV) | Generar la respuesta a una frase de un diálogo |

## Cómo ejecutarlos

Los datos no están en el repositorio. Hay que subirlos a Google Drive con estas rutas, porque los notebooks montan Drive y los leen desde ahí:

- 3.1: `MyDrive/Don Quijote de la Mancha.txt`
- 3.2: `MyDrive/dataset 3ra evaluacion/` con `train.csv`, `validation.csv` y `test.csv`

Después basta con abrir el notebook en Colab, elegir un entorno con GPU y ejecutar todas las celdas. El 3.2 instala `rouge-score` en su primera celda; lo demás viene con Colab.

## 3.1: modelo de lenguaje por caracteres con LSTM

Completamos el esqueleto entregado por el profesor. El texto se pasa a minúsculas (61 caracteres distintos) y se corta en ventanas de 30 caracteres, cada una con el carácter que viene después como objetivo. De las 2.071.168 ventanas se usan 500.000 al azar, codificadas en one-hot.

El modelo es una LSTM de 128 unidades seguida de una capa Dense con softmax sobre los 61 caracteres, entrenada con Adam y entropía cruzada. Se entrenó 20 épocas con lotes de 128, unos 25 segundos por época. Al final de cada época genera 300 caracteres con temperaturas 0,2, 0,5, 1,0 y 1,2.

La loss bajó de 2,18 a 1,35. Elegir al azar entre 61 caracteres daría 4,11. Con temperatura 0,5, desde la época 10 la mayoría de las palabras generadas existen. Además, el modelo aprendió detalles del libro, como completar "dulcinea del toboso" o marcar los diálogos con guiones ("-dijo don quijote-,"). Con temperatura 0,2 el texto se repite en bucles, con 1,2 es casi ruido, y 0,5 dio el mejor resultado.

Cambios respecto del esqueleto:

- El enlace de OneDrive del enunciado responde con error 403, así que el texto se lee desde Drive.
- El one-hot usa `dtype=bool`, que ocupa unos 0,9 GB en vez de los 7,3 GB del `float64` por defecto.
- La generación usa `predict_on_batch` en vez de `predict`, porque se llama 1.200 veces por época.

## 3.2: Transformer encoder-decoder sobre DailyDialog

Cada par de frases consecutivas de un diálogo es un ejemplo: la frase *i* entra al encoder y el decoder debe generar la frase *i+1*. Quedan 76.052 pares de entrenamiento, 7.069 de validación y 6.740 de test. El vocabulario tiene 8.000 palabras y las frases se cortan en 34 tokens, el percentil 95 del largo más uno.

El modelo está armado con capas de Keras: embeddings de 128 dimensiones con posición aprendida, bloques de encoder con autoatención y feed-forward, y bloques de decoder con autoatención causal, atención cruzada sobre el encoder y feed-forward. Las máscaras de padding se pasan a cada capa de atención. La pérdida ignora el padding y `EarlyStopping` corta cuando la `val_loss` deja de mejorar.

Probamos 11 configuraciones: `num_heads` en {2, 4, 8} por `ff_dim` en {32, 64, 128} con 2 capas, y la mejor de esas con 1 y con 3 capas. Las respuestas se generan con decodificación greedy y se evalúan con BLEU-1, BLEU-2, BLEU-4, ROUGE-1, ROUGE-L y distinct-2.

Resultados en test:

| Configuración (cabezas, ff_dim, capas) | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-L | distinct-2 |
|---|---|---|---|---|---|---|
| Base (4, 128, 2) | 0,1132 | 0,0430 | 0,0107 | 0,1213 | 0,1153 | 0,075 |
| Menor `val_loss` (4, 128, 3) | 0,1089 | 0,0394 | 0,0096 | 0,1108 | 0,1068 | 0,049 |

La configuración con menor `val_loss` generó peor que la base en todas las métricas. La loss se mide dándole al decoder la respuesta real, pero al generar usa sus propias palabras, y el modelo de 3 capas cayó en bucles: 393 de sus respuestas en test son "i think so ." seguido de puntos hasta el largo máximo. Con BLEU o ROUGE en validación habría ganado (8, 128, 2).

Las respuestas son genéricas: la base contesta "i think so ." en 583 de los 6.740 casos de test. Los valores bajos de BLEU y ROUGE también se explican porque cada contexto tiene una sola respuesta de referencia y en una conversación caben muchas respuestas válidas.

Cambios respecto del esqueleto:

- DailyDialog no está en TensorFlow Datasets, así que se usan los CSV entregados. Las frases se extraen con una expresión regular, porque la columna `dialog` es el texto de un array de NumPy sin comas y `ast.literal_eval` las juntaba.
- La pérdida pasa de `categorical_crossentropy` a `SparseCategoricalCrossentropy` con `ignore_class=0`, porque las etiquetas one-hot de 8.000 clases no caben en memoria.
- La validación usa `validation.csv`. El esqueleto validaba con test, que aquí queda solo para la evaluación final.
- `transformer_encoder` recibe y devuelve tensores, para poder apilar capas.

## Limitaciones

- En el 3.1 solo se mide la loss de entrenamiento, como indica el enunciado, así que no se sabe cómo rinde el modelo con texto que no vio.
- En el 3.2 cada configuración se entrenó una vez con la misma semilla, y diferencias de 0,01 en `val_loss` pueden cambiar en otra corrida.
- La generación del 3.2 es solo greedy. Probar muestreo con temperatura, como en el 3.1, quedó pendiente.
