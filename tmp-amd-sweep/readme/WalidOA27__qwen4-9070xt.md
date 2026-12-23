# Qwen4 en una Radeon RX 9070 XT de 16 GB

[Radiance y Unbound](radiance/README.md) · [Configuración](radiance/radiance.yaml) · [Velocidad](results/radiance.csv) · [Pruebas de agente](results/workers.csv) · [English guide](docs/english.md)

## Perfil principal · Unbound 1.4 con Radiance

**Qwen4-35B-A3B · IQ4R-V4 · DFlash2 · tabla PLE BF16 en NVMe · 212.992 tokens**

En la RX 9070 XT de 16 GB con 32 GB de RAM, esta conversión local alcanzó **258,69 tok/s en Python** y **161,29 tok/s en prosa**. En una petición de 200.611 tokens el primer token llegó a los 23,53 s y la generación alcanzó 144,54 tok/s. El perfil de agente resolvió 12/12 casos sintéticos con razonamiento bajo.

| Motor y modelo | Python | Python con muestreo | Prosa | Agente |
|---|---:|---:|---:|---:|
| **Radiance · Unbound 1.4** | **258,69** | **295,43** | **161,29** | **12/12** |
| Radiance · Qwen4 base | 221,48 | 258,19 | 156,16 | 11/12 |
| TabbyAPI · EXL3 | 105,75 | 104,56 | 84,14 | 11/12 |

Medias de generación del cliente en tok/s, tres repeticiones por columna, sin incluir la espera del primer token. [Guía de Radiance](radiance/README.md) con procedencia de los pesos, límites de memoria, configuración para Hermes y pruebas a 200k. El archivo convertido de 58,75 GiB se generó localmente y no se distribuye aquí. El lanzador Docker de este repositorio corresponde a EXL3.

## Alternativa instalable · EXL3 con TabbyAPI

[Metodología](docs/mediciones.md) · [48 mediciones en CSV](results/measurements.csv) · [Configuración de TabbyAPI](config/qwen4.yml)

**Qwen4-35B-A3B · EXL3 3.65 bpw · DFlash2 · 128K · Linux · 32 GB de RAM**

En un Ryzen 7 9800X3D con el escritorio activo, el perfil equilibrado generó **5.064 tokens en 55,09 s** frente a 68,47 s con la configuración de partida. Son **91,92 tok/s de extremo a extremo**, un 24,3 % más, con un 19,5 % menos de tiempo de espera en el conjunto de pruebas.

La elección depende del uso. Para una mezcla de conversación y programación elegiría `balanced`. Para conversación y razonamiento probaría primero `reasoning`. Si generas sobre todo código a temperatura cero, conserva también `baseline` como referencia.

### Rendimiento de los perfiles EXL3

Las cuatro columnas centrales son medianas de generación de TabbyAPI en tok/s. La última columna mide todos los tokens divididos por el tiempo total de las 12 peticiones desde el cliente, incluida la lectura de los mensajes.

| Perfil | Conversación | Python LRU | Razonamiento | Python con fechas | Cliente |
|---|---:|---:|---:|---:|---:|
| `baseline` | 69,05 | **118,43** | 78,43 | 79,04 | 73,96 |
| `fixed3` | 86,37 | 96,10 | 93,51 | 87,67 | 87,34 |
| **`balanced`** | 82,37 | 107,30 | 85,43 | **105,67** | **91,92** |
| `reasoning` | **87,24** | 108,96 | **102,74** | 83,65 | 88,24 |

¿Por qué a veces veo menos de 100 tok/s? En `balanced`, la mediana de aceptación de las propuestas de DFlash2 fue del 24 % en conversación y del 75 % en Python LRU. Cuando se aceptan menos propuestas, el modelo avanza menos en cada paso. El razonamiento también consume tokens y tiempo antes de mostrar la respuesta.

En otra prueba, el modelo recuperó una clave en mitad de **122.787 tokens sin caché**. TabbyAPI midió 3.100 tok/s de lectura y 97,67 tok/s de generación. El primer token llegó al cliente en 39,84 s. [Detalles y límites de la comparación](docs/mediciones.md).

### Arranque de EXL3 con Docker

El banco de pruebas original utilizó el sistema de archivos de la imagen OCI con Bubblewrap y systemd. Este repositorio incluye un lanzador para Docker que usa la misma imagen, fijada por digest. La [receta de parth-thakre](https://github.com/parth-thakre/exl3-rdna4-recipes/tree/3510109d2bc2aabd56f139dbc22efbd9589b73be) aporta el motor y los parches para RDNA4.

El lanzador requiere Linux x86-64, Bash, Docker convencional con acceso a los dispositivos AMD, una RX 9070 XT, `/dev/kfd`, `/dev/dri`, Python 3.10+ para las pruebas y almacenamiento SSD. Prevé unos 40 GB para los pesos y unos 17 GB para la imagen descomprimida, más espacio temporal. La tabla n-gram se lee del disco durante la inferencia. Usa un NVMe si es posible.

```bash
git clone https://github.com/WalidOA27/qwen4-9070xt.git
cd qwen4-9070xt
./run.sh download
./run.sh reasoning
```

El primer inicio puede tardar varios minutos. Abre el [chat local](http://127.0.0.1:8096/ui/) o prueba la API desde otra terminal en el mismo directorio.

```bash
curl -fsS http://127.0.0.1:8096/health
python3 benchmark.py smoke
```

**Empieza por el reparto dinámico.** Usa `reasoning` con tus tareas habituales hasta que aparezca un JSON en `~/.cache/qwen4-9070xt/cache/exllamav3/expert_stats/`. El motor aprende qué expertos se usan más. El perfil fijo puede arrancar sin ese historial, pero el resultado puede ser distinto. Este repositorio no incluye estadísticas personales.

Para cambiar al perfil equilibrado, detén la instancia en curso y arranca la nueva.

```bash
docker stop qwen4-9070xt
./run.sh balanced
```

| Perfil | Propuestas por paso | Expertos CPU / GPU por capa | Reparto |
|---|---:|---:|---|
| `baseline` | 7 | 144 / 112 | Dinámico |
| `fixed3` | 3 | 136 / 120 | Fijo |
| `balanced` | 4 | 136 / 120 | Fijo |
| `reasoning` | 3 | 136 / 120 | Dinámico |

Los nombres identifican configuraciones del motor. El cliente sigue controlando el razonamiento en los cuatro perfiles. Todos admiten una petición activa, 130.816 tokens utilizables entre entrada y salida, caché Q4, herramientas y lectura en bloques de 2.048 tokens. La visión está desactivada.

- **Datos** — Para cambiar de disco, exporta `DATA_DIR=/ruta/absoluta` antes de la descarga y en cada arranque. Contendrá `models/` y `cache/`.
- **API** — Usa `http://127.0.0.1:8096/v1` y el modelo `Qwen4-35B-A3B-EXL3-3.65bpw`. El servicio carece de autenticación. Mantén el puerto publicado solo en localhost.
- **Configuración** — `./run.sh balanced --config` imprime el YAML para Docker sin arrancar el motor. Para uso nativo el [YAML base](config/qwen4.yml) escucha en loopback. El lanzador cambia el enlace dentro del contenedor y publica el puerto del host en `127.0.0.1`.
- **Memoria** — Docker limita la RAM a 18 GiB y la suma de RAM y swap a 18 GiB + 64 MiB cuando el sistema admite esos límites. El lanzador comprueba la memoria disponible al inicio. Si hay más de 2.840 MiB de VRAM ocupados, sube a 144 expertos en CPU. Consulta los [controles y diferencias con systemd](docs/mediciones.md#memoria-y-estabilidad).

## Repetir las mediciones

```bash
# Recalcular los resultados publicados sin GPU ni dependencias externas
python3 benchmark.py report
python3 benchmark.py report results/verification.csv

# Con el perfil balanced ya activo, ejecutar el lote y guardar solo métricas
python3 benchmark.py run balanced local/mi-prueba.csv
python3 benchmark.py report local/mi-prueba.csv
```

En una [repetición independiente con el cliente publicado](results/verification.csv), el mismo servidor completó 5.064 tokens en 53,65 s (94,40 tok/s). Se conserva aparte para mostrar la variación entre ejecuciones.

El nombre del perfil en el comando de prueba solo etiqueta el CSV. Cambia el servidor por separado y usa un archivo nuevo para cada ejecución. El cliente envía peticiones sintéticas al servidor local y descarta las respuestas tras medirlas.

## Créditos

- [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [TabbyAPI](https://github.com/theroyallab/tabbyAPI) y [exl3-rdna4-recipes](https://github.com/parth-thakre/exl3-rdna4-recipes). [Licencia de la receta de origen](docs/LICENSE-upstream).
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [cuantización EXL3 de turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4e07bf6fa3dcf1a1d9cd6d7c0a05e37854e2e493) y [DFlash2 de RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7).

Proyecto independiente de configuración y medición. Los pesos se descargan de sus repositorios de origen y conservan sus propios términos.
