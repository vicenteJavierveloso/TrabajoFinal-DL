
# Proyecto RA II: Experimentación con LLMs y Desarrollo de un Sistema RAG

### Electivo Profesional: Deep Learning

### Joel Torres Carrasco

## Descripción General del Proyecto

Los modelos de lenguaje de gran tamaño (Large *Language Models,* LLMs) permiten desarrollar aplicaciones capaces de interpretar preguntas y generar respuestas en lenguaje natural y representan el desarrollo tecnológico más disruptivo de la década. Sin embargo, sus respuestas pueden contener información incorrecta, carecer de respaldo documental o no considerar los antecedentes específicos de una organización.

Una estrategia para abordar estas limitaciones es la generación aumentada por recuperación (Retrieval-Augmented *Generation,* RAG), que integra la búsqueda de información en un corpus documental con la generación de respuestas mediante un LLM.

Cada equipo deberá experimentar con diferentes modelos de lenguaje preentrenados disponibles en Ollama como software de soporte de LLMs en entornos locales, comparar sus resultados bajo condiciones controladas y seleccionar uno para implementar un sistema RAG sobre una base predefinida de documentos públicos.

El proyecto considera dos etapas:

1\. Avance: construcción del corpus y comparación experimental de al menos tres LLMs.

2\. Entrega final: diseño, implementación, evaluación y despliegue de un sistema RAG con recuperación documental, referencias verificables, API y contenedores Docker.

No se exige entrenar un LLM desde cero ni realizar fine-tuning. El énfasis estará en la experimentación reproducible, la selección fundamentada de modelos, la recuperación de información y la integración de software.

## Selección del Corpus Documental

Cada equipo deberá buscar y seleccionar una base de información pública que permita formular preguntas y verificar sus respuestas. Se podrán utilizar manuales, informes, documentos institucionales, artículos u otros textos cuyo uso sea compatible con sus licencias.

Se deberá registrar: Nombre, temática y procedencia del corpus; URL de origen y fecha de acceso; Licencia o condiciones de utilización; Idioma, formatos, cantidad de documentos y extensión; Criterios de inclusión, exclusión y limpieza; e, identificadores que permitan localizar las fuentes.

El acceso público no implica automáticamente permiso de redistribución. Si una licencia no permite incorporar los documentos en la entrega, deberán proporcionarse sus enlaces y las instrucciones autorizadas para obtenerlos.

Dataset ejemplo:

Stanford Question Answering Dataset (SQuAD), disponible en Kaggle:

[https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset](<https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset>)

SQuAD 2.0, disponible en github:

[https://rajpurkar.github.io/SQuAD-explorer/](<https://rajpurkar.github.io/SQuAD-explorer/>)

Consideren trabajar con un subconjunto manejable y documentar su procedimiento de selección. Eliminar contextos duplicados antes de crear el índice. Mantener separados los documentos, las preguntas y las respuestas de referencia. No incorporar las respuestas de referencia ni las preguntas de evaluación como contenido del índice. Declarar que el corpus está en inglés. Si se traduce, documentar el procedimiento y revisar las traducciones. Reconocer que un benchmark público podría haber formado parte de los datos de preentrenamiento de algún modelo.

\* Se podrá proponer otro corpus, siempre que permita cumplir los mismos requisitos de trazabilidad y evaluación.

### Conjunto mínimo de evaluación para LLM y sistema RAG

Cada equipo deberá preparar:

Un corpus de al menos 10 unidades documentales o contextos distintos, con identificadores. Pueden ser de diferente dominio de aplicación.

Un conjunto de al menos 20 preguntas: 16 respondibles y 4 sin respuesta en el corpus. Una partición de 10 preguntas de desarrollo y 10 preguntas de prueba final (testeo), incluyendo en cada una 16 respondibles y 4 no respondibles.

Para cada pregunta respondible se deberá registrar la respuesta de referencia (deben formar parte del corpus recuperable), el documento pertinente y el fragmento que contiene la evidencia. Para las preguntas no respondibles se deberá justificar la ausencia de evidencia.

## Avance – Experimentación y Selección de LLMs

### *Plazo: miércoles 09 de diciembre de 2026, hasta las 23:59 hrs*

El avance consiste en construir el corpus, definir un protocolo experimental y comparar al menos tres modelos preentrenados ejecutados mediante Ollama mediante prompts.

1\. (20 puntos) Problema y corpus de evaluación.\
Definir problemática, usuarios y objetivo del asistente.

Describir fuentes, licencias, características, limpieza y organización del corpus.

Preparar preguntas y respuestas de referencia, identificando fuentes y particiones de evaluación.

2\. (20 puntos) Selección y configuración de LLMs.

Seleccionar al menos tres modelos de familias y organizaciones distintas, incluyendo dos tamaños en número de parámetros.

Registrar nombre, desarrollador, etiqueta, identificador disponible, tamaño, cuantización y licencia.

Documentar temperatura, top\_p, top\_k, num\_ctx, num\_predict, semilla y modo de razonamiento; indicar parámetros no aplicables.

Informar hardware, sistema operativo y versión de Ollama.

3\. (25 puntos) Experimento comparativo.

Utilizar las mismas 20 preguntas de desarrollo, contextos e instrucciones para todos los modelos.

Incluir casos con y sin evidencia suficiente; exigir respuestas documentadas o abstención. Evitar truncamientos y justificar diferencias de configuración entre modelos.

Ejecutar cada pregunta dos veces por modelo: mínimo 120 respuestas.

Guardar respuestas, contextos, configuraciones, tiempos y errores en CSV o JSON; distinguir carga del modelo e inferencia, o declarar su medición conjunta.

4\. (25 puntos) Análisis de resultados.

Medir corrección mediante Exact Match, F1 por tokens o una pauta explícita de evaluación humana.

Evaluar respaldo documental y abstención, diferenciando evidencia del corpus y conocimiento previo.

Comparar latencia y recursos medidos, declarando limitaciones.

Presentar tablas, gráficos y al menos cinco casos representativos de aciertos, errores o diferencias.

5\. (10 puntos) Selección fundamentada.

Construir una matriz de decisión ponderada: calidad, respaldo documental, abstención, latencia, recursos y licencia.

Justificar el modelo elegido para RAG, sus limitaciones y los compromisos de la elección.

## Entrega Final: Sistema RAG Funcional

### *Plazo: martes 15 de diciembre de 2026, hasta las 10:30 hrs*

La entrega final deberá integrar el modelo seleccionado con un mecanismo automático de recuperación de información sobre el corpus definido en el avance.

1\. (10 puntos) Arquitectura e implementación RAG.\
Diagramar componentes, responsabilidades y flujo.

Implementar lectura, limpieza, fragmentación, embeddings, indexación, recuperación y generación, diferenciando los modelos de embeddings y generación.

Demostrar una consulta completa con respuesta y referencias.

2\. (10 puntos) Organización y trazabilidad documental.

Organizar originales, textos, fragmentos, vectores y metadatos; asignar indexación. Conservar título, procedencia, versión o fecha y ubicación de la evidencia (página o sección). Justificar tamaño, unidad y solapamiento de fragmentos; controlar duplicados y documentar la actualización del índice.

3\. (30 puntos) Recuperación y verificación de fuentes.

Comparar dos configuraciones de recuperación con el mismo LLM y parámetros; seleccionar la definitiva utilizando exclusivamente las preguntas de desarrollo.

Medir Recall@k y Precision@k sobre preguntas respondibles, definiendo evidencia relevante y denominadores.

Evaluar las 20 preguntas reservadas, comparando el mismo modelo sin documentos con RAG.

4\. (10 puntos) API y acceso al sistema.

Implementar FastAPI con endpoints de consulta y estado; validar entradas y manejar errores, ausencia de índice y fallas de Ollama.

Retornar respuestas, identificadores, fragmentos y referencias mediante una interfaz que permita inspeccionar las fuentes.

5\. (20 puntos) Aseguramiento, Docker y reproducibilidad.

(8 puntos) Calidad y seguridad: probar consultas válidas, entradas vacías, falta de evidencia, actualización documental, fallas de servicios y un caso de *prompt injection;* analizar resultados.

(8 puntos) Docker: entregar Dockerfile y Docker Compose; documentar puertos, variables, volúmenes, persistencia y carga de modelos.

(4 puntos) Reproducibilidad: indicar dependencias, instalación, indexación, ejecución, uso y limitaciones; incluir un video de 2 a 4 minutos.

6\. (20 puntos) Presentación final del proyecto (10 minutos máximo). Desarrollo del proyecto

Análisis de los modelos utilizados

Criterios individuales (oratoria, dominio del tema y responder preguntas)

### Consideraciones del proyecto en cada entrega

Grupo de 2 o 3 integrantes.

Código fuente completo del sistema (Git/Github)

Informe con evidencias de las experiencias (puede ser un Jupyter Notebook integrando Ollama) y desarrollo del proyecto

Las entregas se realizan en Ulagosvirtual.cl

Las presentaciones finales se realizarán en la clase del martes 15 de Diciembre en clase

## Referencias y Recursos útiles

Catálogo de modelos de Ollama:\
[https://ollama.com/library](<https://ollama.com/library>)

Documentación de Ollama:\
[https://docs.ollama.com/](<https://docs.ollama.com/>)

SQuAD en Kaggle: [https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset](<https://www.kaggle.com/datasets/stanfordu/stanford-question-answering-dataset>)

Sitio original de SQuAD y SQuAD 2.0:\
[https://rajpurkar.github.io/SQuAD-explorer/](<https://rajpurkar.github.io/SQuAD-explorer/>)

Documentación de FastAPI:\
[https://fastapi.tiangolo.com/](<https://fastapi.tiangolo.com/>)

Documentación de Docker:\
[https://docs.docker.com/](<https://docs.docker.com/>)
