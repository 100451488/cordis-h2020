# Cómo trabajar juntos en GitHub

## Conceptos básicos

- Repositorio: carpeta del proyecto con historial de cambios.
- Clonar: descargar el repositorio con su historial.
- Rama: espacio de trabajo para una tarea.
- Commit: registrar un cambio local.
- Push: subir commits a GitHub.
- Pull request o PR: solicitar revisión e integración de una rama.
- Merge: integrar la PR.
- Pull: traer cambios del repositorio a tu copia.

Hacemos un único repositorio, no uno por estudiante.

## 1. Darío crea el repositorio

En GitHub:
1. Pulsar New repository.
2. Nombre: cordis-h2020.
3. Puede empezar privado; deberá ser público para la entrega,
   según el enunciado.
4. No añadir README, .gitignore ni licencia desde GitHub:
   los archivos iniciales ya están preparados.
5. Crear el repositorio.
6. En Settings → Collaborators, invitar a Sandra, Héctor y Luis
   mediante sus usuarios reales.

En una terminal dentro de la carpeta local cordis-h2020:

    git init -b main
    git config user.name "NOMBRE REAL DE DARIO"
    git config user.email "EMAIL DE GITHUB DE DARIO"

Sustituir los textos por los datos reales. Se puede utilizar el
correo noreply que ofrece GitHub.

Registrar los documentos iniciales:

    git add .gitignore README.md CONTRIBUTING.md docs/equipo
    git diff --cached --stat
    git commit -m "Crear organización inicial del proyecto"

Conectar y subir. Sustituir USUARIO_DARIO:

    git remote add origin https://github.com/USUARIO_DARIO/cordis-h2020.git
    git push -u origin main

Este primer commit crea el punto de partida.
Los siguientes cambios se integran mediante PR.

La autenticación puede hacerse con GitHub Desktop, un gestor de
credenciales o SSH. No escribir tokens en archivos del proyecto.

## 2. Sandra, Héctor y Luis se unen

Cada persona:
1. Acepta la invitación de GitHub.
2. Clona el repositorio:

    git clone https://github.com/USUARIO_DARIO/cordis-h2020.git
    cd cordis-h2020

3. Configura su identidad local:

    git config user.name "TU NOMBRE"
    git config user.email "TU EMAIL"

No ejecutar git init de nuevo.
No crear otro repositorio con el mismo proyecto.
No copiar una carpeta antigua encima del clon actualizado.

El entorno Python se instalará al incorporar requirements.txt.
No ejecutar comandos que dependan de archivos aún no añadidos.

## 3. Primera PR: incorporar el código de fase 1

Darío crea la rama:

    git switch main
    git pull --ff-only origin main
    git switch -c setup/fase1

En esta rama se incorporarán los archivos del código inicial,
conservando su procedencia y el estado de comprobación sintética.

Añadir solo las rutas efectivamente creadas, revisar y subir:

    git add RUTAS_DE_LOS_ARCHIVOS
    git diff --cached
    git commit -m "Incorporar implementación inicial de fase 1"
    git push -u origin setup/fase1

RUTAS_DE_LOS_ARCHIVOS es un marcador: sustituirlo por rutas reales.

En GitHub:
- Abrir Pull requests → New pull request.
- Base: main.
- Compare: setup/fase1.
- Explicar qué se añade y qué se ha comprobado.
- Solicitar revisión a Sandra.

Héctor comprueba instalación y pruebas.
Luis comprueba la ejecución del notebook.
Darío integra cuando haya aprobación y se hayan resuelto los comentarios.

La incorporación del código no cierra fase 1:
faltará comprobar los datos reales.

## 4. Ciclo normal de una tarea

Antes de empezar, guardar o terminar cambios anteriores:

    git switch main
    git pull --ff-only origin main
    git switch -c feat/sandra-tfidf

El nombre de rama es un ejemplo. Cada tarea utiliza uno propio.

Después de editar y comprobar:

    git diff
    git add ARCHIVO_MODIFICADO
    git diff --cached
    git commit -m "Describir el cambio concreto"
    git push -u origin feat/sandra-tfidf

Abrir PR en GitHub. Se pueden subir varios commits a la misma rama:
actualizan la misma PR.

Usar Draft mientras falte trabajo.
Pedir revisión cuando el bloque esté listo.

No abrir una única rama que acumule todo el trabajo de una persona.
No trabajar directamente sobre main después del arranque.

## 5. Qué debe contener una PR

Título: cambio concreto.

Descripción:
- Problema y cambio realizado.
- Fase y tarea.
- Archivos principales.
- Comprobaciones ejecutadas y resultado.
- Datos sintéticos o reales.
- Prueba corta o ejecución completa.
- Decisiones modificadas.
- Artefactos invalidados, si corresponde.
- Pendientes y límites.
- Persona revisora.

No presentar cifras previstas como resultados medidos.

## 6. Actualizar una rama y resolver conflictos

Desde tu rama, con los cambios guardados:

    git fetch origin
    git merge origin/main

Si hay conflictos:
1. Leerlos con la persona que modificó la otra parte.
2. Conservar la combinación correcta.
3. Eliminar los marcadores de conflicto.
4. Ejecutar las comprobaciones.
5. Añadir los archivos resueltos, hacer commit y push.

Para cancelar un merge en conflicto:

    git merge --abort

No usar force push.
No aceptar toda una versión sin leerla.
Los notebooks se coordinan con su integrador; evitar editar
simultáneamente las mismas celdas.

## 7. Revisión e integración

- Toda PR necesita revisión de otra persona.
- Darío coordina los merges.
- Si Darío es autor, otra persona debe aprobar.
- Utilizar Squash and merge para integrar la tarea.
- Eliminar la rama remota cuando esté integrada.
- Todos actualizan main antes de iniciar la siguiente tarea.

Si el plan de GitHub lo permite, proteger main:
- PR obligatoria.
- Una aprobación.
- Conversaciones resueltas.
- Checks correctos cuando se añada la CI.
- Sin force push.

Si no permite esas protecciones, mantener las reglas por acuerdo.

## 8. Orden inicial de tareas y PR

Los identificadores siguientes son etiquetas de planificación,
no números reales de GitHub.

| Tarea | Autor | Revisor | Depende de |
| --- | --- | --- | --- |
| T01 Incorporar fase 1 | Darío | Sandra | Documentos iniciales |
| T02 Auditar Excel reales | Darío | Sandra | T01 y datos accesibles |
| T03 Grupos y particiones | Darío | Héctor | Fase 1 cerrada |
| T04 Exploración | Luis | Darío | T03 |
| T05 Baseline | Sandra | Darío | T03 |
| T06 TF-IDF + LR | Sandra | Darío | Fase 2 cerrada |
| T07 Word2Vec + LR | Sandra | Héctor | T06 |
| T08 Contexto + LR | Luis, con Sandra | Héctor | T06 |
| T09 MLP | Héctor | Luis | Fase 4 cerrada |
| T10 Fine-tuning | Héctor y Luis | Sandra | Fase 5 cerrada |
| T11 Extensión | Luis, con Sandra | Darío | Fase 6 cerrada |
| T12 Control de nivel 1 | Cada autor de modelo | Revisión cruzada | Selecciones L2 disponibles |
| T13 Congelar selección | Darío | Los otros tres | L1, L2 y extensión seleccionados |
| T14 Evaluación final | Darío coordina | Sandra y Luis | T13 |
| T15 Informe y defensa | Todos | Revisión conjunta | Resultados reales |

Darío crea las issues correspondientes y asigna responsable,
revisor y dependencias.

Word2Vec y contexto pueden avanzar en paralelo dentro de su fase,
coordinando cambios en archivos compartidos.

No consultar test antes de T13.

## 9. Qué no se sube

No subir:
- projects.xlsx, SciVocCodes.xlsx o H2020.zip.
- Copias del corpus preparado.
- Apuntes docentes.
- Predicciones por proyecto.
- Cachés, embeddings y pesos.
- Contraseñas o tokens.

Sí subir:
- Código y pruebas.
- Configuraciones sin secretos.
- Documentación.
- Tablas y figuras agregadas del informe.
- Registros ligeros de experimentos.

Revisar git status y git diff --cached antes de cada commit.
Comprobar también las salidas guardadas de los notebooks.

## 10. Alternativa con interfaz gráfica

GitHub Desktop permite seguir el mismo flujo:
Clone → Fetch/Pull → New branch → Commit → Push → Create pull request.

La revisión se hace en GitHub.
No cambia el reparto ni las dependencias.