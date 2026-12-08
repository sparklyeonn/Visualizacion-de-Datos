# StreamView Analytics — Visual Analytics para decisiones estratégicas sobre el catálogo digital

**ADY1104 — Visualización de Datos · Duoc UC 2026 · Evaluación Final Transversal**
Equipo: Alejandra González, Constanza González, Diego Villar · Docente: Guillermo Pinto

Solución de visualización que integra los catálogos de películas y series de StreamView Analytics
en un dashboard interactivo con KPIs, filtros, navegación, interacción por clic y una infografía
exportable, orientado a las decisiones de adquisición y marketing.

🔗 **Dashboard en línea:** https://visualizacion-de-datos-85rv.onrender.com/
*(si estuvo inactivo, la primera carga puede tardar cerca de un minuto)*

---

## Estructura del proyecto

```
├── data/
│   ├── netflix_movies_detailed_up_to_2025.csv     # 16.000 películas, 18 variables
│   └── netflix_tv_shows_detailed_up_to_2025.csv   # 16.000 series, 16 variables
├── dashboard/
│   ├── app.py          # Dashboard interactivo (Dash + Plotly) e infografía (Matplotlib)
│   └── assets/         # Estilos y modo claro/oscuro
├── notebooks/
│   └── 01_Exploracion_inicial.ipynb   # Análisis exploratorio inicial (EP1)
├── images/             # Figuras del informe (fig01 a fig15), capturadas del dashboard
├── requirements.txt    # Dependencias
└── README.md
```

Toda la lógica de carga, limpieza y cálculo está en `dashboard/app.py`. Como el proyecto
corresponde a una sola aplicación, se mantuvo en un archivo para no alterar la configuración
del despliegue.

## Cómo ejecutar

Requisitos: Python 3.10 o superior.

```bash
pip install -r requirements.txt
python dashboard/app.py
```

Luego abrir http://127.0.0.1:8050 en el navegador.

Para abrir el notebook exploratorio: `pip install jupyter` y luego `jupyter notebook notebooks/`.

## Vistas del dashboard

| Vista | Contenido |
|---|---|
| **Catálogo** | KPIs, distribución por tipo, distribución de calificaciones y ranking de géneros por volumen |
| **Geografía e Idiomas** | Popularidad mediana por país, ranking de países productores e idiomas |
| **Popularidad y Valoración** | Bump chart volumen vs. popularidad, dispersión popularidad vs. calificación con cuadrantes y tabla vinculada, matriz de oportunidades por género y rankings complementarios |

Funcionalidades: filtros por tipo, género, país, idioma y año de incorporación; filtro cruzado
por clic con opción de deshacer; umbrales de votos y de títulos por género; modo claro/oscuro;
descarga de infografía en PNG o PDF según los filtros activos.

## Decisiones de tratamiento de datos

- **Duplicados:** 9 series con `show_id` repetido; se conserva el registro de mayor popularidad (31.991 títulos únicos).
- **Títulos sin votos:** 4.572 títulos con `vote_average = 0` se excluyen de los indicadores de calificación.
- **Popularidad:** índice relativo de TMDB, no equivale a reproducciones. Se resume con la **mediana**
  (la distribución es muy asimétrica) y se analiza **por formato**, porque la popularidad de las series
  es cerca de tres veces la de las películas.
- **Géneros:** los rankings de popularidad consideran solo géneros con al menos 30 títulos (ajustable).
- **Variables no utilizadas:** `duration` (vacía en películas), `budget`/`revenue` (cobertura del 30–35%
  y solo películas) y `rating` (contiene notas numéricas, no clasificación por edad).
- **Muestreo:** el dataset tiene 1.000 títulos por año y formato, por lo que no permite medir el
  crecimiento real del catálogo.

## Despliegue

El dashboard está desplegado en Render con `gunicorn` (incluido en `requirements.txt`).
Comando de inicio: `gunicorn dashboard.app:server`