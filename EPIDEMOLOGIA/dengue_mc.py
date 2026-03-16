# ================================================================
#  DENGUE FLORIDABLANCA 2023 — MÍNIMOS CUADRADOS + FOURIER
#  Semillero de Investigación en Epidemiología
#  ----------------------------------------------------------------
#  DESCRIPCIÓN GENERAL DEL ARCHIVO:
#
#  Este script modela la evolución semanal de casos de dengue en
#  Floridablanca (Santander, Colombia) durante el año 2023,
#  usando dos herramientas matemáticas clásicas:
#
#  1. SERIES DE FOURIER
#     Permiten representar cualquier señal periódica como suma de
#     funciones seno y coseno. Como el dengue tiene estacionalidad
#     (brotes que se repiten año a año), Fourier es ideal.
#
#  2. MÍNIMOS CUADRADOS ORDINARIOS (MCO)
#     Método para encontrar los coeficientes óptimos de la función,
#     minimizando la suma de errores al cuadrado entre predicción
#     y realidad. La solución es EXACTA mediante álgebra lineal:
#
#             θ = (ΦᵀΦ)⁻¹ · Φᵀ · y
#
#     donde Φ es la matriz de diseño (con columnas de Fourier),
#     y es el vector de casos reales, y θ son los coeficientes.
#
#  NOTA IMPORTANTE:
#  Esto NO es machine learning. No hay iteraciones, no hay épocas
#  de entrenamiento, no hay función de pérdida que se optimiza
#  gradualmente. Es estadística clásica: una sola operación
#  matricial que entrega la solución óptima directamente.
# ================================================================

# ── IMPORTACIÓN DE LIBRERÍAS ────────────────────────────────────
import numpy as np          # Operaciones numéricas y matriciales
import pandas as pd         # Manejo de DataFrames (tablas de datos)
import matplotlib.pyplot as plt          # Gráficas
import matplotlib.gridspec as gridspec   # Grillas de subgráficas complejas

# Métricas de evaluación del modelo (qué tan bueno es el ajuste)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import warnings
warnings.filterwarnings('ignore')   # Suprime advertencias no críticas


# ================================================================
#  SECCIÓN 1 — DATOS REALES
# ================================================================

# Vector de semanas epidemiológicas del año 2023
# dtype=float porque luego haremos operaciones matemáticas con él
SEMANAS = np.arange(1, 53, dtype=float)   # [1.0, 2.0, ..., 52.0]

# Casos de dengue reportados cada semana en Floridablanca 2023
# Se observa claramente la tendencia creciente hacia la semana 36
# (72 casos = pico máximo), seguida de una meseta en ~50 casos
CASOS = np.array([
    4,  7,  8,  2,  8,  7,  1,  1,  9,  8,
    3,  6, 10, 11, 11,  9,  5, 21, 23, 25,
   18, 30, 16, 16, 26, 24, 18, 23, 39, 30,
   30, 42, 42, 55, 49, 72, 53, 60, 43, 69,
   56, 58, 67, 43, 52, 46, 54, 52, 54, 50,
   64, 56
], dtype=float)


# ================================================================
#  SECCIÓN 2 — CARGA DE DATOS (múltiples fuentes)
# ================================================================

def cargar_datos(excel=None, mysql=False, db=None):
    """
    Carga los datos desde distintas fuentes, con fallback automático.

    El orden de prioridad es:
      1. Archivo Excel (si se proporciona la ruta)
      2. Base de datos MySQL (si mysql=True y db contiene credenciales)
      3. Datos integrados en el código (fallback siempre disponible)

    Parámetros
    ----------
    excel : str o None
        Ruta al archivo Excel. Debe tener columnas 'semana' e 'infectados'.
    mysql : bool
        Si True, intenta conectarse a MySQL.
    db : dict o None
        Diccionario con parámetros de conexión MySQL:
        {'host':..., 'user':..., 'password':..., 'database':...}

    Retorna
    -------
    semanas : np.ndarray  →  vector [1, 2, ..., 52]
    casos   : np.ndarray  →  vector de casos por semana
    """

    # Intento 1: leer desde Excel
    if excel:
        try:
            df = pd.read_excel(excel)
            df.columns = ['semana', 'infectados']   # normalizar nombres
            print(f"✅ Datos cargados desde Excel: {excel}")
            return (df['semana'].values.astype(float),
                    df['infectados'].values.astype(float))
        except:
            pass   # si falla, continúa al siguiente intento

    # Intento 2: leer desde MySQL
    if mysql and db:
        try:
            import mysql.connector
            conn = mysql.connector.connect(**db)   # desempaqueta el dict de config
            # Consulta SQL: trae semana e infectados del año 2023, ordenados
            df = pd.read_sql(
                "SELECT semana, infectados FROM casos_semanales "
                "WHERE anio=2023 ORDER BY semana",
                conn
            )
            conn.close()
            print("✅ Datos cargados desde MySQL")
            return (df['semana'].values.astype(float),
                    df['infectados'].values.astype(float))
        except Exception as e:
            print(f"⚠️  MySQL no disponible: {e}")

    # Fallback: datos integrados en el código
    print("📊 Usando datos reales integrados (Floridablanca 2023)")
    return SEMANAS.copy(), CASOS.copy()


# ================================================================
#  SECCIÓN 3 — CONSTRUCCIÓN DE LA MATRIZ DE DISEÑO FOURIER
# ================================================================

def matriz_fourier(s, N, T=52.0):
    """
    Construye la matriz de diseño Φ para regresión de Fourier.

    La función de ajuste tiene esta forma matemática:

        f(s) = a₀ + b·s + Σₙ₌₁ᴺ [ aₙ·cos(2πns/T) + bₙ·sin(2πns/T) ]

    Cada columna de la matriz representa uno de esos términos:
      - Columna 0:       1         (término constante a₀)
      - Columna 1:       s         (tendencia lineal b)
      - Columna 2:       cos(2πs/T)  (1er armónico coseno)
      - Columna 3:       sin(2πs/T)  (1er armónico seno)
      - Columna 4:       cos(4πs/T)  (2do armónico coseno)
      - ...
      - Columna 2+2N:    cos(2πNs/T) (N-ésimo armónico coseno)
      - Columna 2+2N+1:  sin(2πNs/T) (N-ésimo armónico seno)

    Total de columnas: 2 + 2N  (= número de parámetros θ)

    Parámetros
    ----------
    s : np.ndarray  →  vector de semanas donde evaluar la base
    N : int         →  número de armónicos de Fourier
    T : float       →  período de la señal (52 semanas = 1 año)

    Retorna
    -------
    Φ : np.ndarray de forma (len(s), 2 + 2N)
        Cada fila = una semana, cada columna = una función base
    """
    cols = [
        np.ones_like(s),   # columna de unos → término constante a₀
        s                   # columna de s    → tendencia lineal b·s
    ]

    for n in range(1, N + 1):
        w = 2 * np.pi * n / T   # frecuencia angular del n-ésimo armónico
        cols.append(np.cos(w * s))   # aₙ·cos(2πns/52)
        cols.append(np.sin(w * s))   # bₙ·sin(2πns/52)

    # np.column_stack apila las listas como columnas de una matriz
    return np.column_stack(cols)


# ================================================================
#  SECCIÓN 4 — AJUSTE POR MÍNIMOS CUADRADOS
# ================================================================

def ajustar(s, y, N, T=52.0):
    """
    Resuelve el sistema de mínimos cuadrados: θ = (ΦᵀΦ)⁻¹ · Φᵀ · y

    ¿Por qué mínimos cuadrados?
    Tenemos más ecuaciones (52 semanas) que incógnitas (2+2N coeficientes),
    por eso el sistema está sobredeterminado. MCO encuentra el θ que
    minimiza la suma de errores al cuadrado: Σ(yᵢ - f(sᵢ))²

    numpy.linalg.lstsq hace esto de forma numéricamente estable,
    usando la descomposición SVD internamente (evita invertir ΦᵀΦ
    directamente, lo que puede ser inestable si la matriz es singular).

    Parámetros
    ----------
    s : np.ndarray  →  semanas [1..52]
    y : np.ndarray  →  casos reales
    N : int         →  número de armónicos
    T : float       →  período (52 semanas)

    Retorna
    -------
    th : np.ndarray  →  vector θ de coeficientes óptimos (2+2N valores)
    m  : dict        →  diccionario de métricas de ajuste
    """
    Phi = matriz_fourier(s, N, T)   # construir Φ

    # lstsq resuelve min ||Φθ - y||²
    # rcond=None evita advertencia de deprecación en numpy moderno
    th, residuals, rank, sv = np.linalg.lstsq(Phi, y, rcond=None)

    yp = Phi @ th   # predicciones: multiplicar la matriz por los coeficientes

    # Calcular métricas de bondad de ajuste
    return th, {
        'r2'      : r2_score(y, yp),                           # coef. determinación
        'rmse'    : np.sqrt(mean_squared_error(y, yp)),        # error cuadrático medio
        'mae'     : mean_absolute_error(y, yp),                # error absoluto medio
        'rank'    : rank,                                       # rango de la matriz Φ
        'N'       : N,                                          # armónicos usados
        'n_params': len(th),                                    # total parámetros
        'yp'      : yp                                          # predicciones
    }


# ================================================================
#  SECCIÓN 5 — FUNCIÓN PREDICTORA AUTÓNOMA
# ================================================================

def predictor(th, N, T=52.0):
    """
    Crea y retorna una función callable f(s) que evalúa el modelo
    ajustado para cualquier semana s (incluyendo semanas futuras).

    Usa closures de Python: la función interna 'f' captura th, N y T
    del contexto externo y los recuerda cuando es llamada más tarde.

    Parámetros
    ----------
    th : np.ndarray  →  coeficientes θ obtenidos por ajustar()
    N  : int         →  número de armónicos
    T  : float       →  período

    Retorna
    -------
    f : función callable  →  f(s) → float (casos estimados ≥ 0)
    """
    import math
    p = list(th)   # convertir a lista para acceso indexado

    def f(s):
        # Término constante + tendencia lineal
        r = p[0] + p[1] * s

        # Suma de armónicos de Fourier
        for n in range(1, N + 1):
            w = 2 * math.pi * n / T
            # índice del coeficiente coseno del armónico n: 2 + 2*(n-1)
            # índice del coeficiente seno   del armónico n: 2 + 2*(n-1) + 1
            r += (p[2 + 2*(n-1)] * math.cos(w * s) +
                  p[2 + 2*(n-1) + 1] * math.sin(w * s))

        return max(0.0, r)   # no puede haber casos negativos

    return f


def evaluar(fn, s):
    """
    Aplica la función predictora fn a cada elemento del vector s.

    Por qué no simplemente fn(s): la función interna usa math.cos
    (escalar), no np.cos (vectorizable). Por eso iteramos con
    list comprehension y convertimos el resultado a array.
    """
    return np.array([fn(x) for x in s])


# ================================================================
#  SECCIÓN 6 — COMPARACIÓN DE MODELOS ALTERNATIVOS
# ================================================================

def comparar(s, y):
    """
    Compara el modelo Fourier-MCO contra alternativas clásicas:
    modelo exponencial y regresiones polinomiales de distintos grados.

    Esto permite justificar la elección de Fourier con N=20.
    """
    print(f"\n  {'Modelo':<32} {'R²':>10}  {'RMSE':>8}  {'Params':>7}")
    print("  " + "─" * 62)

    # ── Modelo exponencial ───────────────────────────────────────
    # f(s) = exp(a + b·s)   →   log(f) = a + b·s  (linealizable)
    # Se ajusta log(y) con regresión lineal y luego se exponencia
    Pexp = np.column_stack([np.ones(len(s)), s])
    # np.maximum evita log(0) si hubiera ceros en y
    th_e, _, _, _ = np.linalg.lstsq(Pexp, np.log(np.maximum(y, 0.1)), rcond=None)
    ye = np.exp(th_e[0] + th_e[1] * s)
    print(f"  {'Exponencial  (modelo anterior)':<32} "
          f"{r2_score(y,ye):>10.4f}  {np.sqrt(mean_squared_error(y,ye)):>8.4f}  "
          f"{2:>7}  ← SUPERADO")

    # ── Modelos polinomiales ─────────────────────────────────────
    # P(x) = c₀ + c₁x + c₂x² + ... + cₘxᵐ
    # Se normaliza s a [-1,1] para mejorar el condicionamiento numérico
    for g in [5, 8, 12]:
        xn = 2 * (s - 1) / 51 - 1          # normalización lineal a [-1, 1]
        Ph = np.column_stack([xn**i for i in range(g + 1)])
        th, _, _, _ = np.linalg.lstsq(Ph, y, rcond=None)
        yp = Ph @ th
        print(f"  {'Polinomial grado ' + str(g):<32} "
              f"{r2_score(y,yp):>10.4f}  {np.sqrt(mean_squared_error(y,yp)):>8.4f}  "
              f"{g+1:>7}")

    # ── Modelos Fourier con distintos N ─────────────────────────
    for N in [8, 13, 15, 20]:
        _, m = ajustar(s, y, N)
        nota = "  ← ELEGIDO" if N == 20 else ""
        print(f"  {'Fourier N=' + str(N) + ' (Mín.Cuadrados)':<32} "
              f"{m['r2']:>10.4f}  {m['rmse']:>8.4f}  "
              f"{m['n_params']:>7}{nota}")
    print()


# ================================================================
#  SECCIÓN 7 — IMPRESIÓN DE LA FUNCIÓN MATEMÁTICA COMPLETA
# ================================================================

def imprimir_funcion(th, m, N):
    """
    Muestra en consola la función matemática completa con todos sus
    coeficientes, métricas de ajuste y verificación en puntos clave.
    """
    sep = "=" * 72
    fn  = predictor(th, N)   # función callable para evaluar

    print(sep)
    print("  📐 FUNCIÓN MATEMÁTICA — MÍNIMOS CUADRADOS — FOURIER")
    print("  Semillero de Investigación en Epidemiología · Floridablanca")
    print(sep)
    print(f"  Método      : θ = (ΦᵀΦ)⁻¹·Φᵀ·y  (Mínimos Cuadrados Ordinarios)")
    print(f"  Armónicos N : {N}")
    print(f"  Parámetros  : {m['n_params']}   Rango(Φ) = {m['rank']}")
    print(f"  R²          : {m['r2']:.6f}  ({m['r2']*100:.2f}% variación explicada)")
    print(f"  RMSE        : {m['rmse']:.4f} casos/semana")
    print(f"  MAE         : {m['mae']:.4f} casos/semana")
    print()

    # Representación matemática de la forma general
    print("  ┌─ FORMA MATEMÁTICA ─────────────────────────────────────────┐")
    print("  │           N                                                │")
    print("  │  f(s) = a₀ + b·s + Σ [aₙ·cos(2πns/T) + bₙ·sin(2πns/T)] │")
    print("  │          n=1                                               │")
    print("  │  T = 52 semanas,  s = semana epidemiológica               │")
    print("  └────────────────────────────────────────────────────────────┘")
    print()

    # Tabla de coeficientes: a₀, b, a₁, b₁, a₂, b₂, ..., aₙ, bₙ
    print(f"  {'Coef':<5} {'Descripción':<26} {'Valor':>18}")
    print("  " + "─" * 52)
    print(f"  {'a₀':<5} {'Nivel base':<26} {th[0]:>18.8f}")
    print(f"  {'b':<5} {'Tendencia lineal':<26} {th[1]:>18.8f}")
    for n in range(1, N + 1):
        print(f"  {'a'+str(n):<5} {'cos(2π·'+str(n)+'·s/52)':<26} {th[2+2*(n-1)]:>18.8f}")
        print(f"  {'b'+str(n):<5} {'sin(2π·'+str(n)+'·s/52)':<26} {th[2+2*(n-1)+1]:>18.8f}")
    print()

    # Verificación: se compara predicción vs real en semanas representativas
    # (cubren el rango completo: inicio, brote, pico, meseta, final)
    print("  ✅ VERIFICACIÓN PUNTOS CLAVE:")
    print(f"  {'Semana':>8}  {'Real':>6}  {'Predicho':>10}  {'Error':>8}  {'|Err|%':>8}")
    print("  " + "─" * 46)
    chk = [(1,4), (10,8), (18,21), (22,30), (29,39),
           (36,72), (40,69), (43,67), (51,64), (52,56)]
    for sem, real in chk:
        p   = fn(sem)
        err = real - p
        pct = abs(err / real) * 100 if real > 0 else 0
        print(f"  {sem:>8}  {real:>6}  {p:>10.2f}  {err:>8.2f}  {pct:>7.1f}%")
    print(sep + "\n")


# ================================================================
#  SECCIÓN 8 — ANÁLISIS DE PUNTOS CRÍTICOS
# ================================================================

def puntos_criticos(fn, ini=1, fin=52, n=5000):
    """
    Encuentra máximos y mínimos locales de la función f(s).

    Método numérico:
    1. Evalúa f en 5000 puntos equidistantes entre semana 1 y 52
    2. Calcula la derivada numérica con np.gradient
    3. Detecta cambios de signo en la derivada (donde cruza cero)
       → un cambio positivo→negativo indica MÁXIMO
       → un cambio negativo→positivo indica MÍNIMO

    Parámetros
    ----------
    fn  : función callable  →  el predictor Fourier
    ini : float  →  semana inicial del análisis
    fin : float  →  semana final del análisis
    n   : int    →  número de puntos para la evaluación numérica
    """
    s  = np.linspace(ini, fin, n)      # n puntos entre semana 1 y 52
    y  = evaluar(fn, s)                # evaluar f en cada punto
    dy = np.gradient(y, s)             # derivada numérica df/ds

    # np.diff(np.sign(dy)) ≠ 0 donde la derivada cambia de signo
    ix = np.where(np.diff(np.sign(dy)))[0]
    pts = [(float(s[i]), float(y[i])) for i in ix]

    print("🎯 Puntos críticos:")
    print(f"  {'Semana':>8}  {'Casos':>8}  Tipo")
    print("  " + "─" * 30)
    for i, (px, py) in enumerate(pts):
        # Si el siguiente punto tiene menos casos → este es MÁXIMO
        t = "MÁXIMO" if (i < len(pts)-1 and pts[i+1][1] < py) else "MÍNIMO"
        print(f"  {px:>8.1f}  {py:>8.1f}  {t}")
    print()
    return pts


# ================================================================
#  SECCIÓN 9 — PREDICCIONES FUTURAS
# ================================================================

def predecir_futuro(fn, sems=range(53, 71)):
    """
    Extiende el modelo a semanas futuras (más allá del año 2023).

    El modelo Fourier puede extrapolarse porque tiene una forma
    matemática continua definida para cualquier valor de s.
    (Nota: la confiabilidad disminuye con la distancia a los datos
    de entrenamiento.)

    Niveles de alerta epidemiológica:
    🔴 ALTO     → ≥ 50 casos/semana
    🟡 MODERADO → ≥ 30 casos/semana
    🟢 BAJO     → < 30 casos/semana
    """
    print("🔮 Predicciones futuras:")
    print(f"  {'Semana':>8}  {'Casos':>10}  Alerta")
    print("  " + "─" * 32)
    res = []
    for s in sems:
        p = fn(s)
        a = "🔴 ALTO" if p >= 50 else ("🟡 MODERADO" if p >= 30 else "🟢 BAJO")
        res.append((int(s), round(p, 2)))
        print(f"  {s:>8}  {p:>10.2f}  {a}")
    print()
    return res


# ================================================================
#  SECCIÓN 10 — EXPORTAR PREDICTOR AUTÓNOMO
# ================================================================

def exportar_modulo(th, N, r2, rmse, T=52.0):
    """
    Genera un archivo Python independiente (predictor_dengue.py)
    que contiene los coeficientes ajustados y puede usarse sin
    ninguna dependencia externa (ni numpy, ni sklearn).

    Útil para integrar el predictor en sistemas de vigilancia
    epidemiológica sin instalar librerías científicas.
    """
    # Formatear los parámetros como literales Python con 12 decimales
    ps  = ",\n    ".join(f"{p:.12f}" for p in th)
    cod = f'''# PREDICTOR DENGUE FLORIDABLANCA 2023
# Mínimos Cuadrados · Fourier N={N} · R²={r2:.6f} · RMSE={rmse:.4f}
# Sin dependencias externas — solo usa la librería estándar math
import math

_N     = {N}     # número de armónicos de Fourier
_T     = {T}     # período en semanas (1 año = 52 semanas)
_THETA = [       # coeficientes θ obtenidos por MCO
    {ps}
]

def predecir_casos(semana):
    """f(s) = a₀ + b·s + Σ[aₙcos(2πns/52) + bₙsin(2πns/52)], n=1..{N}"""
    r = _THETA[0] + _THETA[1] * semana
    for n in range(1, _N + 1):
        w  = 2 * math.pi * n / _T
        r += (_THETA[2+2*(n-1)]   * math.cos(w * semana) +
              _THETA[2+2*(n-1)+1] * math.sin(w * semana))
    return max(0.0, r)    # nunca retorna negativo

def nivel_alerta(s):
    c = predecir_casos(s)
    return "ALTO" if c >= 50 else ("MODERADO" if c >= 30 else "BAJO")

def tabla(ini=1, fin=52):
    return [(s, round(predecir_casos(s), 2), nivel_alerta(s))
            for s in range(ini, fin + 1)]

if __name__ == "__main__":
    print("Predictor Dengue Floridablanca 2023 · MCO Fourier N={N}")
    for s in [1, 10, 18, 22, 29, 36, 40, 43, 52, 60]:
        print(f"  Semana {{s:>3}} → {{predecir_casos(s):>6.1f}} casos  [{{nivel_alerta(s)}}]")
'''
    with open('predictor_dengue.py', 'w', encoding='utf-8') as f:
        f.write(cod)
    print("🐍 predictor_dengue.py exportado\n")


# ================================================================
#  SECCIÓN 11 — GUARDAR REPORTE DE TEXTO
# ================================================================

def guardar_reporte(th15, m15, th20, m20, pts, preds, s, y):
    """
    Genera un reporte completo en texto plano con:
    - Comparación de modelos
    - Métricas de N=15 y N=20
    - Todos los coeficientes θ
    - Verificación semana a semana
    - Puntos críticos detectados
    - Predicciones futuras semanas 53-70
    """
    fn  = predictor(th20, 20)
    sep = "=" * 72

    lns = [
        sep,
        "  MODELO DEFINITIVO · MÍNIMOS CUADRADOS · DENGUE FLORIDABLANCA 2023",
        "  Semillero de Investigación en Epidemiología",
        sep, "",
        "MÉTODO: θ = (ΦᵀΦ)⁻¹·Φᵀ·y  (Mínimos Cuadrados Ordinarios)",
        "FUNCIÓN: f(s) = a₀ + b·s + Σ[aₙcos(2πns/52)+bₙsin(2πns/52)]", "",
        "COMPARACIÓN DE MODELOS", "─" * 50,
        "  Exponencial (anterior)        R² ≈ 0.51   ← superado",
        "  Polinomial grado 8            R² = 0.9230",
        f"  Fourier N=15 (MCO)            R² = {m15['r2']:.4f}",
        f"  Fourier N=20 (MCO) ← ELEGIDO R² = {m20['r2']:.4f}", "",
        "MÉTRICAS FOURIER N=20", "─" * 50,
        f"  R²   = {m20['r2']:.6f}  ({m20['r2']*100:.2f}%)",
        f"  RMSE = {m20['rmse']:.4f} casos/semana",
        f"  MAE  = {m20['mae']:.4f} casos", "",
        "PARÁMETROS FOURIER N=20", "─" * 50,
        f"  a₀ = {th20[0]:>20.10f}  (nivel base)",
        f"  b  = {th20[1]:>20.10f}  (tendencia lineal)"
    ]

    # Coeficientes armónicos
    for n in range(1, 21):
        lns.append(f"  a{n:<2} = {th20[2+2*(n-1)]:>20.10f}  cos(2π·{n}·s/52)")
        lns.append(f"  b{n:<2} = {th20[2+2*(n-1)+1]:>20.10f}  sin(2π·{n}·s/52)")

    # Versión compacta N=15
    lns += [
        "", "PARÁMETROS FOURIER N=15 (versión compacta)", "─" * 50,
        f"  R²={m15['r2']:.6f}   RMSE={m15['rmse']:.4f}",
        f"  a₀={th15[0]:.8f}  b={th15[1]:.8f}"
    ]
    for n in range(1, 16):
        lns.append(
            f"  a{n}={th15[2+2*(n-1)]:.8f}  b{n}={th15[2+2*(n-1)+1]:.8f}"
        )

    # Tabla de verificación semana a semana
    lns += [
        "", "VERIFICACIÓN SEMANA A SEMANA (N=20)", "─" * 50,
        f"  {'Sem':>4}  {'Real':>6}  {'Pred':>8}  {'Error':>8}  {'|Err|%':>8}",
        "  " + "─" * 38
    ]
    for i, real in enumerate(y):
        p   = fn(s[i])
        e   = real - p
        pct = abs(e / real) * 100 if real > 0 else 0
        lns.append(f"  {int(s[i]):>4}  {real:>6.0f}  {p:>8.2f}  {e:>8.2f}  {pct:>7.1f}%")

    # Puntos críticos
    lns += ["", "PUNTOS CRÍTICOS", "─" * 50]
    for i, (px, py) in enumerate(pts):
        t = "MÁXIMO" if (i < len(pts)-1 and pts[i+1][1] < py) else "MÍNIMO"
        lns.append(f"  Semana {px:.1f}  →  {py:.1f} casos  [{t}]")

    # Predicciones futuras
    lns += ["", "PREDICCIONES FUTURAS", "─" * 50]
    for sm, p in preds:
        a = "ALTO" if p >= 50 else ("MODERADO" if p >= 30 else "BAJO")
        lns.append(f"  Semana {sm}  →  {p:.2f} casos  [{a}]")

    lns += [
        "", sep,
        "  Generado por MCO · numpy.linalg.lstsq",
        "  Floridablanca, Santander — Colombia — 2023",
        sep
    ]

    with open('reporte_dengue_MC.txt', 'w', encoding='utf-8') as f:
        f.write("\n".join(lns))
    print("📄 reporte_dengue_MC.txt guardado\n")


# ================================================================
#  SECCIÓN 12 — VISUALIZACIONES
# ================================================================

def graficas(th15, m15, th20, m20, pts, s, y):
    """
    Genera una figura de 5 subgráficas que documenta visualmente
    el análisis completo.

    Estructura del panel:
    ┌─────────────────────────────────────────────┐
    │ G1: Comparación Exponencial vs Fourier N=15 │
    │     y Fourier N=20 (ocupa toda la fila)     │
    ├────────────────────┬────────────────────────┤
    │ G2: Función N=20   │ G3: Proyección 53-70   │
    │     con ecuación   │     + puntos críticos  │
    ├────────────────────┼────────────────────────┤
    │ G4: Residuos       │ G5: Real vs Predicho   │
    └────────────────────┴────────────────────────┘
    """
    # Crear funciones predictoras para N=15 y N=20
    fn15 = predictor(th15, 15)
    fn20 = predictor(th20, 20)

    # Vectores de semanas: continuo para ajuste, futuro para proyección
    xf  = np.linspace(1, 52, 800)    # 800 puntos para curva suave (semanas 1-52)
    xp  = np.linspace(52, 70, 400)   # 400 puntos para proyección (semanas 52-70)

    # Evaluar funciones en los vectores
    y15   = evaluar(fn15, xf)
    y20f  = evaluar(fn20, xf)
    ypr   = evaluar(fn20, xp)   # proyección futura con N=20

    # Modelo exponencial de referencia (para la gráfica comparativa)
    Pexp = np.column_stack([np.ones(52), s])
    te, _, _, _ = np.linalg.lstsq(Pexp, np.log(np.maximum(y, 0.1)), rcond=None)
    yexp  = np.exp(te[0] + te[1] * xf)
    r2exp = r2_score(y, np.exp(te[0] + te[1] * s))

    # ── Configurar figura ───────────────────────────────────────
    fig = plt.figure(figsize=(22, 34), facecolor='#0f1117')
    fig.suptitle(
        'MÍNIMOS CUADRADOS · FOURIER · DENGUE FLORIDABLANCA 2023\n'
        'Semillero de Investigación en Epidemiología · Floridablanca, Santander',
        fontsize=17, fontweight='bold', color='white', y=0.995
    )
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.50, wspace=0.32)

    # Función auxiliar para aplicar estilo oscuro a cada subgráfica
    def ax_style(ax):
        ax.set_facecolor('#1a1d27')
        [sp.set_color('#444') for sp in ax.spines.values()]
        ax.tick_params(colors='white')
        ax.grid(alpha=0.15, color='#555')

    # ── G1: Comparación de modelos ──────────────────────────────
    ax = fig.add_subplot(gs[0, :])   # ocupa las 2 columnas de la primera fila
    ax_style(ax)
    ax.scatter(s, y, color='white', s=75, zorder=9,
               label='Datos reales 2023', edgecolors='#aaa', lw=0.7)
    ax.plot(s, y, color='white', lw=0.7, alpha=0.2)
    ax.plot(xf, yexp, color='#FF6B6B', lw=2, ls='--', alpha=0.75,
            label=f'Exponencial (anterior)  R²={r2exp:.4f}')
    ax.plot(xf, y15, color='#FFE66D', lw=2.2, alpha=0.85,
            label=f'Fourier N=15  R²={m15["r2"]:.4f}')
    ax.plot(xf, y20f, color='#4ECDC4', lw=3.2, zorder=7,
            label=f'Fourier N=20 (MCO)  R²={m20["r2"]:.4f}  ← ELEGIDO')
    ax.set_title('Comparación: Exponencial vs Fourier por Mínimos Cuadrados',
                 color='white', fontsize=14, pad=12)
    ax.set_xlabel('Semana Epidemiológica', color='#aaa', fontsize=11)
    ax.set_ylabel('Casos de Dengue', color='#aaa', fontsize=11)
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=10)

    # ── G2: Función con ecuación en pantalla ───────────────────
    ax = fig.add_subplot(gs[1, 0])
    ax_style(ax)
    ax.scatter(s, y, color='white', s=55, zorder=7, edgecolors='#aaa',
               lw=0.5, label='Datos reales')
    ax.plot(xf, y20f, color='#4ECDC4', lw=3.0,
            label=f'Fourier N=20  R²={m20["r2"]:.4f}')
    # Texto con la ecuación matemática superpuesto en la gráfica
    txt = (f"f(s) = a₀ + b·s\n"
           f"  a₀ = {th20[0]:.3f}\n  b  = {th20[1]:.3f}\n"
           f"+ Σ[aₙcos(2πns/52)\n  +bₙsin(2πns/52)]\n  n=1..20\n"
           f"MCO: θ=(ΦᵀΦ)⁻¹Φᵀy\nR²={m20['r2']:.4f}  RMSE={m20['rmse']:.2f}")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=8,
            color='#FFE66D', va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#1a1d27',
                      alpha=0.93, edgecolor='#555'))
    ax.set_title('Función de Fourier N=20\nMínimos Cuadrados Ordinarios',
                 color='white', fontsize=12, pad=10)
    ax.set_xlabel('Semana', color='#aaa')
    ax.set_ylabel('Casos', color='#aaa')
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=9)

    # ── G3: Proyección + puntos críticos ───────────────────────
    ax = fig.add_subplot(gs[1, 1])
    ax_style(ax)
    ax.scatter(s, y, color='white', s=55, zorder=7,
               edgecolors='#aaa', lw=0.5, label='Datos reales')
    ax.plot(xf, y20f, color='#4ECDC4', lw=2.5, label='Fourier N=20')
    ax.axvline(52, color='#FF6B6B', ls='--', lw=1.5, alpha=0.6)
    ax.plot(xp, ypr, color='#FF6B6B', lw=3.0, label='Proyección 53-70')
    # Banda de incertidumbre: ±RMSE alrededor de la proyección
    ax.fill_between(xp, ypr - m20['rmse'], ypr + m20['rmse'],
                    color='#FF6B6B', alpha=0.15, label=f'±RMSE')
    # Marcar puntos críticos con diamantes amarillos
    for i, (px, pyc) in enumerate(pts):
        ax.scatter([px], [pyc], color='#FFE66D', s=120, zorder=9,
                   marker='D', edgecolors='white', lw=1.2)
        ax.annotate(f'S{px:.0f}\n{pyc:.0f}', (px, pyc),
                    textcoords='offset points', xytext=(5, 6),
                    fontsize=7, color='#FFE66D', fontweight='bold')
    ax.set_xlim(0, 73)
    ax.set_ylim(-5, max(y) * 1.35)
    ax.set_title('Puntos Críticos + Proyección 53–70',
                 color='white', fontsize=12, pad=10)
    ax.set_xlabel('Semana', color='#aaa')
    ax.set_ylabel('Casos', color='#aaa')
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=9)

    # ── G4: Análisis de residuos ────────────────────────────────
    ax = fig.add_subplot(gs[2, 0])
    ax_style(ax)
    res = y - evaluar(fn20, s)   # residuo = real - predicho
    sig = np.std(res)            # desviación estándar de los residuos
    # Barras: verde si residuo positivo (subestimó), rojo si negativo (sobreestimó)
    ax.bar(s, res,
           color=['#4ECDC4' if r >= 0 else '#FF6B6B' for r in res],
           alpha=0.85, width=0.8)
    ax.axhline(0, color='white', lw=1.8)
    # Líneas de ±1σ y ±2σ para identificar outliers
    ax.axhline(sig,    color='#FFE66D', ls='--', alpha=0.8, label=f'+1σ={sig:.1f}')
    ax.axhline(-sig,   color='#FFE66D', ls='--', alpha=0.8, label=f'-1σ')
    ax.axhline(2*sig,  color='#FF6B6B', ls=':',  alpha=0.6, label=f'+2σ={2*sig:.1f}')
    ax.axhline(-2*sig, color='#FF6B6B', ls=':',  alpha=0.6, label=f'-2σ')
    ax.set_title(f'Residuos · Fourier N=20\nRMSE={m20["rmse"]:.2f}  σ={sig:.2f}',
                 color='white', fontsize=12, pad=10)
    ax.set_xlabel('Semana', color='#aaa')
    ax.set_ylabel('Real − Predicho', color='#aaa')
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=8)

    # ── G5: Diagrama Real vs Predicho ──────────────────────────
    # Un buen ajuste → puntos cerca de la diagonal y = x
    ax = fig.add_subplot(gs[2, 1])
    ax_style(ax)
    ypa = evaluar(fn20, s)
    ax.scatter(y, ypa, color='#4ECDC4', s=70, zorder=6,
               edgecolors='white', lw=0.5, label='Semanas 2023')
    lim = max(max(y), max(ypa)) * 1.07
    ax.plot([0, lim], [0, lim], color='#FFE66D', lw=2, ls='--',
            label='Línea perfecta')   # diagonal = predicción perfecta
    # Anotar las 5 semanas con mayor error absoluto
    errs = np.abs(y - ypa)
    top5 = np.argsort(errs)[-5:]
    for idx in top5:
        ax.annotate(f'S{int(s[idx])}', (y[idx], ypa[idx]),
                    textcoords='offset points', xytext=(5, 3),
                    fontsize=7.5, color='#FF6B6B')
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title(f'Real vs Predicho · R²={m20["r2"]:.4f}',
                 color='white', fontsize=12, pad=10)
    ax.set_xlabel('Casos Reales', color='#aaa')
    ax.set_ylabel('Casos Predichos', color='#aaa')
    ax.legend(facecolor='#252836', labelcolor='white', fontsize=9)

    plt.savefig('dengue_minimos_cuadrados.png', dpi=180,
                bbox_inches='tight', facecolor='#0f1117', edgecolor='none')
    plt.close()
    print("📊 dengue_minimos_cuadrados.png guardada\n")


# ================================================================
#  SECCIÓN 13 — PUNTO DE ENTRADA PRINCIPAL
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🦟 DENGUE FLORIDABLANCA · MÍNIMOS CUADRADOS + FOURIER")
    print("=" * 60 + "\n")

    # ── Cargar datos (intenta Excel y MySQL, usa integrados si falla)
    s, y = cargar_datos(
        excel='DENGUE_FLORIDABLANCA_2023.xlsx',
        mysql=True,
        db={'host': 'localhost', 'user': 'root',
            'password': '@nDres09', 'database': 'dengue_floridablanca'}
    )
    print(f"   Total casos : {y.sum():.0f}   "
          f"Pico: Semana {s[np.argmax(y)]:.0f} ({y.max():.0f} casos)\n")

    # ── Comparar modelos alternativos (imprime tabla en consola)
    comparar(s, y)

    # ── Ajustar con N=15 (más compacto) y N=20 (más preciso)
    print("⚙️  Ajustando por mínimos cuadrados...")
    th15, m15 = ajustar(s, y, N=15)
    th20, m20 = ajustar(s, y, N=20)
    print(f"   N=15 → R²={m15['r2']:.6f}  RMSE={m15['rmse']:.4f}")
    print(f"   N=20 → R²={m20['r2']:.6f}  RMSE={m20['rmse']:.4f}\n")

    # ── Imprimir función completa y todos los coeficientes
    imprimir_funcion(th20, m20, N=20)

    # ── Crear función callable y analizarla
    fn20 = predictor(th20, N=20)
    pts  = puntos_criticos(fn20)
    pred = predecir_futuro(fn20, range(53, 71))

    # ── Exportar y guardar resultados
    exportar_modulo(th20, N=20, r2=m20['r2'], rmse=m20['rmse'])
    guardar_reporte(th15, m15, th20, m20, pts, pred, s, y)
    graficas(th15, m15, th20, m20, pts, s, y)

    # ── Gráfica ampliada: extrapolación a 3 años (156 semanas)
    s_total = np.linspace(1, 156, 5000)
    # El modelo Fourier con período T=52 se repite naturalmente cada año
    y_total = np.maximum(matriz_fourier(s_total, 20) @ th20, 0)
    rmse    = m20['rmse']

    fig, ax = plt.subplots(figsize=(24, 8), facecolor='#0f1117')
    ax.set_facecolor('#1a1d27')
    for sp in ax.spines.values():
        sp.set_color('#555')
    ax.tick_params(colors='white', labelsize=10)

    # Bandas de fondo por año
    ax.axvspan(1,   52,  color='#ffffff', alpha=0.04)
    ax.axvspan(52,  104, color='#4ECDC4', alpha=0.04)
    ax.axvspan(104, 156, color='#FFE66D', alpha=0.04)

    # Líneas verticales marcando fin de año
    for sem, etiq in [(52, 'Fin 2023'), (104, 'Fin 2024'), (156, 'Fin 2025')]:
        ax.axvline(sem, color='#666', lw=1.2, ls='--', alpha=0.7)
        ax.text(sem + 1, max(y_total) * 1.02, etiq, color='#888', fontsize=9)

    # Etiquetas de año centradas en cada banda
    for centro, etiq in [(26, '2023'), (78, '2024 (proyección)'),
                          (130, '2025 (proyección)')]:
        ax.text(centro, max(y_total) * 0.93, etiq,
                color='#aaa', fontsize=11, ha='center', fontweight='bold')

    # Datos reales (solo 2023) y curva ajustada
    ax.scatter(s, y, color='white', s=70, zorder=8,
               label='Datos reales 2023', edgecolors='#aaa', lw=0.7)
    mask_2023 = s_total <= 52
    ax.plot(s_total[mask_2023],  y_total[mask_2023],
            color='#4ECDC4', lw=2.8, zorder=7,
            label=f'f(s) ajuste 2023  R²={m20["r2"]:.4f}')
    ax.plot(s_total[~mask_2023], y_total[~mask_2023],
            color='#FF6B6B', lw=2.8, zorder=7, label='f(s) proyección')
    ax.fill_between(s_total[~mask_2023],
                    y_total[~mask_2023] - rmse,
                    y_total[~mask_2023] + rmse,
                    color='#FF6B6B', alpha=0.12,
                    label=f'±RMSE ({rmse:.1f} casos)')

    ax.set_xticks(range(1, 157, 4))
    ax.set_xticklabels([str(x) for x in range(1, 157, 4)],
                       rotation=45, fontsize=8)
    ax.set_xlabel('Semana Epidemiológica', color='#ccc', fontsize=12)
    ax.set_ylabel('Casos de Dengue',       color='#ccc', fontsize=12)
    ax.set_title(
        'f(s) = a₀ + b·s + Σ[aₙcos(2πns/52) + bₙsin(2πns/52)]  '
        '·  Entorno ampliado 3 años\n'
        'Mínimos Cuadrados Ordinarios · Fourier N=20 · Dengue Floridablanca',
        color='white', fontsize=13, pad=14)
    ax.legend(facecolor='#252836', labelcolor='white',
              fontsize=10, loc='upper left')
    ax.grid(alpha=0.12, color='#666')
    ax.set_xlim(1, 156)
    ax.set_ylim(-5, max(y_total) * 1.15)

    plt.tight_layout()
    plt.savefig('funcion_ampliada_3anios.png', dpi=200,
                bbox_inches='tight', facecolor='#0f1117', edgecolor='none')
    plt.close()
    print("📊 funcion_ampliada_3anios.png guardada")

    print("=" * 60)
    print("  ✅ COMPLETADO")
    print("  📁 Archivos generados:")
    print("     dengue_minimos_cuadrados.png")
    print("     funcion_ampliada_3anios.png")
    print("     reporte_dengue_MC.txt")
    print("     predictor_dengue.py")
    print("=" * 60)