# PREDICTOR DENGUE FLORIDABLANCA 2023
# Mínimos Cuadrados · Fourier N=20 · R²=0.970957 · RMSE=3.6880
# Sin dependencias externas
import math
_N=20; _T=52.0
_THETA=[
    11.224232349019,
    0.727387458528,
    1.335375155689,
    -14.257888467756,
    -3.218490088830,
    -1.457311046913,
    3.477662388186,
    2.082957934172,
    0.346085644354,
    -2.045634019566,
    1.533769041425,
    -0.567693950616,
    0.773324316799,
    -0.180889434587,
    -0.321999611249,
    -2.952366594827,
    -0.673581973747,
    0.178371624326,
    0.255018051887,
    1.079653144130,
    1.242421358622,
    -1.794173030999,
    1.469172410949,
    -0.447290660553,
    0.288270974286,
    -0.100676434350,
    -0.381233612374,
    0.304310535451,
    0.683837893335,
    -2.790325976534,
    -2.110343906887,
    0.328519049307,
    1.297313224639,
    -1.610533277799,
    1.337245237600,
    0.167687820168,
    0.876948296889,
    -1.609514494286,
    -0.526324718980,
    -1.213865392721,
    -0.781234673260,
    -0.130676480027
]
def predecir_casos(semana):
    """f(s)=a0+b·s+Σ[an·cos(2πns/52)+bn·sin(2πns/52)], n=1..20"""
    r=_THETA[0]+_THETA[1]*semana
    for n in range(1,_N+1):
        w=2*math.pi*n/_T
        r+=_THETA[2+2*(n-1)]*math.cos(w*semana)+_THETA[2+2*(n-1)+1]*math.sin(w*semana)
    return max(0.0,r)
def nivel_alerta(s):
    c=predecir_casos(s)
    return "ALTO" if c>=50 else ("MODERADO" if c>=30 else "BAJO")
def tabla(ini=1,fin=52):
    return [(s,round(predecir_casos(s),2),nivel_alerta(s)) for s in range(ini,fin+1)]
if __name__=="__main__":
    print("Predictor Dengue Floridablanca 2023 · MCO Fourier N=20")
    for s in [1,10,18,22,29,36,40,43,52,60]:
        print(f"  Semana {s:>3} → {predecir_casos(s):>6.1f} casos  [{nivel_alerta(s)}]")
