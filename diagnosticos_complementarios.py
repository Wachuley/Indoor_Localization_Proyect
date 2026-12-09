#!/usr/bin/env python3
"""Diagnosticos posteriores (no se usan para seleccionar modelos).

1) Sensibilidad de Extra Trees a la semilla en la validacion por sesion.
2) Importancia por permutacion en la validacion por visita (interpolacion).
Ejecutar despues de experimentos_adicionales.py (misma carpeta).
"""
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from experimentos_adicionales import (FEATURES, TARGETS, VARIANTES, distancia,
                                      p_extra, puntaje_distancia)

out = "resultados_experimentos/"
df = pd.read_csv("datos_entrenamiento.csv")
i, _ = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
            .split(df, groups=df.sesion_inferida))
dev = df.iloc[i].reset_index(drop=True)
X, y = dev[FEATURES], dev[TARGETS]
cfg = pd.read_csv(out + "extra_trees_config_final.csv").set_index("features")


def kw(v):
    r = cfg.loc[v]
    return dict(n_estimators=int(r.n_estimators), max_features=r.max_features,
                min_samples_leaf=int(r.min_samples_leaf),
                max_depth=None if pd.isna(r.max_depth) else int(r.max_depth))


folds = list(GroupKFold(n_splits=5).split(X, y, dev.sesion_inferida))
filas = []
for semilla in [0, 1, 2, 3, 42]:
    for v in VARIANTES:
        d = []
        for tr, va in folds:
            m = p_extra(v, **kw(v)).set_params(modelo__random_state=semilla)
            d.append(distancia(y.iloc[va], m.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])).mean())
        filas.append({"semilla": semilla, "features": v, "dist_media_folds": sum(d) / len(d)})
s = pd.DataFrame(filas)
s.to_csv(out + "sensibilidad_semilla.csv", index=False)
print(s.pivot(index="semilla", columns="features", values="dist_media_folds").round(3).to_string())

imp = []
for tr, va in GroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, dev.visita_id):
    m = p_extra("F0 originales", **kw("F0 originales")).fit(X.iloc[tr], y.iloc[tr])
    r = permutation_importance(m, X.iloc[va], y.iloc[va], scoring=puntaje_distancia,
                               n_repeats=10, random_state=42)
    imp.append(r.importances_mean)
t = pd.DataFrame(imp, columns=FEATURES).agg(["mean", "std"]).T.sort_values("mean", ascending=False)
t.to_csv(out + "importancia_diagnostico_visita.csv", index_label="variable")
print(t.round(2).to_string())

# 3) Error de entrenamiento frente a validacion (indicio de sobre/subajuste)
from experimentos_adicionales import modelos_fijos
mods = dict(modelos_fijos())
for v in VARIANTES:
    mods[("Extra Trees", v)] = p_extra(v, **kw(v))
filas = []
for (nombre, v), m in mods.items():
    e, a = [], []
    for tr, va in folds:
        m.fit(X.iloc[tr], y.iloc[tr])
        e.append(distancia(y.iloc[tr], m.predict(X.iloc[tr])).mean())
        a.append(distancia(y.iloc[va], m.predict(X.iloc[va])).mean())
    filas.append({"modelo": nombre, "features": v, "dist_entrenamiento": sum(e) / len(e),
                  "dist_validacion": sum(a) / len(a)})
t = pd.DataFrame(filas)
t.to_csv(out + "entrenamiento_vs_validacion.csv", index=False)
print(t.round(2).to_string(index=False))
