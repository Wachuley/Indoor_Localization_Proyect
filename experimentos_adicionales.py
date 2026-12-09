#!/usr/bin/env python3
"""Experimentos adicionales de localizacion en interiores (validacion interna).

Uso:  python experimentos_adicionales.py --datos datos_entrenamiento.csv --salida resultados_experimentos

Las 4 sesiones del holdout original solo se usan para identificarlas y excluirlas.
Toda comparacion se hace con GroupKFold(5) sobre las 9 sesiones de desarrollo.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, PolynomialFeatures,
                                   SplineTransformer, StandardScaler)

SEMILLA = 42
FEATURES = ["acc_x", "acc_y", "acc_z", "mag_x", "mag_y", "mag_z",
            "azimut_z", "pitch_x", "roll_y"]
TARGETS = ["coordenada_x", "coordenada_y"]
REJILLA = {"modelo__n_estimators": [200, 400], "modelo__max_features": [1.0, "sqrt"],
           "modelo__min_samples_leaf": [1, 2, 4], "modelo__max_depth": [None, 20]}
AZUL, NARANJA, GRIS, TINTA = "#2a78d6", "#eb6834", "#a8a7a0", "#0b0b0b"


# ---------------------------------------------------------------- features
def derivar(X, magnitudes=False, angulo=False):
    """Variables derivadas fila a fila (sin estadisticos ajustados)."""
    X = np.asarray(X, dtype=float)          # columnas en el orden de FEATURES
    extra = []
    if magnitudes:
        extra += [np.linalg.norm(X[:, 0:3], axis=1), np.linalg.norm(X[:, 3:6], axis=1)]
    if angulo:                               # azimut en grados -> radianes
        rad = np.deg2rad(X[:, 6])
        extra += [np.sin(rad), np.cos(rad)]
    return np.column_stack([X, *extra]) if extra else X


VARIANTES = {"F0 originales": {},
             "F1 + magnitudes": {"magnitudes": True},
             "F2 + magnitudes + sen/cos azimut": {"magnitudes": True, "angulo": True}}


def base(variante):
    return [("imputacion", SimpleImputer(strategy="median")),
            ("derivadas", FunctionTransformer(derivar, kw_args=VARIANTES[variante]))]


def p_splines(v):
    return Pipeline(base(v) + [
        ("splines", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
        ("escalado", StandardScaler()), ("modelo", Ridge(alpha=1.0))])


def p_extra(v, **kw):
    return Pipeline(base(v) + [("modelo", ExtraTreesRegressor(
        random_state=SEMILLA, n_jobs=-1, **kw))])


def modelos_fijos():
    m = {
        ("Baseline media", "-"): Pipeline([("modelo", DummyRegressor(strategy="mean"))]),
        ("Regresion lineal", "F0 originales"): Pipeline(base("F0 originales") + [
            ("escalado", StandardScaler()), ("modelo", LinearRegression())]),
        ("Polinomial grado 2", "F0 originales"): Pipeline(base("F0 originales") + [
            ("polinomios", PolynomialFeatures(degree=2, include_bias=False)),
            ("escalado", StandardScaler()), ("modelo", Ridge(alpha=1.0))]),
    }
    for v in VARIANTES:
        m[("Splines", v)] = p_splines(v)
    return m


# ---------------------------------------------------------------- metricas
def distancia(y, p):
    return np.linalg.norm(np.asarray(y) - np.asarray(p), axis=1)


def puntaje_distancia(est, X, y):
    return -distancia(y, est.predict(X)).mean()


def metricas(y, p):
    y, p = np.asarray(y), np.asarray(p)
    d = distancia(y, p)
    mae = mean_absolute_error(y, p, multioutput="raw_values")
    rmse = np.sqrt(mean_squared_error(y, p, multioutput="raw_values"))
    return {"MAE_X": mae[0], "MAE_Y": mae[1], "RMSE_X": rmse[0], "RMSE_Y": rmse[1],
            "dist_media": d.mean(), "dist_mediana": np.median(d),
            "dist_p90": np.percentile(d, 90),
            "R2": r2_score(y, p, multioutput="uniform_average")}


def etiqueta(m, v):
    return m if v == "-" else f"{m} [{v.split()[0]}]"


# ---------------------------------------------------------------- figuras
def estilo():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": .6,
                         "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200,
                         "text.color": TINTA})


def guardar(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def main():
    pa = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--datos", type=Path, default=Path("datos_entrenamiento.csv"))
    pa.add_argument("--salida", type=Path, default=Path("resultados_experimentos"))
    a = pa.parse_args()
    out, fig_dir = a.salida, a.salida / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)
    estilo()

    df = pd.read_csv(a.datos)
    assert df[FEATURES + TARGETS].notna().all().all()
    i_dev, i_hold = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEMILLA)
                         .split(df, groups=df.sesion_inferida))
    dev = df.iloc[i_dev].reset_index(drop=True)
    ses_hold = sorted(df.sesion_inferida.iloc[i_hold].unique())
    ses_dev = sorted(dev.sesion_inferida.unique())
    assert len(ses_dev) == 9 and not set(ses_dev) & set(ses_hold)
    X, y, g = dev[FEATURES], dev[TARGETS], dev.sesion_inferida
    folds = list(GroupKFold(n_splits=5).split(X, y, g))
    print("Desarrollo:", ses_dev, len(dev), "| holdout excluido:", ses_hold, len(i_hold))

    # Composicion de folds y cobertura espacial
    comp = []
    for k, (tr, va) in enumerate(folds, 1):
        assert not set(g.iloc[tr]) & set(g.iloc[va])
        P_tr = dev.iloc[tr][TARGETS].drop_duplicates().to_numpy()
        cerca = np.min(np.linalg.norm(
            dev.iloc[va][TARGETS].to_numpy()[:, None] - P_tr[None], axis=2), axis=1)
        comp.append({"fold": k,
                     "sesiones_validacion": " ".join(map(str, sorted(g.iloc[va].unique()))),
                     "n_entrenamiento": len(tr), "n_validacion": len(va),
                     "pct_lugares_vistos": 100 * dev.place_id.iloc[va].isin(
                         set(dev.place_id.iloc[tr])).mean(),
                     "dist_mediana_a_punto_entrenado": np.median(cerca)})
    pd.DataFrame(comp).to_csv(out / "composicion_folds.csv", index=False)
    print(pd.DataFrame(comp).to_string(index=False))

    # ------------------------------------------------ validacion cruzada
    oof, por_fold, busq = {}, [], []

    def registrar(clave, k, va, pred):
        oof.setdefault(clave, np.full((len(dev), 2), np.nan))[va] = pred
        por_fold.append({"modelo": clave[0], "features": clave[1], "fold": k,
                         **metricas(y.iloc[va], pred)})

    for k, (tr, va) in enumerate(folds, 1):
        for clave, modelo in modelos_fijos().items():
            modelo.fit(X.iloc[tr], y.iloc[tr])
            registrar(clave, k, va, modelo.predict(X.iloc[va]))
        # Extra Trees: validacion cruzada ANIDADA (busqueda solo en entrenamiento externo)
        for v in VARIANTES:
            gs = GridSearchCV(p_extra(v), REJILLA, scoring=puntaje_distancia,
                              cv=GroupKFold(n_splits=4), n_jobs=1)
            gs.fit(X.iloc[tr], y.iloc[tr], groups=g.iloc[tr])
            registrar(("Extra Trees", v), k, va, gs.predict(X.iloc[va]))
            busq.append({"fold_externo": k, "features": v,
                         **{n.split("__")[1]: str(x) for n, x in gs.best_params_.items()},
                         "dist_media_interna": -gs.best_score_})
            print(f"fold {k} {v}: {gs.best_params_}", flush=True)

    por_fold = pd.DataFrame(por_fold)
    por_fold.to_csv(out / "metricas_por_fold.csv", index=False)
    pd.DataFrame(busq).to_csv(out / "hiperparametros_por_fold.csv", index=False)

    # ------------------------------------------------ resumen comparativo
    d_base = distancia(y, oof[("Baseline media", "-")])
    base_fold = por_fold[por_fold.modelo == "Baseline media"].set_index("fold").dist_media
    filas = []
    for (m, v), pred in oof.items():
        t = por_fold[(por_fold.modelo == m) & (por_fold.features == v)].set_index("fold")
        r = {"modelo": m, "features": v}
        for c in ["dist_media", "dist_mediana", "dist_p90", "MAE_X", "MAE_Y",
                  "RMSE_X", "RMSE_Y", "R2"]:
            r[f"{c}_media_folds"], r[f"{c}_std_folds"] = t[c].mean(), t[c].std(ddof=1)
        r.update({f"{c}_oof": x for c, x in metricas(y, pred).items()})
        r["mejora_pct_vs_baseline"] = 100 * (base_fold.mean() - t.dist_media.mean()) / base_fold.mean()
        r["mejora_pct_vs_baseline_oof"] = 100 * (d_base.mean() - distancia(y, pred).mean()) / d_base.mean()
        r["folds_mejor_que_baseline"] = int((t.dist_media < base_fold).sum())
        ds, bs = pd.Series(distancia(y, pred)).groupby(g).mean(), pd.Series(d_base).groupby(g).mean()
        r["sesiones_mejor_que_baseline"] = int((ds < bs).sum())
        r["dist_media_promedio_sesiones"] = ds.mean()
        filas.append(r)
    comp_mod = pd.DataFrame(filas).sort_values("dist_media_media_folds")
    comp_mod.to_csv(out / "comparacion_modelos_cv.csv", index=False)
    print(comp_mod[["modelo", "features", "dist_media_media_folds", "dist_media_std_folds",
                    "dist_media_oof", "folds_mejor_que_baseline"]].to_string(index=False))

    # ------------------------------------------------ predicciones OOF
    pred_df = dev[["sesion_inferida", "place_id", "visita_id", "timestamp"]].copy()
    pred_df["fold"] = 0
    for k, (_, va) in enumerate(folds, 1):
        pred_df.loc[va, "fold"] = k
    pred_df["real_x"], pred_df["real_y"] = y.coordenada_x, y.coordenada_y
    largas, ses, lug = [pred_df], [], []
    for (m, v), p in oof.items():
        n = etiqueta(m, v)
        largas.append(pd.DataFrame({f"{n} pred_x": p[:, 0], f"{n} pred_y": p[:, 1],
                                    f"{n} distancia": distancia(y, p)}))
        t = dev[["sesion_inferida", "place_id"]].assign(
            d=distancia(y, p), ax=np.abs(p[:, 0] - y.coordenada_x),
            ay=np.abs(p[:, 1] - y.coordenada_y),
            sx=p[:, 0] - y.coordenada_x, sy=p[:, 1] - y.coordenada_y)
        for col, destino in [("sesion_inferida", ses), ("place_id", lug)]:
            ag = t.groupby(col).agg(
                n=("d", "size"), dist_media=("d", "mean"), dist_mediana=("d", "median"),
                MAE_X=("ax", "mean"), MAE_Y=("ay", "mean"),
                sesgo_X=("sx", "mean"), sesgo_Y=("sy", "mean")).reset_index()
            ag.insert(0, "features", v)
            ag.insert(0, "modelo", m)
            destino.append(ag)
    pd.concat(largas, axis=1).to_csv(out / "predicciones_oof.csv", index=False)
    ses = pd.concat(ses)
    ses.to_csv(out / "errores_por_sesion.csv", index=False)
    coords = dev.groupby("place_id").agg(coordenada_x=("coordenada_x", "first"),
                                         coordenada_y=("coordenada_y", "first"),
                                         n_sesiones=("sesion_inferida", "nunique")).reset_index()
    lug = pd.concat(lug).merge(coords, on="place_id")
    lug.to_csv(out / "errores_por_ubicacion.csv", index=False)

    perc = pd.DataFrame([{"modelo": m, "features": v,
                          **{f"p{q}": np.percentile(distancia(y, p), q) for q in [50, 75, 90, 95]}}
                         for (m, v), p in oof.items()])
    perc.to_csv(out / "percentiles_error.csv", index=False)

    sesgo = []
    for (m, v), p in oof.items():
        r = {"modelo": m, "features": v}
        for j, eje in enumerate("XY"):
            real, res = y.iloc[:, j].to_numpy(), p[:, j] - y.iloc[:, j].to_numpy()
            r[f"sesgo_medio_{eje}"] = res.mean()
            r[f"std_pred_{eje}"], r[f"std_real_{eje}"] = p[:, j].std(), real.std()
            r[f"corr_pred_real_{eje}"] = np.corrcoef(p[:, j], real)[0, 1] if p[:, j].std() > 0 else np.nan
            r[f"corr_residuo_real_{eje}"] = np.corrcoef(res, real)[0, 1]
        sesgo.append(r)
    pd.DataFrame(sesgo).to_csv(out / "sesgo_y_dispersion.csv", index=False)

    # Mejor modelo (criterio: menor distancia media promedio entre folds, sin baseline)
    mejor = comp_mod[comp_mod.modelo != "Baseline media"].iloc[0]
    clave = (mejor.modelo, mejor.features)
    print("MEJOR:", clave)

    # Configuracion final de Extra Trees (seleccion en las 9 sesiones; exploratoria)
    finales = []
    for v in VARIANTES:
        gs = GridSearchCV(p_extra(v), REJILLA, scoring=puntaje_distancia,
                          cv=folds, n_jobs=1).fit(X, y)
        finales.append({"features": v,
                        **{n.split("__")[1]: str(x) for n, x in gs.best_params_.items()},
                        "dist_media_seleccion": -gs.best_score_,
                        "dist_media_peor_config": -gs.cv_results_["mean_test_score"].min()})
    finales = pd.DataFrame(finales)
    finales.to_csv(out / "extra_trees_config_final.csv", index=False)
    print(finales.to_string(index=False))

    # ------------------------------------------------ importancia por permutacion
    f_et = finales.set_index("features").loc["F0 originales"]
    kw_et = {"n_estimators": int(f_et.n_estimators),
             "max_features": "sqrt" if f_et.max_features == "sqrt" else float(f_et.max_features),
             "min_samples_leaf": int(f_et.min_samples_leaf),
             "max_depth": None if f_et.max_depth == "None" else int(f_et.max_depth)}
    objetivos_imp = {"Extra Trees [F0]": p_extra("F0 originales", **kw_et)}
    if clave[0] != "Extra Trees":
        objetivos_imp[etiqueta(*clave)] = modelos_fijos()[clave]
    imp = []
    for nombre, mod in objetivos_imp.items():
        for k, (tr, va) in enumerate(folds, 1):
            mod.fit(X.iloc[tr], y.iloc[tr])
            r = permutation_importance(mod, X.iloc[va], y.iloc[va], scoring=puntaje_distancia,
                                       n_repeats=10, random_state=SEMILLA, n_jobs=1)
            imp += [{"modelo": nombre, "fold": k, "variable": c, "aumento_dist_media": r.importances_mean[j]}
                    for j, c in enumerate(FEATURES)]
    imp = pd.DataFrame(imp)
    imp.to_csv(out / "importancia_permutacion_por_fold.csv", index=False)

    # ------------------------------------------------ diagnostico complementario
    # Visitas completas fuera, pero con puntos vecinos de la misma sesion en entrenamiento.
    # NO se usa para seleccionar nada y NO es comparable con la validacion por sesion.
    diag = []
    cv_v = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
                .split(X, y, dev.visita_id))
    mods = {k: v for k, v in modelos_fijos().items() if k[1] in ("-", "F0 originales")}
    mods[("Extra Trees", "F0 originales")] = p_extra("F0 originales", **kw_et)
    for (m, v), mod in mods.items():
        p = np.zeros((len(dev), 2))
        for tr, va in cv_v:
            p[va] = mod.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
        diag.append({"modelo": m, "features": v, **metricas(y, p)})
    diag = pd.DataFrame(diag)
    diag.to_csv(out / "diagnostico_cv_por_visita.csv", index=False)
    print(diag.to_string(index=False))

    # ------------------------------------------------ figuras
    # F1 mapa de sesiones (usa solo coordenadas, no sensores)
    pts = df[["sesion_inferida"] + TARGETS].drop_duplicates()
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    for s, t in pts.groupby("sesion_inferida"):
        dv = s in ses_dev
        ax.scatter(t.coordenada_x, t.coordenada_y, s=16, color=AZUL if dv else NARANJA,
                   marker="o" if dv else "s")
        desf = {7: (-2.6, -1.0), 8: (2.4, 0), 9: (0, 1.3), 10: (-2.4, 1.0),
                12: (2.0, 0), 13: (3.0, -.4), 5: (-1.8, 6),
                3: (-1.2, 3.0), 4: (1.0, 4.0)}.get(s, (0, 1.5))
        ax.annotate(f"S{s}", (t.coordenada_x.mean() + desf[0], t.coordenada_y.mean() + desf[1]),
                    ha="center", va="center", fontsize=8, fontweight="bold")
    ax.scatter([], [], color=AZUL, label="Desarrollo (9 sesiones)")
    ax.scatter([], [], color=NARANJA, marker="s", label="Holdout original (4 sesiones)")
    ax.legend(frameon=False, loc="center")
    ax.set(xlabel="Coordenada X (unidad local)", ylabel="Coordenada Y (unidad local)",
           xlim=(-2, 39), ylim=(-2.5, 37), aspect="equal")
    guardar(fig, fig_dir / "fig_mapa_sesiones.png")

    # EDA: distribuciones y correlaciones (solo desarrollo)
    fig, axes = plt.subplots(3, 3, figsize=(7, 5.4))
    for ax, c in zip(axes.flat, FEATURES):
        ax.hist(dev[c], bins=40, color=AZUL)
        ax.set_title(c, fontsize=9)
    guardar(fig, fig_dir / "fig_distribuciones.png")
    C = dev[FEATURES + TARGETS].corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#e34948"])
    im = ax.imshow(C, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(C)), C.columns)
    ax.grid(False)
    for i in range(len(C)):
        for j in range(len(C)):
            ax.text(j, i, f"{C.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(C.iat[i, j]) > .65 else TINTA)
    fig.colorbar(im, shrink=.8, label="Correlacion de Pearson")
    guardar(fig, fig_dir / "fig_correlaciones.png")

    # Comparacion de distancias
    t = comp_mod.iloc[::-1]
    nombres = [etiqueta(m, v) for m, v in zip(t.modelo, t.features)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(nombres, t.dist_media_media_folds, xerr=t.dist_media_std_folds, height=.62,
            color=[GRIS if m == "Baseline media" else AZUL for m in t.modelo],
            error_kw={"ecolor": "#52514e", "elinewidth": 1, "capsize": 3})
    for i, (m, s) in enumerate(zip(t.dist_media_media_folds, t.dist_media_std_folds)):
        ax.text(m + s + .3, i, f"{m:.2f}", va="center", fontsize=8)
    ax.set(xlabel="Distancia euclidiana media: promedio y desviacion entre 5 folds")
    ax.grid(axis="y", visible=False)
    guardar(fig, fig_dir / "fig_comparacion_cv.png")

    # Real vs predicho y residuos (mejor modelo)
    p = oof[clave]
    fig, axes = plt.subplots(2, 2, figsize=(7, 6.4))
    for j, eje in enumerate("XY"):
        real = y.iloc[:, j].to_numpy()
        ax = axes[0, j]
        ax.scatter(real, p[:, j], s=3, alpha=.15, color=AZUL, rasterized=True)
        lim = [min(real.min(), p[:, j].min()), max(real.max(), p[:, j].max())]
        ax.plot(lim, lim, "--", color=TINTA, lw=1)
        ax.set(title=f"{eje}: real vs. predicho", xlabel=f"{eje} real", ylabel=f"{eje} predicho")
        ax = axes[1, j]
        ax.scatter(p[:, j], p[:, j] - real, s=3, alpha=.15, color=AZUL, rasterized=True)
        ax.axhline(0, color=TINTA, lw=1, ls="--")
        ax.set(title=f"{eje}: residuos", xlabel=f"{eje} predicho", ylabel="predicho - real")
    guardar(fig, fig_dir / "fig_real_vs_predicho.png")

    # Error por sesion
    s_m = ses[(ses.modelo == clave[0]) & (ses.features == clave[1])].set_index("sesion_inferida")
    s_b = ses[ses.modelo == "Baseline media"].set_index("sesion_inferida")
    x = np.arange(len(s_m))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - .2, s_b.dist_media, .38, color=GRIS, label="Baseline")
    ax.bar(x + .2, s_m.dist_media, .38, color=AZUL, label=etiqueta(*clave))
    ax.set_xticks(x, [f"S{s}\nn={n}" for s, n in zip(s_m.index, s_m.n)])
    ax.set(ylabel="Distancia media (unidad local)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(s_b.dist_media.max(), s_m.dist_media.max()) * 1.2)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    guardar(fig, fig_dir / "fig_error_por_sesion.png")

    # Error por ubicacion
    l = lug[(lug.modelo == clave[0]) & (lug.features == clave[1]) & (lug.n >= 20)]
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    seq = matplotlib.colors.LinearSegmentedColormap.from_list(
        "s", ["#b7d3f6", "#5598e7", "#256abf", "#0d366b"])
    sc = ax.scatter(l.coordenada_x, l.coordenada_y, c=l.dist_media, cmap=seq, s=18)
    fig.colorbar(sc, shrink=.8, label="Distancia media de error (unidad local)")
    ax.set(xlabel="Coordenada X", ylabel="Coordenada Y", aspect="equal")
    guardar(fig, fig_dir / "fig_error_por_ubicacion.png")

    # Importancia
    nom = list(objetivos_imp)
    fig, axes = plt.subplots(1, len(nom), figsize=(3.6 * len(nom), 3.6), squeeze=False)
    for ax, n in zip(axes[0], nom):
        t = imp[imp.modelo == n].groupby("variable").aumento_dist_media.agg(["mean", "std"]).sort_values("mean")
        ax.barh(t.index, t["mean"], xerr=t["std"], color=AZUL, height=.62,
                error_kw={"ecolor": "#52514e", "elinewidth": 1, "capsize": 2})
        ax.axvline(0, color=TINTA, lw=.8)
        ax.set(title=n, xlabel="Aumento del error al permutar")
        ax.grid(axis="y", visible=False)
    guardar(fig, fig_dir / "fig_importancia.png")
    print("Listo:", out.resolve())


if __name__ == "__main__":
    main()
