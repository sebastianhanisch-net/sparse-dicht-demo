"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import sdn_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


# --- Wertkarte -------------------------------------------------------------------------------------------------------------------------------------

def build_wertkarte(karte: dict, titel: str):
    """Karte eines Labyrinths nach k Episoden: grau = Wert der Zelle noch gleich dem Anfangswert, orange = Wert gesunken, türkis = Wert gestiegen (gegenüber dem Anfangswert).
    Regale sind dunkelgrau. Start (S) und Ziel (Z) sind beschriftet."""
    welt = karte["welt"]
    z0 = np.zeros((welt.zeilen, welt.spalten))                       # 0 = Regal
    xs = np.array([c for _r, c in welt.zellen])
    ys = np.array([r for r, _c in welt.zellen])
    z0[ys, xs] = 1.0                                                  # 1 = freie Zelle
    diff = np.full((welt.zeilen, welt.spalten), np.nan)
    d = karte["wert"] - karte["entwurf"].q0
    geaendert = karte["geaendert"]
    diff[ys[geaendert], xs[geaendert]] = d[geaendert]
    m = float(np.abs(d[geaendert]).max()) if geaendert.any() else 1.0
    m = m if m > 0 else 1.0
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=z0, x=list(range(welt.spalten)), y=list(range(welt.zeilen)), zmin=0, zmax=1, colorscale=[[0, C.COLOR_REGAL], [0.5, C.COLOR_REGAL], [0.5, C.COLOR_GRAU],
                                                                                                                       [1, C.COLOR_GRAU]], showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    fig.add_trace(go.Heatmap(z=diff, x=list(range(welt.spalten)), y=list(range(welt.zeilen)), zmin=-m, zmax=m, colorscale=[[0, "#d9792b"], [0.5, "#f0eee8"], [1, "#2F6B65"]], showscale=False,
                             xgap=2, ygap=2, hovertemplate="Zeile %{y}, Spalte %{x}<br>Wert − Anfangswert: %{z:.3g}<extra></extra>", hoverongaps=False))
    for s, text in ((welt.start, "S"), (welt.ziel, "Z")):
        fig.add_trace(go.Scatter(x=[xs[s]], y=[ys[s]], mode="text", text=[text], textfont=dict(size=16, color="#111"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[-0.5, welt.spalten - 0.5], y=[-0.5, welt.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), title=dict(text=titel, font=dict(size=14)), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


# --- Güte-Kurve ------------------------------------------------------------------------------------------------------------------------------------

def build_guete(raster, serien: dict, obergrenze: int):
    """serien: Name -> dict(kurven=(Läufe, Raster) Anteile in [0, 1], farbe, gestrichelt). Dünne Linien: einzelne Läufe, kräftige Linie: Median über die Läufe."""
    x = np.asarray(raster)[1:]
    fig = go.Figure()
    for name, s in serien.items():
        k = np.asarray(s["kurven"])[:, 1:] * 100.0
        for i in range(k.shape[0]):
            fig.add_trace(go.Scatter(x=x, y=k[i], mode="lines", line=dict(color=s["farbe"], width=1), opacity=0.22, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=np.median(k, axis=0), mode="lines", name=name, line=dict(color=s["farbe"], width=4, dash="dot" if s.get("gestrichelt") else "solid"),
                                 hovertemplate=f"{name}<br>nach %{{x}} Episoden: %{{y:.0f}} % des Optimums (Median)<extra></extra>"))
    fig.update_xaxes(title_text="Episoden (logarithmisch)", type="log", range=[0, np.log10(obergrenze)])
    fig.update_yaxes(title_text="bisher erreichte Güte (% des Optimums)", range=[0, 103])
    fig.add_hline(y=C.MESSLATTE * 100, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    return _base(fig, 400)


# --- Anfangswert-Kurve (vorgerechnet) ------------------------------------------------------------------------------------------------------------

def _symlog(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log10(1.0 + np.abs(x))


def build_q0_kurve(reihe: dict, obergrenze: int):
    """Median der Episoden bis zur Messlatte gegen den Anfangswert minus Ruhewert (beide Entwürfe, vorgerechnet). Läufe ohne Messlatte nach der Obergrenze sind als Kreuz mit der Zahl der Abbrüche
    am oberen Rand eingetragen; die senkrechte Linie ist der Ruhewert."""
    fig = go.Figure()
    fig.add_vrect(x0=-2.2, x1=0, fillcolor=C.COLOR_FALLE, line_width=0, layer="below")
    for art, farbe in (("spaerlich", C.COLOR_SPAERLICH), ("dicht", C.COLOR_DICHT)):
        pts = reihe[art]
        if not pts:
            continue
        x = _symlog([p["x"] for p in pts])
        y = [p["median"] for p in pts]
        falle = [p["abbrueche"] * 2 > p["laeufe"] for p in pts]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=farbe, width=2), showlegend=False, hoverinfo="skip", opacity=0.6))
        norm = [i for i, f in enumerate(falle) if not f]
        fig.add_trace(go.Scatter(x=[x[i] for i in norm], y=[y[i] for i in norm], mode="markers", name=C.ENTWURF_NAMEN[art], marker=dict(color=farbe, size=9),
                                 customdata=[[pts[i]["q0"], pts[i]["median"], pts[i]["abbrueche"]] for i in norm],
                                 hovertemplate="Anfangswert %{customdata[0]}<br>Median %{customdata[1]:.0f} Episoden (Abbrüche: %{customdata[2]})<extra></extra>"))
        fl = [i for i, f in enumerate(falle) if f]
        if fl:
            fig.add_trace(go.Scatter(x=[x[i] for i in fl], y=[obergrenze] * len(fl), mode="markers+text", showlegend=False, text=[f"{pts[i]['abbrueche']}" for i in fl], textposition="top center",
                                     marker=dict(color=farbe, size=11, symbol="x"), customdata=[[pts[i]["q0"], pts[i]["abbrueche"], pts[i]["laeufe"]] for i in fl],
                                     hovertemplate="Anfangswert %{customdata[0]}<br>%{customdata[1]} von %{customdata[2]} Läufen nicht am Ziel nach der Obergrenze<extra></extra>"))
    fig.add_vline(x=0, line_color="rgba(60,60,60,0.9)", line_width=2)
    ticks = [-100, -10, -3, 0, 3, 10, 100]
    fig.update_xaxes(title_text="Anfangswert minus Ruhewert (Skala gestaucht)", tickvals=[float(_symlog(t)) for t in ticks], ticktext=[str(t) for t in ticks], range=[-2.2, 2.3])
    fig.update_yaxes(title_text="Episoden bis zur Messlatte (Median, logarithmisch)", type="log", range=[np.log10(20), np.log10(obergrenze * 2.2)])
    return _base(fig, 420)


# --- Verhältnis nach Rastergröße (vorgerechnet) ---------------------------------------------------------------------------------------------------

def build_raster(zeilen: list):
    """zeilen: je Rastergröße dict(n, normal=dict(punkt, unten, oben), optimistisch=dict(...)). Verhältnis der Mediane spärlich / dicht mit 95-%-Band (Ziehung von Labyrinthen)."""
    fig = go.Figure()
    xs = [f"{z['n']} × {z['n']}" for z in zeilen]
    for schl, name, farbe in (("normal", "Anfangswert 0 für beide", C.COLOR_SPAERLICH), ("optimistisch", "optimistisch (spärlich 10, dicht 9)", C.COLOR_OPTIMISTISCH)):
        y = [z[schl]["punkt"] for z in zeilen]
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines+markers", name=name, line=dict(color=farbe, width=3), marker=dict(size=9),
                                 error_y=dict(type="data", symmetric=False, array=[z[schl]["oben"] - z[schl]["punkt"] for z in zeilen],
                                              arrayminus=[z[schl]["punkt"] - z[schl]["unten"] for z in zeilen], color=farbe, thickness=1.5),
                                 hovertemplate=f"{name}<br>Raster %{{x}}: Verhältnis %{{y:.2f}}<extra></extra>"))
    fig.add_hline(y=1.0, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    fig.update_xaxes(title_text="Raster", type="category")
    fig.update_yaxes(title_text="Episoden spärlich / dicht (Median, logarithmisch)", type="log", range=[np.log10(0.5), np.log10(20)])
    return _base(fig, 380)
