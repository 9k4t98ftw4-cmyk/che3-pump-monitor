import json
import __main__
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin


class Clipper(BaseEstimator, TransformerMixin):
    """Must match the class used in the notebook so the saved model can load."""
    def __init__(self, low=0.001, high=0.999):
        self.low, self.high = low, high
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.low, axis=0)
        self.hi_ = np.nanquantile(X, self.high, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


__main__.Clipper = Clipper  # the model was saved from a notebook, so it looks for __main__.Clipper


@st.cache_resource
def load_all():
    model = joblib.load("model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    df = pd.read_csv("test_replay.csv.gz", index_col=0, parse_dates=True)
    return model, meta, df


model, meta, df = load_all()
thr = meta["final_thr"]
b_sensor, b_thr = meta["baseline_sensor"], meta["baseline_thr"]
base_feats, feature_names = meta["base_feats"], meta["feature_names"]
ref = pd.Series(meta["ref"])
idx_all = df.index

st.title("CHE-3: Centrifugal Pump Condition Monitor")
st.markdown("Logistic Regression model trained on April–July 2018 sensor data "
            "(Kaggle *pump_sensor_data*). **Educational demo – not for real plant decisions.**")

tab1, tab2 = st.tabs(["Replay test data", "What-if"])

with tab1:
    examples = {"During failure 6": "2018-07-08 00:20",
                "During failure 7": "2018-07-25 14:30",
                "Shortly after restart (possible false alarm)": "2018-07-25 15:30",
                "Normal day in August": "2018-08-15 10:00"}
    choice = st.selectbox("Example times", list(examples))
    ts_text = st.text_input(f"Date and time ({idx_all[0]:%Y-%m-%d} to {idx_all[-1]:%Y-%m-%d})",
                            value=examples[choice])
    try:
        t = pd.Timestamp(ts_text)
        valid = idx_all[0] <= t <= idx_all[-1]
    except Exception:
        valid = False
    if not valid:
        st.warning(f"Enter a time between {idx_all[0]} and {idx_all[-1]}, e.g. 2018-07-25 14:30")
    else:
        t = idx_all[idx_all.get_indexer([t], method="nearest")[0]]
        p = float(df.at[t, "risk"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Model risk", f"{p:.2f}", help=f"Alarm threshold = {thr:.2f}")
        c2.metric(f"Baseline ({b_sensor} < {b_thr:.1f})",
                  "ABNORMAL" if df.at[t, b_sensor] < b_thr else "NORMAL")
        c3.metric("Actual recorded status", str(df.at[t, "machine_status"]))
        if p >= thr:
            st.error(f"⚠️ Model decision at {t}: ABNORMAL – inspect the pump")
        else:
            st.success(f"✅ Model decision at {t}: NORMAL")

        w = df.loc[t - pd.Timedelta(hours=3): t + pd.Timedelta(hours=3)]
        actual = w["target_A"].values == 1
        fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
        for ax, (col, lab) in zip(axes, [("sensor_10", "sensor_10 (current)"),
                                         ("sensor_04", "sensor_04 (speed)"),
                                         ("risk", "model risk")]):
            ax.plot(w.index, w[col].values, lw=0.9)
            ax.fill_between(w.index, 0, 1, where=actual, transform=ax.get_xaxis_transform(),
                            color="red", alpha=0.15)
            ax.axvline(t, color="black", ls="--", lw=1)
            ax.set_ylabel(lab, fontsize=8)
        axes[2].axhline(thr, color="gray", ls=":")
        axes[2].set_ylim(0, 1)
        axes[0].set_title("±3 h around the selected time (red = actual abnormal)")
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)

with tab2:
    st.markdown("Move the motor readings to see how the model reacts. Assumes the new values "
                "have held for the last hour, the previous 24 h were normal, and all other "
                "sensors stay at typical normal values. Sensor names follow an unofficial IBM mapping.")
    s10 = st.slider("sensor_10 – motor current, phase A", 0.0, 76.0, float(ref["sensor_10"]))
    s04 = st.slider("sensor_04 – motor speed", 0.0, 800.0, float(ref["sensor_04"]))
    s00 = st.slider("sensor_00 – motor vibration", 0.0, 2.6, float(ref["sensor_00"]))
    s12 = st.slider("sensor_12 – motor current, phase C", 0.0, 45.0, float(ref["sensor_12"]))

    raw = ref.copy()
    raw[["sensor_10", "sensor_04", "sensor_00", "sensor_12"]] = [s10, s04, s00, s12]
    row = {}
    for c in base_feats:
        row[c] = raw[c]
        row[c + "_mean60"] = raw[c]
        row[c + "_std60"] = 0.0
        row[c + "_dev24h"] = raw[c] - ref[c]
    x = pd.DataFrame([row])[feature_names].astype("float32")
    p2 = float(model.predict_proba(x)[0, 1])
    st.metric("Model risk", f"{p2:.2f}", help=f"Alarm threshold = {thr:.2f}")
    if p2 >= thr:
        st.error("⚠️ ABNORMAL")
    else:
        st.success("✅ NORMAL")
