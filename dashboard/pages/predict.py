import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import chart
from dashboard.utils.data import ROOT, resource
from telecom_churn.prediction import FIELDS, OPTIONS, batch, validate


def show(multi):
    path = ROOT / "examples/sample_customers.csv"
    if multi:
        st.download_button("Şablonu indir", path.read_bytes(), "ornek.csv")
        upload = st.file_uploader("Müşteri listesi", type="csv")
        if upload:
            result = batch(pd.read_csv(upload), resource())
            st.dataframe(result)
            st.bar_chart(result.Risk.value_counts())
            st.download_button(
                "Sonuçları indir", result.to_csv(index=False).encode("utf-8-sig"), "sonuc.csv"
            )
        return
    st.caption(
        "Demo risk grupları %35 ve %65 sınırlarını kullanır. Sınıf kararı ayrıca %10 eşiğiyle verilir."
    )
    examples = pd.read_csv(path)
    for i, (c, label) in enumerate(zip(st.columns(3), ["Düşük", "Orta", "Yüksek"])):
        if c.button(label + " risk örneği"):
            st.session_state["example"] = i
            for k in FIELDS:
                st.session_state.pop(k, None)
    row = examples.iloc[st.session_state.get("example", 0)].to_dict()
    labels = [
        "Cinsiyet",
        "65 yaş ve üzeri",
        "Eş",
        "Bakmakla yükümlü olduğu kişi",
        "Abonelik (ay)",
        "Telefon",
        "Çoklu hat",
        "İnternet",
        "Çevrimiçi güvenlik",
        "Yedekleme",
        "Cihaz koruma",
        "Teknik destek",
        "TV",
        "Film",
        "Sözleşme",
        "Kağıtsız fatura",
        "Ödeme",
        "Aylık ücret",
        "Toplam ücret",
    ]
    cols = st.columns(3)
    for i, k in enumerate(FIELDS[1:]):
        c = cols[i % 3]
        if k in OPTIONS:
            opts = OPTIONS[k]
            if k in FIELDS[9:15] or k == "MultipleLines":
                off = row["PhoneService" if k == "MultipleLines" else "InternetService"] == "No"
                opts = opts[-1:] if off else opts[:2]
            row[k] = c.selectbox(
                labels[i],
                opts,
                index=opts.index(row[k]) if row[k] in opts else 0,
                key=k,
                disabled=len(opts) == 1,
            )
        else:
            row[k] = c.number_input(labels[i], min_value=0.0, value=float(row[k]), key=k)
    if st.button("Tahmin Et", type="primary"):
        import matplotlib.pyplot as plt
        import shap

        from telecom_churn.explainability import contributions

        x = validate(pd.DataFrame([row]))
        result = batch(x, resource())
        st.dataframe(result)
        chart(
            go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=float(result.Kayıp.iloc[0]) * 100,
                    number={"suffix": "%"},
                    title={"text": "Kayıp olasılığı"},
                    gauge={"axis": {"range": [0, 100]}},
                )
            )
        )
        e = contributions(resource()[0], x)[0]
        v = pd.Series(e.values, index=e.feature_names)
        st.write("Riski en çok artıran alan", v.idxmax(), " · En çok azaltan alan", v.idxmin())
        st.dataframe(
            pd.concat([v[v > 0].nlargest(5), v[v < 0].nsmallest(5)]).rename("Log-odds katkısı")
        )
        shap.plots.waterfall(e, show=False)
        st.pyplot(plt.gcf())
        plt.close()
