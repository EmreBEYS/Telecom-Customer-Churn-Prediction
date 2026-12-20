import plotly.express as px
import streamlit as st

from dashboard.components.charts import chart, counts
from dashboard.pages.predict import show
from dashboard.utils.data import ROOT, data, table
from telecom_churn.feature_engineering import TelecomFeatureEngineer

st.set_page_config(page_title="Telecom Churn Analytics", layout="wide")
pages = [
    "Genel Bakış",
    "Veri Seti",
    "Keşifsel Veri Analizi",
    "Feature Engineering",
    "Model Karşılaştırması",
    "XGBoost Laboratuvarı",
    "Müşteri Tahmini",
    "Toplu Tahmin",
    "Açıklanabilir Yapay Zekâ",
    "Proje Hakkında",
]
st.sidebar.title("Telecom Churn Analytics")
page = st.sidebar.radio("Analiz menüsü", pages)
st.sidebar.caption("İnönü Üniversitesi · v1.0.0-rc1")
st.caption("XGBoost Destekli Müşteri Kaybı Tahmin ve Analiz Sistemi")
st.title(page)
i = pages.index(page)


def doc(name):
    st.markdown((ROOT / f"docs/{name}.md").read_text(encoding="utf8"))


try:
    if i <= 3:
        x = data()
    if i == 0:
        st.caption(
            "Filtreler müşteri kartlarını ve grafikleri etkiler. F1 ve ROC-AUC sabit test sonuçlarıdır."
        )
        with st.expander("Filtreler"):
            for c, k in zip(st.columns(3), ["Contract", "InternetService", "PaymentMethod"]):
                selected = c.multiselect(k, x[k].unique())
                if selected:
                    x = x[x[k].isin(selected)]
            for k, maximum in [("tenure", 72), ("MonthlyCharges", 120)]:
                x = x[x[k].between(*st.slider(k, 0, maximum, (0, maximum)))]
        if x.empty:
            st.info("Bu filtrelerde müşteri yok.")
            st.stop()
        n = len(x)
        lost = (x.Churn == "Yes").sum()
        m = table("final_metrics").iloc[-1]
        for labels, values in [
            (
                ["Müşteri", "Ayrılan", "Aktif", "Kayıp oranı"],
                [n, lost, n - lost, f"{lost / n:.1%}"],
            ),
            (
                ["Aylık ücret", "Süre (ay)", "XGBoost F1", "ROC-AUC"],
                [
                    f"{x.MonthlyCharges.mean():.2f}",
                    f"{x.tenure.mean():.1f}",
                    f"{m.f1:.3f}",
                    f"{m.roc_auc:.3f}",
                ],
            ),
        ]:
            for c, label, value in zip(st.columns(4), labels, values):
                c.metric(label, value, border=True)
        left, right = st.columns(2)
        with left:
            chart(px.pie(x, names="Churn", hole=0.62, title="Müşteri dağılımı"))
            counts(x, "InternetService")
        with right:
            counts(x, "Contract")
            chart(px.histogram(x, x="tenure", color="Churn", title="Abonelik süresi"))
        st.bar_chart(x.assign(rate=x.Churn.eq("Yes")).groupby("Contract").rate.mean())
    elif i == 1:
        st.write(f"{len(x)} satır · {len(x.columns)} sütun")
        q = st.text_input("Müşteri kodu ara")
        st.dataframe(x[x.customerID.str.contains(q, regex=False)])
        st.dataframe(
            x.describe(include="all").T.assign(eksik=x.isna().sum(), tip=x.dtypes.astype(str))
        )
        counts(x, st.selectbox("Kategori", ["Contract", "PaymentMethod", "InternetService"]))
        doc("DATA_DICTIONARY")
    elif i == 2:
        k = st.selectbox("Değişken", ["tenure", "MonthlyCharges", "TotalCharges"])
        chart(px.histogram(x, x=k, color="Churn", marginal="box"))
        chart(px.scatter(x, x=k, y="MonthlyCharges" if k == "tenure" else "tenure", color="Churn"))
        chart(px.imshow(x.corr(numeric_only=True), text_auto=".2f"))
        counts(x, "Contract")
        st.write(
            "Aylık sözleşmelerde ayrılanların payı daha yüksek. Bu ilişki tek başına neden göstermez."
        )
    elif i == 3:
        doc("FEATURE_ENGINEERING")
        extended = TelecomFeatureEngineer().fit_transform(x)
        chart(px.histogram(extended, x=st.selectbox("Yeni alan", extended.columns[-10:])))
        st.dataframe(table("ablation"))
    elif i == 4:
        r = table("final_metrics")
        st.caption(
            "train_ap eğitim, validation_ap doğrulama, diğer başarı ölçüleri test kümesine aittir."
        )
        k = st.selectbox("Ölçüt", ["average_precision", "roc_auc", "f1", "recall"])
        selected = st.multiselect("Modeller", r.model.unique())
        st.dataframe((r[r.model.isin(selected)] if selected else r).sort_values(k, ascending=False))
        st.image(str(ROOT / "reports/figures/evaluation/comparison.png"))
        st.image(str(ROOT / "reports/figures/evaluation/matrices.png"))
        st.dataframe(table("optimization_results"))
    elif i == 5:
        st.subheader("Öğrenme eğrisi")
        st.line_chart(table("learning").set_index("n"))
        st.caption("Yatay eksen katlama başına eğitim kaydı, dikey eksen ortalama kesinliktir.")
        st.subheader("Optimize modelin ilk ağacı")
        st.code(
            """Ham skor → türevler → ayrım kazancı → yaprak katkısı → yeni skor

Aylık sözleşme göstergesi < 1
├─ Evet → Ortalama aylık harcama < 103,24
│         ├─ Evet → −0,2351
│         └─ Hayır → −0,0704
└─ Hayır → Çevrimiçi güvenlik yok göstergesi < 1
          ├─ Evet → −0,0037
          └─ Hayır → +0,2747""",
            language=None,
        )
        st.caption("Yaprak değerleri ham skora eklenir. Seçilen model 982 ağaç kullanır.")
        st.bar_chart(table("shap_importance").head(10).set_index("feature")["shap"])
        doc("XGBOOST_THEORY")
        st.image(str(ROOT / "reports/figures/optimization/search.png"))
        st.dataframe(table("optuna_trials"))
        st.line_chart(
            table("threshold_results").set_index("threshold")[["precision", "recall", "f2"]]
        )
    elif i in [6, 7]:
        show(i == 7)
    elif i == 8:
        doc("SHAP_THEORY")
        name = st.selectbox(
            "Grafik",
            ["summary", "bar", "dependence", "heatmap", "high", "low", "boundary", "fp", "fn"],
        )
        st.image(str(ROOT / f"reports/figures/shap/{name}.png"))
        st.dataframe(table("local"))
    else:
        st.write("Yunus Emre KUL · İnönü Üniversitesi · Bilgisayar Mühendisliği")
        st.markdown("[GitHub](https://github.com/EmreBEYS/Telecom-Customer-Churn-Prediction)")
        doc("METHODOLOGY")
        doc("FINAL_EVALUATION")
        doc("SHAP_THEORY")
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(str(exc))
