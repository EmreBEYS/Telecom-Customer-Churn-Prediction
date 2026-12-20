import plotly.express as px
import streamlit as st


def chart(fig):
    fig.update_layout(
        height=330,
        margin={"t": 45, "b": 20, "l": 15, "r": 15},
        colorway=["#118e98", "#3866bc", "#eb9651"],
    )
    st.plotly_chart(fig, width="stretch")


def counts(x, k):
    chart(
        px.bar(
            x.groupby([k, "Churn"]).size().reset_index(name="Müşteri"),
            x=k,
            y="Müşteri",
            color="Churn",
            title=k,
        )
    )
