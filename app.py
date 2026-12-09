import pickle
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import phik
import streamlit as st

DATA_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
MODEL_PATH = "model.pkl"

st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")


# Препроцессинг
def extract_number(value):
    if pd.isna(value):
        return np.nan

    num = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))

    return float(num.group()) if num else np.nan


KGM_TO_NM = 9.8


def parse_torque(value):
    if pd.isna(value):
        return (np.nan, np.nan)

    cleared = str(value).lower().replace(",", "")

    m_nm = re.search(r"(\d+(?:\.\d+)?)\s*(?:nm|n\s*m)", cleared)
    m_kgm = re.search(r"(\d+(?:\.\d+)?)\s*(?:kgm|kg\s*m|kg-m)", cleared)

    if m_nm:
        torque = float(m_nm.group(1))
    elif m_kgm:
        torque = float(m_kgm.group(1)) * KGM_TO_NM
    else:
        first = re.search(r"\d+(?:\.\d+)?", cleared)
        torque = float(first.group()) * (KGM_TO_NM if "kg" in cleared else 1.0)

    rpm_matches = re.findall(r"(\d+(?:\.\d+)?)\s*rpm", cleared)

    if rpm_matches:
        rpm = float(rpm_matches[-1])
    else:
        nums = re.findall(r"\d+(?:\.\d+)", cleared)
        rpm = float(nums[-1]) if len(nums) > 1 else np.nan

    return (torque, rpm)


@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train_data():
    return pd.read_csv(DATA_URL)


def prepare_raw(raw: pd.DataFrame) -> pd.DataFrame:
    X = raw.copy()

    # Числовые признаки, пришедшие строками с единицами измерения
    for col in ("mileage", "engine", "max_power"):
        if col in X and not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].apply(extract_number).astype(float)

    # torque: строка с единицами или уже готовое число
    if "torque" in X and not pd.api.types.is_numeric_dtype(X["torque"]):
        parsed = X["torque"].apply(parse_torque)
        X["torque"] = parsed.str[0]
        X["max_torque_rpm"] = parsed.str[1]
    elif "torque" in X and "max_torque_rpm" not in X:
        X["max_torque_rpm"] = np.nan
    
    return X


# Feature Engineering
def apply_feature_engineering(artifact, raw: pd.DataFrame) -> pd.DataFrame:
    X = prepare_raw(raw)

    X["brand"] = X["name"].str.split().str[0].str.lower().replace({"land": "land_rover"})
    X["age"] = (artifact["year_ref"] - X["year"]).clip(lower=0)
    X["km_log"] = np.log1p(X["km_driven"])
    X["owner_ord"] = X["owner"].str.lower().map(artifact["owner_ord_map"]).astype(float)

    num_feature_cols = [c for c in artifact["num_cols"] if c in X]
    X[num_feature_cols] = X[num_feature_cols].apply(lambda s: s.fillna(s.median()))

    for col in artifact["cat_cols"]:
        if col in X:
            X[col] = X[col].fillna(X[col].mode(dropna=True).iloc[0])

    num_part = pd.DataFrame(
        artifact["scaler"].transform(X[artifact["num_cols"]]),
        columns=artifact["num_cols"], index=X.index,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cat_part = pd.DataFrame(
            artifact["ohe"].transform(X[artifact["cat_cols"]]),
            columns=artifact["ohe"].get_feature_names_out(artifact["cat_cols"]),
            index=X.index,
        )

    return pd.concat([num_part, cat_part], axis=1)


def predict_prices(artifact, raw: pd.DataFrame) -> np.ndarray:
    X_full = apply_feature_engineering(artifact, raw)

    return np.expm1(artifact["model"].predict(X_full))


# Интерфейс
artifact = load_artifact()
train_df = load_train_data()

st.title("Оценка стоимости автомобиля")
st.markdown(
    "Модель: линейная регрессия на логарифме цены."
)

tab_eda, tab_predict, tab_model = st.tabs(["EDA", "Прогноз цены", "Модель"])

# EDA
with tab_eda:
    st.header("Исследовательский анализ")
    col1, col2 = st.columns(2)

    train_df_prep = prepare_raw(train_df)
    num_cols = train_df_prep.select_dtypes("number").columns.tolist()

    with col1:
        st.subheader("Распределение цены (log10)")
        hist = pd.cut(np.log10(train_df["selling_price"]), bins=30).value_counts().sort_index()
        hist.index = hist.index.astype(str)
        
        st.bar_chart(hist)

        st.subheader("Корреляция числовых признаков (Пирсон)")
        corr_matrix = train_df_prep[num_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap="coolwarm",
            linewidths=0.5,
            ax=ax
        )

        st.pyplot(fig)


    with col2:
        st.subheader("Топ-10 брендов")
        brands = train_df["name"].str.split().str[0].str.lower().value_counts().head(10)
        st.bar_chart(brands)

        st.subheader("Phi_K матрица")
        interval_cols = [col for col in num_cols if col != "selling_price"]
        df_phik = train_df_prep.drop(columns=["name"])

        phik_matrix = df_phik.phik_matrix(interval_cols=interval_cols, verbose=False)

        fig = plt.figure(figsize=(10, 8))
        sns.heatmap(phik_matrix, annot=True, fmt=".2f", cmap="viridis",
                    vmin=0, vmax=1, square=True, linewidths=0.5)

        st.pyplot(fig)

# Прогноз
with tab_predict:
    st.header("Прогноз цены")
    mode = st.radio("Способ ввода:", ["Форма (один автомобиль)", "CSV-файл"])

    if mode == "Форма (один автомобиль)":
        col1, col2, col3 = st.columns(3)
        with col1:
            name = st.text_input("Название (начинается с бренда)", "Maruti Swift VDI")
            year = st.number_input("Год выпуска", 1983, 2020, 2016)
            km_driven = st.number_input("Пробег, км", 0, 2_400_000, 50_000)
            seats = st.selectbox("Число мест", sorted(train_df["seats"].unique().tolist()), index=3)
        with col2:
            fuel = st.selectbox("Топливо", sorted(train_df["fuel"].unique()))
            seller_type = st.selectbox("Тип продавца", sorted(train_df["seller_type"].unique()))
            transmission = st.selectbox("Коробка передач", sorted(train_df["transmission"].unique()))
            owner = st.selectbox("Владелец", sorted(train_df["owner"].unique()))
        with col3:
            mileage = st.number_input("Расход, км/л", 0.0, 60.0, 18.0)
            engine = st.number_input("Объём двигателя, см³", 600, 7000, 1300)
            max_power = st.number_input("Макс. мощность, bhp", 20.0, 600.0, 90.0)
            torque = st.number_input("Крутящий момент, Нм", 0.0, 1000.0, 190.0)
            max_torque_rpm = st.number_input("Обороты макс. момента, rpm", 0, 10000, 2500)

        if st.button("Предсказать цену"):
            raw = pd.DataFrame([{
                "name": name, "year": int(year), "km_driven": int(km_driven),
                "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
                "owner": owner, "mileage": float(mileage), "engine": float(engine),
                "max_power": float(max_power), "torque": float(torque),
                "max_torque_rpm": float(max_torque_rpm), "seats": int(seats),
            }])
            pred = float(predict_prices(artifact, raw)[0])
            st.success(f"Оценочная стоимость: **{pred:,.0f} руб.**")
    else:
        st.markdown("CSV должен содержать колонки исходного датасета "
                    "(name, year, km_driven, fuel, seller_type, transmission, owner, "
                    "mileage, engine, max_power, torque, seats)."
                    "Подойдёт как исходный формат, так и предобработанный числовой.")
        file = st.file_uploader("Загрузите CSV", type="csv")
        if file is not None:
            raw = pd.read_csv(file)
            preds = predict_prices(artifact, raw)
            out = raw.copy()
            out["predicted_price"] = preds.round(0)
            st.dataframe(out.head(50))
            st.download_button("Скачать прогнозы", out.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")

# Модель
with tab_model:
    st.header("Коэффициенты модели")
    st.markdown("Модель обучена на логарифме цены: коэффициент показывает примерный "
                "прирост log(цены) при увеличении признака на одно стандартное отклонение.")

    feature_names = list(artifact["num_cols"]) + list(artifact["ohe"].get_feature_names_out(artifact["cat_cols"]))
    coefs = pd.Series(artifact["model"].coef_, index=feature_names)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(20)

    st.bar_chart(top.sort_values())
    st.dataframe(top.to_frame("коэффициент"))
