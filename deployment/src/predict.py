import streamlit as st
import pandas as pd
import pickle

def run():
    # load model
    with open('src/model_akhir.pkl', 'rb') as f:
        model = pickle.load(f)

    with open('src/choices.pkl', 'rb') as c:
        choices = pickle.load(c)

    st.title('Predict Car Price')

    st.write('### Jenis Mobil')
    manu = st.selectbox("Manufacturer", choices["manufacturer"], key="manu")

    models = choices["model_by_manu"].get(manu, [])

    if st.session_state.get("model") not in models:
        st.session_state["model"] = models[0] if models else None

    model_name = st.selectbox("Model", models, key="model")
    st.write("---")

    with st.form("predict_form", clear_on_submit=False):
        st.write("### Spesifikasi")

        # Numerikal
        year = st.number_input("Tahun Produksi", min_value=1990, max_value=2025, value=2015, step=1)
        engine_volume = st.number_input("Engine Volume (L)", min_value=0.0, max_value=8.0, value=2.5, step=0.1)
        mileage = st.number_input("Mileage (km)", min_value=0, max_value=1_000_000, value=80_000, step=500)
        levy = st.number_input("Levy (pajak)", min_value=0.0, value=0.0, step=10.0)
        airbags = st.number_input("Jumlah Airbags", min_value=0, max_value=20, value=6, step=1)
        cylinders = st.number_input("Jumlah Cylinders", min_value=1, max_value=16, value=4, step=1)

        # Kategorikal
        doors = st.selectbox("Doors", choices["doors"])
        category = st.selectbox("Category", choices["category"])
        fuel_type = st.selectbox("Fuel Type", choices["fuel_type"])
        gearbox_type = st.selectbox("Gearbox Type", choices["gearbox_type"])
        drive_wheels = st.selectbox("Drive Wheels", choices["drive_wheels"])
        wheel = st.selectbox("Wheel", choices["wheel"])
        color = st.selectbox("Color", choices["color"])
        leather_interior = st.selectbox("Leather Interior", [0, 1], index=1)
        is_turbo = st.selectbox("Turbo", [0, 1], index=0)

        predict = st.form_submit_button("Predict")

    
    data_inf = {
        "year": str(year), 
        "manufacturer": manu,
        "model": model_name,
        "category": category,
        "fuel_type": fuel_type,
        "gearbox_type": gearbox_type,
        "drive_wheels": drive_wheels,
        "wheel": wheel,
        "color": color,
        "doors": str(doors),
        "leather_interior": int(leather_interior),
        "is_turbo": int(is_turbo),
        "engine_volume": float(engine_volume),
        "mileage": float(mileage),
        "levy": float(levy),
        "airbags": int(airbags),
        "cylinders": int(cylinders),
        }

    if predict:
        data = pd.DataFrame([data_inf])
        st.dataframe(pd.DataFrame(data.T),width=500, height=500)
        prediction = model.predict(data)
        st.write(f'## Harga Mobil: ${int(prediction[0])}')


if __name__ == '__main__':
    run()