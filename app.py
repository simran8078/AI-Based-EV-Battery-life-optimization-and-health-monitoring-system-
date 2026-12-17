import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EV Battery AI Monitoring",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 AI-Based EV Battery Life Optimization")

st.subheader(
    "Battery Health Monitoring and Prediction Using Machine Learning"
)

st.write(
    "An intelligent system to monitor EV battery performance, "
    "predict battery health, estimate remaining useful life "
    "and identify potential failure risks."
)

st.markdown("---")


# ==================================================
# 2. FILE PATHS
# ==================================================

DATA_PATH = "data/EV_Predictive_Maintenance_Dataset_15min.csv"

SOH_PATH = "models/soh_model.pkl"
RUL_PATH = "models/rul_model.pkl"
FAILURE_PATH = "models/failure_model.pkl"


# ==================================================
# 3. DATASET LOADING
# ==================================================
@st.cache_data
def load_data():
    url = "https://github.com/simran8078/AI-Based-EV-Battery-life-optimization-and-health-monitoring-system-/releases/download/v1.0/EV_Predictive_Maintenance_Dataset_15min.-.Copy.csv"

    return pd.read_csv(url)

try:
    data=Load_data()
except Exception as e:
    st.error(f"Dataset loading error:{e}")
    st.stop()
    


# ==================================================
# 4. LOAD TRAINED ML MODELS
# ==================================================

@st.cache_resource
def load_models():

    SOH_PATH = "models/soh_model.pkl"
RUL_PATH = "models/rul_model.pkl"
FAILURE_PATH = "models/failure_model.pkl"

    return soh, rul, failure


for path in [SOH_PATH, RUL_PATH, FAILURE_PATH]:

    if not os.path.exists(path):
        st.error(f"Model file not found: {path}")
        st.stop()

try:

    soh_model, rul_model, failure_model = load_models()

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# ==================================================
# 5. FEATURE CONFIGURATION
# ==================================================

features = [
    "SoC",
    "Battery_Voltage",
    "Battery_Current",
    "Battery_Temperature",
    "Charge_Cycles",
    "Motor_Temperature",
    "Motor_Vibration",
    "Motor_Torque",
    "Motor_RPM",
    "Power_Consumption",
    "Brake_Pad_Wear",
    "Brake_Pressure",
    "Reg_Brake_Efficiency",
    "Tire_Pressure",
    "Tire_Temperature",
    "Suspension_Load",
    "Ambient_Temperature",
    "Ambient_Humidity",
    "Load_Weight",
    "Driving_Speed",
    "Distance_Traveled",
    "Idle_Time",
    "Route_Roughness"
]

missing_features = [
    feature for feature in features
    if feature not in data.columns
]

if missing_features:

    st.error(
        f"Missing dataset columns: {missing_features}"
    )
    st.stop()


# ==================================================
# 6. DEFAULT INPUT VALUES
# ==================================================

default_values = (
    data[features]
    .apply(pd.to_numeric, errors="coerce")
    .median()
    .fillna(0)
    .to_dict()
)


# ==================================================
# 7. SIDEBAR CONFIGURATION
# ==================================================

st.sidebar.title("⚙️ Battery Configuration")

mode = st.sidebar.radio(
    "Choose Input Mode",
    [
        "Basic Mode",
        "Advanced Mode",
        "Automatic Mode"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-Based EV Battery Monitoring System"
)

input_values = default_values.copy()


# ==================================================
# 8. BASIC MODE
# ==================================================

if mode == "Basic Mode":

    st.header("👤 Basic Battery Information")

    st.info(
        "Enter basic battery information. "
        "Other parameters will use dataset median values."
    )

    col1, col2 = st.columns(2)

    with col1:

        soc = st.slider(
            "Battery Charge Level (SoC %)",
            min_value=0,
            max_value=100,
            value=80
        )

    with col2:

        temperature = st.number_input(
            "Battery Temperature (°C)",
            min_value=-20.0,
            max_value=100.0,
            value=30.0
        )

    input_values["SoC"] = soc

    input_values["Battery_Temperature"] = temperature

    st.success("Basic inputs collected successfully!")

    st.warning(
        "Other parameters are estimated using dataset "
        "median values. Predictions may be less accurate."
    )


# ==================================================
# 9. ADVANCED MODE
# ==================================================

elif mode == "Advanced Mode":

    st.header("⚙️ Advanced Battery Parameters")

    st.info(
        "Enter technical parameters for detailed battery analysis."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🔋 Battery Parameters")

        input_values["SoC"] = st.slider(
            "State of Charge (%)",
            0, 100, 80
        )

        input_values["Battery_Voltage"] = st.number_input(
            "Battery Voltage (V)",
            value=350.0
        )

        input_values["Battery_Current"] = st.number_input(
            "Battery Current (A)",
            value=20.0
        )

        input_values["Battery_Temperature"] = st.number_input(
            "Battery Temperature (°C)",
            value=30.0
        )

        input_values["Charge_Cycles"] = st.number_input(
            "Charge Cycles",
            min_value=0,
            value=500
        )

        st.subheader("⚡ Motor Parameters")

        input_values["Motor_Temperature"] = st.number_input(
            "Motor Temperature (°C)",
            value=40.0
        )

        input_values["Motor_Vibration"] = st.number_input(
            "Motor Vibration",
            value=0.5
        )

        input_values["Motor_Torque"] = st.number_input(
            "Motor Torque",
            value=100.0
        )

        input_values["Motor_RPM"] = st.number_input(
            "Motor RPM",
            value=2000.0
        )

        input_values["Power_Consumption"] = st.number_input(
            "Power Consumption",
            value=7.0
        )

    with col2:

        st.subheader("🚗 Vehicle Parameters")

        input_values["Brake_Pad_Wear"] = st.number_input(
            "Brake Pad Wear",
            value=20.0
        )

        input_values["Brake_Pressure"] = st.number_input(
            "Brake Pressure",
            value=30.0
        )

        input_values["Reg_Brake_Efficiency"] = st.number_input(
            "Regenerative Braking Efficiency",
            value=80.0
        )

        input_values["Tire_Pressure"] = st.number_input(
            "Tire Pressure",
            value=32.0
        )

        input_values["Tire_Temperature"] = st.number_input(
            "Tire Temperature",
            value=30.0
        )

        input_values["Suspension_Load"] = st.number_input(
            "Suspension Load",
            value=100.0
        )

        st.subheader("🌍 Environmental Parameters")

        input_values["Ambient_Temperature"] = st.number_input(
            "Ambient Temperature",
            value=25.0
        )

        input_values["Ambient_Humidity"] = st.number_input(
            "Ambient Humidity",
            value=50.0
        )

        input_values["Load_Weight"] = st.number_input(
            "Load Weight",
            value=200.0
        )

        input_values["Driving_Speed"] = st.number_input(
            "Driving Speed",
            value=50.0
        )

        input_values["Distance_Traveled"] = st.number_input(
            "Distance Travelled",
            value=100.0
        )

        input_values["Idle_Time"] = st.number_input(
            "Idle Time",
            value=5.0
        )

        input_values["Route_Roughness"] = st.number_input(
            "Route Roughness",
            value=0.5
        )


# ==================================================
# 10. AUTOMATIC MODE
# ==================================================

elif mode == "Automatic Mode":

    st.header("🔌 Automatic Battery Monitoring")

    st.info(
        "This mode is reserved for future hardware integration."
    )

    st.markdown("""
    **Planned Hardware Components**

    - ESP32 Microcontroller
    - Battery Voltage Sensor
    - Current Sensor
    - Temperature Sensor
    - Battery Management System (BMS)
    """)

    st.warning(
        "Automatic monitoring is not currently connected. "
        "Please use Basic Mode or Advanced Mode for predictions."
    )


# ==================================================
# 11. PREDICTION FUNCTION
# ==================================================

def get_prediction(model_package, input_data):

    model = model_package["model"]

    model_features = model_package["features"]

    missing = [
        f for f in model_features
        if f not in input_data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing model features: {missing}"
        )

    model_input = input_data[model_features]

    prediction = model.predict(model_input)[0]

    return float(prediction)


# ==================================================
# 12. PREDICTION BUTTON
# ==================================================

if mode != "Automatic Mode":

    if st.button(
        "🚀 Predict Battery Health",
        use_container_width=True
    ):

        try:

            input_data = pd.DataFrame([input_values])

            # SOH PREDICTION

            soh = get_prediction(
                soh_model,
                input_data
            )

            # RUL PREDICTION

            rul = get_prediction(
                rul_model,
                input_data
            )

            # FAILURE PREDICTION

            failure = get_prediction(
                failure_model,
                input_data
            )

            if not all(
                np.isfinite(v)
                for v in [soh, rul, failure]
            ):

                raise ValueError(
                    "Invalid prediction values received."
                )


            # ==================================================
            # 13. DISPLAY PREDICTION RESULTS
            # ==================================================

            st.markdown("---")

            st.header("📊 Battery Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Battery SOH",
                f"{soh:.2f}%"
            )

            col2.metric(
                "Remaining Useful Life",
                f"{rul:.2f}"
            )

            if 0 <= failure <= 1:

                failure_percent = failure * 100

                col3.metric(
                    "Failure Probability",
                    f"{failure_percent:.2f}%"
                )

            else:

                failure_percent = None

                col3.metric(
                    "Failure Model Output",
                    f"{failure:.4f}"
                )


            # ==================================================
            # 14. BATTERY HEALTH STATUS
            # ==================================================

            st.markdown("---")

            st.subheader("🔋 Battery Health Status")

            if 0 <= soh <= 100:

                if soh >= 80:

                    st.success("GOOD BATTERY HEALTH")

                elif soh >= 60:

                    st.warning("MODERATE BATTERY HEALTH")

                else:

                    st.error("POOR BATTERY HEALTH")

            else:

                st.warning(
                    "SOH prediction is outside the 0–100% range. "
                    "Please verify the model output scale."
                )


            # ==================================================
            # 15. FAILURE RISK STATUS
            # ==================================================

            st.subheader("⚠️ Battery Failure Risk")

            if failure_percent is not None:

                if failure_percent >= 70:

                    st.error("HIGH PREDICTED FAILURE RISK")

                elif failure_percent >= 40:

                    st.warning("MODERATE PREDICTED FAILURE RISK")

                else:

                    st.success("LOW PREDICTED FAILURE RISK")

            else:

                st.info(
                    "Failure output is not between 0 and 1. "
                    "Check the model training target."
                )


            # ==================================================
            # 16. SOH GRAPH
            # ==================================================

            st.markdown("---")

            st.header("📈 Battery Health Visualization")

            if 0 <= soh <= 100:

                fig1 = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=soh,
                        number={"suffix": "%"},
                        title={
                            "text": "Predicted Battery State of Health"
                        },
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "green"},
                            "steps": [
                                {
                                    "range": [0, 60],
                                    "color": "#ffcccc"
                                },
                                {
                                    "range": [60, 80],
                                    "color": "#fff0b3"
                                },
                                {
                                    "range": [80, 100],
                                    "color": "#ccffcc"
                                }
                            ]
                        }
                    )
                )

                fig1.update_layout(
                    height=400,
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig1,
                    use_container_width=True
                )

            else:

                st.warning(
                    "SOH graph is unavailable because the "
                    "prediction is outside the 0–100% range."
                )


            # ==================================================
            # 17. RUL GRAPH
            # ==================================================

            st.subheader(
                "⏳ Remaining Useful Life Visualization"
            )

            fig2 = go.Figure()

            fig2.add_trace(
                go.Bar(
                    x=["Predicted RUL"],
                    y=[rul],
                    text=[f"{rul:.2f}"],
                    textposition="outside",
                    name="RUL"
                )
            )

            fig2.update_layout(
                title="Remaining Useful Life Prediction",
                xaxis_title="Prediction",
                yaxis_title="RUL (model output units)",
                height=400,
                template="plotly_white"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )


            # ==================================================
            # 18. FAILURE PROBABILITY GRAPH
            # ==================================================

            st.subheader(
                "⚠️ Failure Probability Visualization"
            )

            if failure_percent is not None:

                fig3 = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=failure_percent,
                        number={"suffix": "%"},
                        title={
                            "text": "Predicted Failure Probability"
                        },
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "red"},
                            "steps": [
                                {
                                    "range": [0, 40],
                                    "color": "#ccffcc"
                                },
                                {
                                    "range": [40, 70],
                                    "color": "#fff0b3"
                                },
                                {
                                    "range": [70, 100],
                                    "color": "#ffcccc"
                                }
                            ]
                        }
                    )
                )

                fig3.update_layout(
                    height=400,
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig3,
                    use_container_width=True
                )

            else:

                st.warning(
                    "Failure probability graph unavailable. "
                    "Check the failure model output."
                )


            # ==================================================
            # 19. PREDICTION SUMMARY
            # ==================================================

            st.markdown("---")

            st.subheader("📋 Prediction Summary")

            results = pd.DataFrame({
                "Parameter": [
                    "State of Health (SoH)",
                    "Remaining Useful Life (RUL)",
                    "Failure Model Output"
                ],
                "Predicted Value": [
                    f"{soh:.2f}%",
                    f"{rul:.2f}",
                    f"{failure:.4f}"
                ]
            })

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )


        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )


# ==================================================
# 20. DATASET INFORMATION
# ==================================================

with st.expander("📁 View Dataset Information"):

    st.write(
        "Dataset Shape:",
        data.shape
    )

    st.subheader("First 10 Dataset Records")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.subheader("Available Dataset Columns")

    st.write(
        data.columns.tolist()
    )


# ==================================================
# 21. FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "🔋 AI-Based EV Battery Life Optimization and "
    "Health Monitoring System | Major Project"
)
