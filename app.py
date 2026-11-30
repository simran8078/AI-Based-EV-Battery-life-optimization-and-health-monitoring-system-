import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="EV Battery AI Monitoring",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 AI-Based EV Battery Life Optimization")

st.subheader(
    "Battery Health Monitoring and Prediction Using Machine Learning"
)

st.markdown("""
An intelligent system to monitor EV battery performance,
predict battery health, estimate remaining useful life
and identify potential failure risks.
""")

# =====================================
# DATASET
# =====================================

DATA_PATH = "data/EV_Predictive_Maintenance_Dataset_15min.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Check your data folder.")
    st.stop()

data = load_data()

# =====================================
# LOAD MODELS
# =====================================

@st.cache_resource
def load_models():

    soh = joblib.load("models/soh_model.pkl")
    rul = joblib.load("models/rul_model.pkl")
    failure = joblib.load("models/failure_model.pkl")

    return soh, rul, failure


try:
    soh_model, rul_model, failure_model = load_models()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================
# FEATURE CONFIGURATION
# =====================================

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
    f for f in features if f not in data.columns
]

if missing_features:
    st.error(f"Dataset missing features: {missing_features}")
    st.stop()


default_values = (
    data[features]
    .apply(pd.to_numeric, errors="coerce")
    .median()
    .fillna(0)
    .to_dict()
)


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("⚙️ Battery Configuration")

mode = st.sidebar.radio(
    "Choose Input Mode",
    [
        "Basic Mode",
        "Advanced Mode",
        "Automatic Mode"
    ]
)

input_values = default_values.copy()


# =====================================
# BASIC MODE
# =====================================

if mode == "Basic Mode":

    st.header("👤 Basic Battery Information")

    st.info(
        "Enter the battery information you know. "
        "Other parameters will use dataset median values."
    )

    col1, col2 = st.columns(2)

    with col1:
        soc = st.slider(
            "Battery Charge Level (SoC %)",
            0, 100, 80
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
        "Other parameters use dataset median values. "
        "Predictions may be less accurate."
    )


# =====================================
# ADVANCED MODE
# =====================================

elif mode == "Advanced Mode":

    st.header("⚙️ Advanced Battery Parameters")

    st.info("Enter technical parameters for detailed analysis.")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Battery Parameters")

        input_values["SoC"] = st.slider(
            "State of Charge (%)", 0, 100, 80
        )

        input_values["Battery_Voltage"] = st.number_input(
            "Battery Voltage (V)", value=350.0
        )

        input_values["Battery_Current"] = st.number_input(
            "Battery Current (A)", value=20.0
        )

        input_values["Battery_Temperature"] = st.number_input(
            "Battery Temperature (°C)", value=30.0
        )

        input_values["Charge_Cycles"] = st.number_input(
            "Charge Cycles", min_value=0, value=500
        )

        st.subheader("Motor Parameters")

        input_values["Motor_Temperature"] = st.number_input(
            "Motor Temperature (°C)", value=40.0
        )

        input_values["Motor_Vibration"] = st.number_input(
            "Motor Vibration", value=0.5
        )

        input_values["Motor_Torque"] = st.number_input(
            "Motor Torque", value=100.0
        )

        input_values["Motor_RPM"] = st.number_input(
            "Motor RPM", value=2000.0
        )

        input_values["Power_Consumption"] = st.number_input(
            "Power Consumption", value=7.0
        )

    with col2:

        st.subheader("Vehicle Parameters")

        input_values["Brake_Pad_Wear"] = st.number_input(
            "Brake Pad Wear", value=20.0
        )

        input_values["Brake_Pressure"] = st.number_input(
            "Brake Pressure", value=30.0
        )

        input_values["Reg_Brake_Efficiency"] = st.number_input(
            "Regenerative Braking Efficiency", value=80.0
        )

        input_values["Tire_Pressure"] = st.number_input(
            "Tire Pressure", value=32.0
        )

        input_values["Tire_Temperature"] = st.number_input(
            "Tire Temperature", value=30.0
        )

        input_values["Suspension_Load"] = st.number_input(
            "Suspension Load", value=100.0
        )

        st.subheader("Environmental Parameters")

        input_values["Ambient_Temperature"] = st.number_input(
            "Ambient Temperature", value=25.0
        )

        input_values["Ambient_Humidity"] = st.number_input(
            "Ambient Humidity", value=50.0
        )

        input_values["Load_Weight"] = st.number_input(
            "Load Weight", value=200.0
        )

        input_values["Driving_Speed"] = st.number_input(
            "Driving Speed", value=50.0
        )

        input_values["Distance_Traveled"] = st.number_input(
            "Distance Travelled", value=100.0
        )

        input_values["Idle_Time"] = st.number_input(
            "Idle Time", value=5.0
        )

        input_values["Route_Roughness"] = st.number_input(
            "Route Roughness", value=0.5
        )


# =====================================
# AUTOMATIC MODE
# =====================================

elif mode == "Automatic Mode":

    st.header("🔌 Automatic Battery Monitoring")

    st.info(
        "This mode is reserved for future hardware integration."
    )

    st.markdown("""
    Planned hardware integration:

    - ESP32 Microcontroller
    - Battery Voltage Sensor
    - Current Sensor
    - Temperature Sensor
    - Battery Management System (BMS)

    Real-time battery readings will be collected
    automatically after hardware integration.
    """)

    st.warning(
        "Automatic monitoring is not yet connected. "
        "Please use Basic Mode or Advanced Mode."
    )


# =====================================
# PREDICTION
# =====================================

if mode != "Automatic Mode":

    if st.button(
        "🚀 Predict Battery Health",
        use_container_width=True
    ):

        try:

            input_data = pd.DataFrame([input_values])

            # =================================
            # SOH PREDICTION
            # =================================

            soh_features = soh_model["features"]

            soh = soh_model["model"].predict(
                input_data[soh_features]
            )[0]

            # =================================
            # RUL PREDICTION
            # =================================

            rul_features = rul_model["features"]

            rul = rul_model["model"].predict(
                input_data[rul_features]
            )[0]

            # =================================
            # FAILURE PREDICTION
            # =================================

            failure_features = failure_model["features"]

            failure = failure_model["model"].predict(
                input_data[failure_features]
            )[0]

            soh = float(soh)
            rul = float(rul)
            failure = float(failure)

            # =================================
            # DISPLAY RESULTS
            # =================================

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

                failure_percent = failure

                col3.metric(
                    "Failure Model Output",
                    f"{failure:.2f}"
                )

            # =================================
            # BATTERY HEALTH STATUS
            # =================================

            st.subheader("🔋 Battery Health Status")

            if soh >= 80:
                st.success("GOOD BATTERY HEALTH")

            elif soh >= 60:
                st.warning("MODERATE BATTERY HEALTH")

            else:
                st.error("POOR BATTERY HEALTH")

            # =================================
            # FAILURE STATUS
            # =================================

            st.subheader("⚠️ Battery Failure Risk")

            if 0 <= failure <= 1:

                if failure_percent >= 70:
                    st.error("High predicted failure risk!")

                elif failure_percent >= 40:
                    st.warning("Moderate predicted failure risk.")

                else:
                    st.success("Low predicted failure risk.")

            else:

                st.info(
                    "Failure output is outside the 0–1 "
                    "probability range. Verify the model."
                )

            # =================================
            # BATTERY HEALTH GRAPH
            # =================================

            st.header("📈 Battery Health Visualization")

            if np.isfinite(soh):

                fig = go.Figure()

                fig.add_trace(
                    go.Bar(
                        x=["Battery Health"],
                        y=[soh],
                        text=[f"{soh:.2f}%"],
                        textposition="outside",
                        name="Predicted SOH"
                    )
                )

                fig.update_layout(
                    title="Predicted Battery State of Health",
                    xaxis_title="Battery",
                    yaxis_title="SOH (%)",
                    yaxis=dict(range=[0, 100]),
                    height=450,
                    template="plotly_white",
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.warning("Invalid SOH prediction.")

            # =================================
            # RUL GRAPH
            # =================================

            if np.isfinite(rul):

                rul_fig = go.Figure()

                rul_fig.add_trace(
                    go.Bar(
                        x=["Remaining Useful Life"],
                        y=[rul],
                        text=[f"{rul:.2f}"],
                        textposition="outside",
                        name="Predicted RUL"
                    )
                )

                rul_fig.update_layout(
                    title="Remaining Useful Life Prediction",
                    xaxis_title="Parameter",
                    yaxis_title="RUL",
                    height=400,
                    template="plotly_white",
                    showlegend=False
                )

                st.plotly_chart(
                    rul_fig,
                    use_container_width=True
                )

            # =================================
            # PREDICTION COMPLETE
            # =================================

            st.success(
                "Battery health prediction completed successfully!"
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# =====================================
# DATASET INFORMATION
# =====================================

with st.expander("📁 View Dataset Information"):

    st.write("Dataset Shape:", data.shape)

    st.dataframe(data.head(10))

    st.write("Available Columns:")

    st.write(data.columns.tolist())


# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.caption(
    "AI-Based EV Battery Life Optimization and "
    "Health Monitoring System | Major Project"
)
