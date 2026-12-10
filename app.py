
# =====================================================
# 1. IMPORT LIBRARIES - ALWAYS KEEP THESE AT THE TOP
# =====================================================

import json
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.neural_network import MLPClassifier

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input


# =====================================================
# 2. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Coffee AI - Quality Grading",
    page_icon="☕",
    layout="wide"
)


# =====================================================
# 3. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

MODELS_DIR = BASE_DIR / "models"
HISTORY_DIR = BASE_DIR / "model_histories"

GRAPHS_DIR = BASE_DIR / "graphs"

CLASSES = ["Dark", "Green", "Light", "Medium"]

IMAGE_SIZE = (128, 128)

MODEL_PATHS = {
    "Custom CNN": MODELS_DIR / "coffee_bean_cnn.keras",
    "MLP": MODELS_DIR / "coffee_bean_mlp.keras",
    "ResNet50": MODELS_DIR / "coffee_bean_resnet50.keras",
    "EfficientNetB0": MODELS_DIR / "coffee_bean_efficientnetb0.keras",
    "ConvNeXt-Tiny": MODELS_DIR / "coffee_bean_convnext_tiny.keras"
}

HISTORY_PATHS = {
    "Custom CNN": HISTORY_DIR / "cnn_history.json",
    "MLP": HISTORY_DIR / "mlp_history.json",
    "ResNet50": HISTORY_DIR / "resnet50_history.json",
    "EfficientNetB0": HISTORY_DIR / "efficientnetb0_history.json",
    "ConvNeXt-Tiny": HISTORY_DIR / "convnext_tiny_history.json"
}


# =====================================================
# 4. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"


def navigate(page):
    st.session_state.page = page


# =====================================================
# 5. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1020;
    color: #f8fafc;
}

section[data-testid="stSidebar"] {
    background-color: #111a2d;
}

.sidebar-brand {
    font-size: 24px;
    font-weight: bold;
    color: #ffffff;
}

.sidebar-heading {
    color: #a78bfa;
    font-weight: bold;
    font-size: 12px;
    margin-top: 20px;
}

.hero-card {
    background: linear-gradient(110deg, #29254b, #192f49);
    padding: 30px;
    border-radius: 15px;
    min-height: 220px;
}

.module-card {
    background: #171e32;
    padding: 18px;
    border: 1px solid #303c55;
    border-radius: 12px;
    min-height: 110px;
    margin-bottom: 5px;
}

.module-card h4 {
    color: #ffffff !important;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 20px;
}

.stButton > button {
    background-color: #6d4aff !important;
    color: #ffffff !important;
    border: 1px solid #8065ff !important;
    border-radius: 8px !important;
    min-height: 42px !important;
    font-weight: 600 !important;
}

.stButton > button p,
.stButton > button span {
    color: #ffffff !important;
}

.stButton > button:hover {
    background-color: #5135c9 !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #c4b5fd !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #ffffff !important;
}

h1, h2, h3, h4, h5, h6 {
    color: #ffffff !important;
}

[data-testid="stExpander"] {
    border: 1px solid #303c55;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. DATASET FUNCTIONS
# =====================================================

def image_files(folder):

    folder = Path(folder)

    if not folder.exists():
        return []

    return sorted([
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]
    ])


def count_images(folder):

    return {
        category: len(image_files(folder / category))
        for category in CLASSES
    }


train_counts = count_images(TRAIN_DIR)
test_counts = count_images(TEST_DIR)

total_train = sum(train_counts.values())
total_test = sum(test_counts.values())


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

def menu_item(name, icon):

    if st.button(
        f"{icon} {name}",
        key=f"nav_{name}",
        use_container_width=True
    ):

        navigate(name)
        st.rerun()


with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">☕ COFFEE AI</div>',
        unsafe_allow_html=True
    )

    st.caption("QUALITY GRADING WORKSPACE")

    st.divider()

    menu_item("Home", "🏠")

    st.markdown(
        '<div class="sidebar-heading">PERCEPTRON</div>',
        unsafe_allow_html=True
    )

    menu_item("AND Gate", "🔢")
    menu_item("OR Gate", "🔢")

    st.markdown(
        '<div class="sidebar-heading">MLP</div>',
        unsafe_allow_html=True
    )

    menu_item("XOR Gate", "🧠")

    st.markdown(
        '<div class="sidebar-heading">DATASET</div>',
        unsafe_allow_html=True
    )

    menu_item("Coffee Bean Categories", "☕")
    menu_item("Load Dataset", "📁")
    menu_item("Exploratory Analysis", "📊")

    st.markdown(
        '<div class="sidebar-heading">MODELS</div>',
        unsafe_allow_html=True
    )

    for model_name in MODEL_PATHS:
        menu_item(model_name, "🧠")

    menu_item("Model Comparison", "📈")

    # MODEL STATUS

    st.divider()

    st.markdown("### MODEL STATUS")

    for name, path in MODEL_PATHS.items():

        with st.container(border=True):

            col1, col2 = st.columns([1.3, 1])

            with col1:
                st.markdown(f"**{name}**")

            with col2:

                if path.is_file():
                    st.markdown(":green[● Available]")
                else:
                    st.markdown(":red[● Missing]")


# =====================================================
# 8. AND AND OR GATE
# =====================================================

def train_gate(gate):

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=np.float32)

    if gate == "AND":
        y = np.array([0, 0, 0, 1])
    else:
        y = np.array([0, 1, 1, 1])

    weights = np.zeros(2)
    bias = 0.0

    for epoch in range(20):

        errors = 0

        for inputs, target in zip(X, y):

            output = np.dot(inputs, weights) + bias

            prediction = 1 if output >= 0 else 0

            error = target - prediction

            if error != 0:

                weights += 0.1 * error * inputs
                bias += 0.1 * error

                errors += 1

        if errors == 0:
            break

    predictions = (
        np.dot(X, weights) + bias >= 0
    ).astype(int)

    accuracy = np.mean(predictions == y) * 100

    return X, y, weights, bias, predictions, accuracy


def show_gate(gate):

    st.title(f"{gate} Gate Using Perceptron")

    X, y, weights, bias, predictions, accuracy = train_gate(gate)

    c1, c2, c3 = st.columns(3)

    c1.metric("Weight 1", f"{weights[0]:.2f}")
    c2.metric("Weight 2", f"{weights[1]:.2f}")
    c3.metric("Bias", f"{bias:.2f}")

    st.metric("Accuracy", f"{accuracy:.2f}%")

    st.divider()

    st.subheader(f"{gate} Truth Table")

    df = pd.DataFrame({
        "Input X1": X[:, 0].astype(int),
        "Input X2": X[:, 1].astype(int),
        "Expected Output": y,
        "Predicted Output": predictions
    })

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Try the Gate")

    col1, col2 = st.columns(2)

    x1 = col1.selectbox(
        "Input X1",
        [0, 1],
        key=f"{gate}_x1"
    )

    x2 = col2.selectbox(
        "Input X2",
        [0, 1],
        key=f"{gate}_x2"
    )

    output = int(
        x1 * weights[0] + x2 * weights[1] + bias >= 0
    )

    st.success(f"{gate}({x1}, {x2}) = {output}")


# =====================================================
# 9. XOR GATE USING MLP
# =====================================================

@st.cache_resource
def train_xor_model():

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=np.float32)

    y = np.array([0, 1, 1, 0])

    model = MLPClassifier(
        hidden_layer_sizes=(4,),
        activation="tanh",
        solver="lbfgs",
        max_iter=2000,
        random_state=42
    )

    model.fit(X, y)

    return model, X, y


def show_xor_gate():

    st.title("XOR Gate Using Multilayer Perceptron")

    st.write(
        "An XOR gate produces 1 when the inputs are different "
        "and 0 when the inputs are the same."
    )

    # CUSTOM DARK PURPLE INFORMATION BOX

    st.markdown("""
    <div style="
        background-color: #252344;
        border: 1px solid #8065ff;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 15px 0 25px 0;
        color: #ffffff;
        font-size: 16px;
        font-weight: 500;
    ">
        <b style="color: #c4b5fd;">MLP Explanation:</b>
        <span style="color: #ffffff;">
            A single-layer perceptron cannot learn XOR because
            XOR is not linearly separable. An MLP uses a hidden layer.
        </span>
    </div>
    """, unsafe_allow_html=True)

    model, X, y = train_xor_model()

    predictions = model.predict(X)

    st.subheader("XOR Truth Table")

    truth_table = pd.DataFrame({
        "Input A": X[:, 0].astype(int),
        "Input B": X[:, 1].astype(int),
        "Expected Output": y,
        "Predicted Output": predictions
    })

    st.dataframe(
        truth_table,
        hide_index=True,
        use_container_width=True
    )

    accuracy = np.mean(predictions == y) * 100

    st.metric("MLP XOR Accuracy", f"{accuracy:.2f}%")

    st.subheader("Try XOR Gate")

    col1, col2 = st.columns(2)

    with col1:
        input_a = st.selectbox(
            "Input A",
            [0, 1],
            key="xor_input_a"
        )

    with col2:
        input_b = st.selectbox(
            "Input B",
            [0, 1],
            key="xor_input_b"
        )

    result = int(
        model.predict(
            np.array([[input_a, input_b]], dtype=np.float32)
        )[0]
    )

    st.success(f"XOR({input_a}, {input_b}) = {result}")

    st.subheader("MLP Architecture")

    st.markdown("""
    <div class="hero-card">
        <h3>2 Input Neurons → 4 Hidden Neurons → 1 Output Neuron</h3>
        <p>Input Layer: A and B</p>
        <p>Hidden Layer: Learns nonlinear relationships</p>
        <p>Output Layer: Predicts XOR result (0 or 1)</p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 10. LOAD DEEP LEARNING MODELS
# =====================================================

@st.cache_resource
def get_model(model_path):

    return load_model(model_path)


# =====================================================
# 11. IMAGE PREPROCESSING
# =====================================================

def prepare_image(image, model_name):

    image = image.convert("RGB").resize(IMAGE_SIZE)

    array = img_to_array(image).astype("float32")

    batch = np.expand_dims(array, axis=0)

    if model_name == "ResNet50":

        batch = preprocess_input(batch.copy())

    elif model_name in [
        "MLP",
        "EfficientNetB0",
        "ConvNeXt-Tiny"
    ]:

        # These models were trained with 0-255 input.
        # MLP has an internal Rescaling layer.

        pass

    else:

        # Custom CNN uses normalized 0-1 input.

        batch = batch / 255.0

    return batch


# =====================================================
# 12. MODEL CLASSIFICATION
# =====================================================

def show_classifier(model_name):

    st.title(f"{model_name} Coffee Bean Classifier")

    model_path = MODEL_PATHS[model_name]

    if not model_path.is_file():

        st.error(f"Model not found: {model_path}")
        return

    uploaded = st.file_uploader(
        "Upload Coffee Bean Image",
        type=["jpg", "jpeg", "png", "bmp"],
        key=f"upload_{model_name}"
    )

    if uploaded is None:

        st.info("Upload a coffee bean image to predict its category.")
        return

    try:

        image = Image.open(uploaded).convert("RGB")

        model = get_model(str(model_path))

        batch = prepare_image(image, model_name)

        input_shape = model.input_shape

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        if len(input_shape) == 2:
            batch = batch.reshape((1, -1))

        probabilities = model.predict(
            batch,
            verbose=0
        )[0]

        if len(probabilities) != len(CLASSES):

            st.error("Expected four output classes.")
            return

        index = int(np.argmax(probabilities))

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Category: {CLASSES[index]}"
            )

            st.metric(
                "Confidence",
                f"{probabilities[index] * 100:.2f}%"
            )

        st.subheader("Class Probabilities")

        for label, value in zip(CLASSES, probabilities):

            st.write(f"{label}: {value * 100:.2f}%")

            st.progress(
                float(np.clip(value, 0, 1))
            )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# =====================================================
# 13. TRAINING HISTORY
# =====================================================

def load_history(model_name):

    history_path = HISTORY_PATHS[model_name]

    if not history_path.is_file():
        return None

    try:

        with open(
            history_path,
            "r",
            encoding="utf-8"
        ) as file:

            history = json.load(file)

        if not isinstance(history, dict):
            return None

        return history

    except (OSError, json.JSONDecodeError):

        return None


# =====================================================
# 14. INDIVIDUAL MODEL GRAPHS
# =====================================================

def show_model_graphs(model_name):

    st.markdown(f"### {model_name}")

    history = load_history(model_name)

    if history is None:

        st.warning(
            f"No training history found for {model_name}."
        )
        return

    col1, col2 = st.columns(2)

    with col1:

        if "accuracy" in history:

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.plot(
                history["accuracy"],
                label="Training Accuracy"
            )

            if "val_accuracy" in history:

                ax.plot(
                    history["val_accuracy"],
                    label="Validation Accuracy"
                )

            ax.set_title(f"{model_name} Accuracy")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Accuracy")
            ax.legend()
            ax.grid(True)

            st.pyplot(fig)
            plt.close(fig)

    with col2:

        if "loss" in history:

            fig, ax = plt.subplots(figsize=(7, 4))

            ax.plot(
                history["loss"],
                label="Training Loss"
            )

            if "val_loss" in history:

                ax.plot(
                    history["val_loss"],
                    label="Validation Loss"
                )

            ax.set_title(f"{model_name} Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            ax.grid(True)

            st.pyplot(fig)
            plt.close(fig)


# =====================================================
# 15. PAGE HEADER
# =====================================================

st.markdown(
    '<p style="color:#a78bfa;">PROJECT MODULE / COFFEE BEAN CLASSIFIER</p>',
    unsafe_allow_html=True
)

st.title("☕ Coffee Bean Quality Grading")

st.caption(
    "Deep Learning Based Coffee Bean Classification System"
)

st.divider()


# =====================================================
# 16. HOME PAGE
# =====================================================

if st.session_state.page == "Home":

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("""
        <div class="hero-card">
            <h2>From coffee beans to quality grading</h2>
            <p>
                Explore deep learning models that classify
                four coffee bean categories.
            </p>
            <h4>DARK | GREEN | LIGHT | MEDIUM</h4>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Try Custom CNN Classifier"):

            navigate("Custom CNN")
            st.rerun()

    with right:

        samples = image_files(TRAIN_DIR / "Dark")

        if samples:

            st.image(
                Image.open(samples[0]),
                use_container_width=True
            )

        else:

            st.info("Sample image not found.")

    st.markdown("## Project Modules")

    modules = [
        "AND Gate",
        "OR Gate",
        "XOR Gate",
        "Coffee Bean Categories",
        "Load Dataset",
        "Exploratory Analysis",
        "Custom CNN",
        "MLP",
        "ResNet50",
        "EfficientNetB0",
        "ConvNeXt-Tiny",
        "Model Comparison"
    ]

    cols = st.columns(3)

    for i, module in enumerate(modules):

        with cols[i % 3]:

            st.markdown(
                f"""
                <div class="module-card">
                    <h4>{module}</h4>
                    <p>Coffee AI Project Module</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                f"Open {module}",
                key=f"home_{i}"
            ):

                navigate(module)
                st.rerun()

    st.markdown("## Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Images", total_train)
    c2.metric("Testing Images", total_test)
    c3.metric("Total Images", total_train + total_test)


# =====================================================
# 17. AND GATE PAGE
# =====================================================

elif st.session_state.page == "AND Gate":

    show_gate("AND")


# =====================================================
# 18. OR GATE PAGE
# =====================================================

elif st.session_state.page == "OR Gate":

    show_gate("OR")


# =====================================================
# 19. XOR GATE PAGE
# =====================================================

elif st.session_state.page == "XOR Gate":

    show_xor_gate()


# =====================================================
# 20. COFFEE BEAN CATEGORIES
# =====================================================

elif st.session_state.page == "Coffee Bean Categories":

    st.title("Coffee Bean Categories")

    columns = st.columns(4)

    for column, category in zip(columns, CLASSES):

        with column:

            st.markdown(f"### {category}")

            samples = image_files(TRAIN_DIR / category)

            if samples:

                st.image(
                    Image.open(samples[0]),
                    use_container_width=True
                )

            else:

                st.info("No image found.")

            st.metric(
                "Training Images",
                train_counts[category]
            )


# =====================================================
# 21. LOAD DATASET
# =====================================================

elif st.session_state.page == "Load Dataset":

    st.title("Dataset Information")

    df = pd.DataFrame({
        "Category": CLASSES,
        "Training Images": [
            train_counts[c] for c in CLASSES
        ],
        "Testing Images": [
            test_counts[c] for c in CLASSES
        ]
    })

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Images", total_train)
    c2.metric("Testing Images", total_test)
    c3.metric("Total Images", total_train + total_test)


# =====================================================
# 22. EXPLORATORY DATA ANALYSIS
# =====================================================

elif st.session_state.page == "Exploratory Analysis":

    st.title("Exploratory Data Analysis")

    df = pd.DataFrame({
        "Category": CLASSES,
        "Training Images": [
            train_counts[c] for c in CLASSES
        ],
        "Testing Images": [
            test_counts[c] for c in CLASSES
        ]
    })

    st.subheader("Training Dataset Distribution")

    st.bar_chart(
        df.set_index("Category")["Training Images"]
    )

    st.subheader("Training and Testing Distribution")

    st.bar_chart(
        df.set_index("Category")[
            ["Training Images", "Testing Images"]
        ]
    )

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )


# =====================================================
# 23. INDIVIDUAL MODEL PAGES
# =====================================================

elif st.session_state.page in MODEL_PATHS:

    show_classifier(st.session_state.page)


# =====================================================
# 24. MODEL COMPARISON
# =====================================================

elif st.session_state.page == "Model Comparison":

    st.title("📊 Model Comparison Dashboard")

    st.write(
        "Training and validation performance of all five models."
    )

    st.divider()

    # INDIVIDUAL MODEL GRAPHS

    for model_name in MODEL_PATHS:

        with st.expander(
            f"{model_name} - Accuracy and Loss",
            expanded=True
        ):

            if MODEL_PATHS[model_name].is_file():

                show_model_graphs(model_name)

            else:

                st.warning(
                    f"{model_name} model file is missing."
                )

    # OVERALL VALIDATION ACCURACY

    st.divider()

    st.subheader("Overall Validation Accuracy Comparison")

    accuracy_data = {}

    for model_name in MODEL_PATHS:

        history = load_history(model_name)

        if history and "val_accuracy" in history:

            accuracy_data[model_name] = history["val_accuracy"]

    if accuracy_data:

        accuracy_df = pd.DataFrame({
            name: pd.Series(values, dtype="float64")
            for name, values in accuracy_data.items()
        })

        accuracy_df.index = range(
            1,
            len(accuracy_df) + 1
        )

        accuracy_df.index.name = "Epoch"

        st.line_chart(accuracy_df)

    else:

        st.info(
            "Validation accuracy histories are not available."
        )

    # OVERALL VALIDATION LOSS

    st.subheader("Overall Validation Loss Comparison")

    loss_data = {}

    for model_name in MODEL_PATHS:

        history = load_history(model_name)

        if history and "val_loss" in history:

            loss_data[model_name] = history["val_loss"]

    if loss_data:

        loss_df = pd.DataFrame({
            name: pd.Series(values, dtype="float64")
            for name, values in loss_data.items()
        })

        loss_df.index = range(
            1,
            len(loss_df) + 1
        )

        loss_df.index.name = "Epoch"

        st.line_chart(loss_df)

    else:

        st.info(
            "Validation loss histories are not available."
        )


# =====================================================
# 25. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
    ☕ COFFEE AI |
    Coffee Bean Quality Grading |
    Deep Learning Project
</div>
""", unsafe_allow_html=True)
