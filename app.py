import json
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array

# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Coffee AI - Quality Grading",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = BASE_DIR / "model_metrics.json"

CLASSES = ["Dark", "Green", "Light", "Medium"]
IMAGE_SIZE = (128, 128)

MODEL_PATHS = {
    "Custom CNN": MODELS_DIR / "coffee_bean_cnn.keras",
    "MLP": MODELS_DIR / "coffee_bean_mlp.keras",
}

if "page" not in st.session_state:
    st.session_state.page = "Home"


# =========================================================
# 2. PERCEPTRON FUNCTIONS
# =========================================================

def train_gate_perceptron(gate_name, learning_rate=0.1, max_epochs=20):

    inputs = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=np.float32)

    if gate_name == "AND":
        targets = np.array([0, 0, 0, 1])
    else:
        targets = np.array([0, 1, 1, 1])

    weights = np.zeros(2, dtype=np.float32)
    bias = 0.0

    for epoch in range(max_epochs):

        errors = 0

        for sample, target in zip(inputs, targets):

            net_input = np.dot(sample, weights) + bias
            prediction = 1 if net_input >= 0 else 0

            error = target - prediction

            if error != 0:
                weights += learning_rate * error * sample
                bias += learning_rate * error
                errors += 1

        if errors == 0:
            break

    predictions = ((inputs @ weights + bias) >= 0).astype(int)
    accuracy = np.mean(predictions == targets) * 100

    return inputs, targets, weights, bias, predictions, accuracy, epoch + 1


def show_perceptron_gate(gate_name):

    st.subheader(f"{gate_name} Gate Using Perceptron")

    st.write(
        f"Train a single-layer perceptron to learn the {gate_name} logic gate."
    )

    inputs, targets, weights, bias, predictions, accuracy, epochs = (
        train_gate_perceptron(gate_name)
    )

    st.markdown("### Perceptron Parameters")

    c1, c2, c3 = st.columns(3)
    c1.metric("Weight 1", f"{weights[0]:.2f}")
    c2.metric("Weight 2", f"{weights[1]:.2f}")
    c3.metric("Bias", f"{bias:.2f}")

    c1, c2 = st.columns(2)
    c1.metric("Training Accuracy", f"{accuracy:.0f}%")
    c2.metric("Training Epochs", epochs)

    st.markdown("### Truth Table")

    df = pd.DataFrame({
        "Input X1": inputs[:, 0].astype(int),
        "Input X2": inputs[:, 1].astype(int),
        "Expected Output": targets,
        "Predicted Output": predictions,
    })

    st.dataframe(df, hide_index=True, use_container_width=True)

    st.markdown("### Try Your Own Inputs")

    c1, c2 = st.columns(2)

    with c1:
        x1 = st.selectbox(
            "Select Input X1",
            [0, 1],
            key=f"{gate_name}_x1"
        )

    with c2:
        x2 = st.selectbox(
            "Select Input X2",
            [0, 1],
            key=f"{gate_name}_x2"
        )

    net_input = x1 * weights[0] + x2 * weights[1] + bias
    output = 1 if net_input >= 0 else 0

    c1, c2 = st.columns(2)
    c1.metric("Net Input", f"{net_input:.2f}")
    c2.metric("Perceptron Output", output)

    st.success(f"{gate_name}({x1}, {x2}) = {output}")

    st.markdown("### Decision Boundary")

    if abs(float(weights[1])) > 1e-8:

        x_values = np.linspace(-0.2, 1.2, 100)
        y_values = (
            -float(weights[0]) * x_values - bias
        ) / float(weights[1])

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.plot(
            x_values,
            y_values,
            label="Decision Boundary"
        )

        for point, target in zip(inputs, targets):
            ax.scatter(
                point[0],
                point[1],
                s=100,
                label=f"Output {target}"
            )

        ax.set_xlabel("Input X1")
        ax.set_ylabel("Input X2")
        ax.set_title(f"{gate_name} Gate Decision Boundary")
        ax.grid(True)
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "AND and OR are linearly separable and can be learned "
        "using a single-layer perceptron."
    )


# =========================================================
# 3. DATASET FUNCTIONS
# =========================================================

def image_files(folder):

    folder = Path(folder)

    if not folder.is_dir():
        return []

    return sorted([
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ])


def count_images(folder):

    return {
        category: len(image_files(Path(folder) / category))
        for category in CLASSES
    }


train_counts = count_images(TRAIN_DIR)
test_counts = count_images(TEST_DIR)

total_train = sum(train_counts.values())
total_test = sum(test_counts.values())


def sample_image():

    for category in CLASSES:

        files = image_files(TRAIN_DIR / category)

        if files:
            return files[0]

    return None


# =========================================================
# 4. MODEL FUNCTIONS
# =========================================================

def model_exists(model_name):

    return MODEL_PATHS[model_name].is_file()


@st.cache_resource
def get_model(model_path):

    path = Path(model_path)

    if not path.is_file():
        return None

    return load_model(path)


def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    array = img_to_array(image).astype("float32")
    array = array / 255.0

    return np.expand_dims(array, axis=0)


def show_classifier(model_name):

    st.subheader(f"{model_name} Coffee Bean Classifier")

    model_path = MODEL_PATHS[model_name]

    if not model_path.is_file():

        st.warning(
            f"Model file not found: {model_path}"
        )

        return

    uploaded = st.file_uploader(
        "Upload Coffee Bean Image",
        type=["jpg", "jpeg", "png", "bmp"],
        key=f"upload_{model_name}",
    )

    if uploaded is None:
        return

    try:

        image = Image.open(uploaded).convert("RGB")

        model = get_model(str(model_path))

        if model is None:
            st.error("Model could not be loaded.")
            return

        batch = prepare_image(image)

        probabilities = np.asarray(
            model.predict(batch, verbose=0)
        )[0]

        if len(probabilities) != len(CLASSES):

            st.error(
                "Model output does not match the four coffee bean classes."
            )

            return

        best_index = int(np.argmax(probabilities))
        best_class = CLASSES[best_index]
        confidence = float(probabilities[best_index]) * 100

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("### Uploaded Image")
            st.image(image, use_container_width=True)

        with c2:

            st.markdown("### Prediction Result")

            st.success(
                f"Predicted Category: {best_class}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.markdown("### Class Probabilities")

            for label, value in zip(CLASSES, probabilities):

                st.write(
                    f"{label}: {float(value) * 100:.2f}%"
                )

                st.progress(
                    float(np.clip(value, 0, 1))
                )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# =========================================================
# 5. MODEL METRICS
# =========================================================

def read_metrics():

    if not METRICS_PATH.is_file():
        return {}

    try:

        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):

        return {}


def get_metric(record, names):

    for name in names:

        if name in record and record[name] is not None:
            return record[name]

    return None


# =========================================================
# 6. DASHBOARD CSS
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #0b1020;
        color: #f8fafc;
    }

    header[data-testid="stHeader"] {
        background: #0b1020;
    }

    section[data-testid="stSidebar"] {
        background: #111a2d;
        border-right: 1px solid #344057;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #dce4f3;
    }

    .sidebar-brand {
        font-size: 23px;
        font-weight: 800;
        color: white;
        padding-top: 10px;
    }

    .sidebar-subtitle {
        color: #94a3b8;
        font-size: 12px;
        margin-top: 10px;
        letter-spacing: 1px;
    }

    .sidebar-heading {
        color: #a78bfa;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1.8px;
        margin-top: 22px;
        margin-bottom: 8px;
    }

    section[data-testid="stSidebar"] .stButton button {
        width: 100%;
        text-align: left;
        background: transparent;
        color: #dce4f3;
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 9px 12px;
    }

    section[data-testid="stSidebar"] .stButton button:hover {
        background: #252b48;
        border-color: #7659dc;
        color: white;
    }

    .stApp div[data-testid="stButton"] > button {
        background: #252b48;
        color: #f8fafc;
        border: 1px solid #465575;
        border-radius: 8px;
    }

    .stApp div[data-testid="stButton"] > button:hover {
        background: #34305f;
        border-color: #8b5cf6;
    }

    .hero-card {
        background: linear-gradient(110deg, #29254b, #192f49);
        border: 1px solid #3a4265;
        border-radius: 14px;
        padding: 30px 25px;
        min-height: 240px;
    }

    .hero-card h2 {
        color: white;
        font-size: 25px;
    }

    .hero-card p {
        color: #c4cee0;
        font-size: 14px;
        line-height: 1.8;
    }

    .module-card {
        background: #171e32;
        border: 1px solid #303c55;
        border-radius: 12px;
        padding: 18px;
        min-height: 125px;
        margin-bottom: 12px;
    }

    .module-card .small {
        color: #a78bfa;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .module-card h4 {
        color: white;
        font-size: 16px;
    }

    .module-card p {
        color: #aab5c9;
        font-size: 12px;
    }

    .section-title {
        color: white;
        font-size: 23px;
        font-weight: 750;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .top-label {
        color: #a78bfa;
        letter-spacing: 2px;
        font-size: 12px;
        font-weight: 800;
    }

    div[data-testid="stMetric"] {
        background: #171e32;
        border: 1px solid #303c55;
        border-radius: 10px;
        padding: 15px;
    }

    div[data-testid="stMetricValue"] {
        color: #a78bfa;
    }

    .footer {
        text-align: center;
        color: #8591a8;
        padding: 20px;
        font-size: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================

def navigate(page):

    st.session_state.page = page


with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">☕ COFFEE AI</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-subtitle">QUALITY GRADING WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    def menu_item(label, icon):

        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
        ):

            navigate(label)
            st.rerun()

    menu_item("Home", "🏠")

    st.markdown(
        '<div class="sidebar-heading">PERCEPTRON</div>',
        unsafe_allow_html=True,
    )

    menu_item("AND Gate", "🔢")
    menu_item("OR Gate", "🔢")

    st.markdown(
        '<div class="sidebar-heading">PERCEPTION</div>',
        unsafe_allow_html=True,
    )

    menu_item("Coffee Bean Categories", "☕")

    st.markdown(
        '<div class="sidebar-heading">MLP</div>',
        unsafe_allow_html=True,
    )

    menu_item("MLP Classifier", "🧮")

    st.markdown(
        '<div class="sidebar-heading">DATASET</div>',
        unsafe_allow_html=True,
    )

    menu_item("Load Dataset", "📁")
    menu_item("Exploratory Analysis", "📊")

    st.markdown(
        '<div class="sidebar-heading">MODELS</div>',
        unsafe_allow_html=True,
    )

    menu_item("Custom CNN", "🧠")
    menu_item("Model Comparison", "📈")

    st.divider()

    st.markdown("### MODEL STATUS")

    for model_name in MODEL_PATHS:

        if model_exists(model_name):
            st.caption(f"🟢 {model_name}: available")
        else:
            st.caption(f"⚪ {model_name}: model file missing")


# =========================================================
# 8. COMMON HEADER
# =========================================================

st.markdown(
    '<div class="top-label">PROJECT MODULE / COFFEE BEAN CLASSIFIER</div>',
    unsafe_allow_html=True,
)

st.title("☕ Coffee Bean Quality Grading")

st.caption(
    "Deep Learning Based Coffee Bean Classification System"
)

st.divider()


# =========================================================
# 9. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    left, right = st.columns([1.25, 1], gap="large")

    with left:

        st.html(
            """
            <div class="hero-card">
                <h2>From coffee beans to quality grading</h2>

                <p>
                    Explore how deep learning models classify
                    four coffee bean categories.
                </p>

                <p>
                    <b>DARK</b> &nbsp; | &nbsp;
                    <b>GREEN</b> &nbsp; | &nbsp;
                    <b>LIGHT</b> &nbsp; | &nbsp;
                    <b>MEDIUM</b>
                </p>
            </div>
            """
        )

        st.write("")

        if st.button("Try the CNN Classifier"):

            navigate("Custom CNN")
            st.rerun()

    with right:

        picture = sample_image()

        if picture:
            st.image(
                Image.open(picture),
                use_container_width=True
            )
        else:
            st.info("Coffee bean sample image not found.")

    st.markdown(
        '<div class="section-title">Project Modules</div>',
        unsafe_allow_html=True,
    )

    modules = [
        ("PERCEPTRON", "AND Gate", "Learn the AND logic gate."),
        ("PERCEPTRON", "OR Gate", "Learn the OR logic gate."),
        ("PERCEPTION", "Coffee Bean Categories", "Explore four coffee bean classes."),
        ("MLP", "MLP Classifier", "Classify an image using MLP."),
        ("DATASET", "Load Dataset", "View training and testing images."),
        ("DATASET", "Exploratory Analysis", "Explore class distribution."),
        ("MODELS", "Custom CNN", "Classify images using Custom CNN."),
        ("MODELS", "Model Comparison", "Compare model evaluation metrics."),
    ]

    cols = st.columns(3)

    for index, (group, title, description) in enumerate(modules):

        with cols[index % 3]:

            st.html(
                f"""
                <div class="module-card">
                    <div class="small">{group}</div>
                    <h4>{title}</h4>
                    <p>{description}</p>
                </div>
                """
            )

            if st.button(
                f"Open {title}",
                key=f"open_module_{index}",
                use_container_width=True,
            ):

                navigate(title)
                st.rerun()

    st.markdown("### Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Images", total_train)
    c2.metric("Testing Images", total_test)
    c3.metric("Total Images", total_train + total_test)


# =========================================================
# 10. COFFEE BEAN CATEGORIES
# =========================================================

elif st.session_state.page == "Coffee Bean Categories":

    st.subheader("Coffee Bean Categories")

    descriptions = {
        "Dark": "Dark-colored coffee bean category.",
        "Green": "Green, unroasted coffee bean category.",
        "Light": "Light-colored coffee bean category.",
        "Medium": "Medium-colored coffee bean category.",
    }

    columns = st.columns(4)

    for column, category in zip(columns, CLASSES):

        with column:

            st.markdown(f"### {category}")

            files = image_files(TRAIN_DIR / category)

            if files:
                st.image(
                    Image.open(files[0]),
                    use_container_width=True
                )
            else:
                st.info("No sample image found.")

            st.caption(descriptions[category])

            st.metric(
                "Training Images",
                train_counts[category]
            )


# =========================================================
# 11. AND GATE
# =========================================================

elif st.session_state.page == "AND Gate":

    show_perceptron_gate("AND")


# =========================================================
# 12. OR GATE
# =========================================================

elif st.session_state.page == "OR Gate":

    show_perceptron_gate("OR")


# =========================================================
# 13. MLP CLASSIFIER
# =========================================================

elif st.session_state.page == "MLP Classifier":

    st.subheader("Multi-Layer Perceptron (MLP)")

    st.write(
        "Upload a coffee bean image to classify it using "
        "the trained MLP model."
    )

    show_classifier("MLP")


# =========================================================
# 14. LOAD DATASET
# =========================================================

elif st.session_state.page == "Load Dataset":

    st.subheader("Dataset Information")

    dataset_table = pd.DataFrame({
        "Category": CLASSES,
        "Training Images": [
            train_counts[c] for c in CLASSES
        ],
        "Testing Images": [
            test_counts[c] for c in CLASSES
        ],
    })

    st.dataframe(
        dataset_table,
        hide_index=True,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Images", total_train)
    c2.metric("Testing Images", total_test)
    c3.metric("Total Images", total_train + total_test)

    st.markdown("### Dataset Folder Structure")

    st.code(
        """
dataset/
├── train/
│   ├── Dark/
│   ├── Green/
│   ├── Light/
│   └── Medium/
└── test/
    ├── Dark/
    ├── Green/
    ├── Light/
    └── Medium/
        """,
        language="text",
    )


# =========================================================
# 15. EXPLORATORY DATA ANALYSIS
# =========================================================

elif st.session_state.page == "Exploratory Analysis":

    st.subheader("Exploratory Data Analysis")

    df = pd.DataFrame({
        "Category": CLASSES,
        "Training Images": [
            train_counts[c] for c in CLASSES
        ],
        "Testing Images": [
            test_counts[c] for c in CLASSES
        ],
    })

    st.markdown("### Training Dataset Distribution")

    st.bar_chart(
        df.set_index("Category")["Training Images"]
    )

    st.markdown("### Training and Testing Distribution")

    st.bar_chart(
        df.set_index("Category")[
            ["Training Images", "Testing Images"]
        ]
    )

    st.markdown("### Dataset Summary")

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )

    st.metric("Total Training Images", total_train)


# =========================================================
# 16. CUSTOM CNN CLASSIFIER
# =========================================================

elif st.session_state.page == "Custom CNN":

    show_classifier("Custom CNN")


# =========================================================
# 17. MODEL COMPARISON
# =========================================================

elif st.session_state.page == "Model Comparison":

    st.subheader("Model Comparison")

    metrics = read_metrics()

    rows = []

    for name in MODEL_PATHS:

        record = metrics.get(name, {})

        if not isinstance(record, dict):
            record = {}

        accuracy = get_metric(
            record,
            ["test_accuracy", "test_accuracy_percent", "accuracy", "test_acc"]
        )

        loss = get_metric(
            record,
            ["test_loss", "loss"]
        )

        f1 = get_metric(
            record,
            ["macro_f1", "f1_score", "f1"]
        )

        test_images = get_metric(
            record,
            ["test_images", "total_testing_images", "total_test_images"]
        )

        if isinstance(accuracy, (int, float)):

            if 0 <= float(accuracy) <= 1:
                accuracy_text = f"{float(accuracy) * 100:.2f}%"
            else:
                accuracy_text = f"{float(accuracy):.2f}%"

        else:
            accuracy_text = "Not recorded"

        rows.append({
            "Model": name,
            "Model File": (
                "Available"
                if model_exists(name)
                else "Not trained / missing"
            ),
            "Test Accuracy": accuracy_text,
            "Test Loss": (
                f"{float(loss):.4f}"
                if isinstance(loss, (int, float))
                else "Not recorded"
            ),
            "Macro F1": (
                f"{float(f1):.4f}"
                if isinstance(f1, (int, float))
                else "Not recorded"
            ),
            "Test Images": (
                int(test_images)
                if isinstance(test_images, (int, float))
                else "Not recorded"
            ),
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Metrics are read from model_metrics.json. "
        "Values are not estimated when an evaluation result "
        "has not been recorded."
    )

    if not METRICS_PATH.is_file():

        st.info(
            "No model_metrics.json file found yet. "
            "Train and evaluate models to populate this comparison."
        )

    st.markdown("### Model Availability")

    for name in MODEL_PATHS:

        status = "🟢" if model_exists(name) else "⚪"

        st.write(f"{status} {name}")


# =========================================================
# 18. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        ☕ COFFEE AI |
        Coffee Bean Quality Grading |
        Deep Learning Project
    </div>
    """,
    unsafe_allow_html=True,
)