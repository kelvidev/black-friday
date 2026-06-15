import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RAW_CSV = os.path.join(DATA_DIR, "black_friday_sales.csv")

TARGETS = ["product_category", "payment_method", "age_group"]

ID_LIKE = ["id", "user_id", "customer_id", "product_id", "transaction_id", "order_id", "invoice"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

os.makedirs(MODELS_DIR, exist_ok=True)


def model_path(target):
    return os.path.join(MODELS_DIR, "model_{}.pkl".format(target))


def scaler_path(target):
    return os.path.join(MODELS_DIR, "scaler_{}.pkl".format(target))


def encoder_path(target):
    return os.path.join(MODELS_DIR, "encoder_{}.pkl".format(target))


def label_encoder_path(target):
    return os.path.join(MODELS_DIR, "label_{}.pkl".format(target))


def meta_path(target):
    return os.path.join(MODELS_DIR, "meta_{}.pkl".format(target))
