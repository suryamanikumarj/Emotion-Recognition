"""The three Keras models: 1D-CNN, stacked LSTM and CNN-LSTM hybrid."""
from tensorflow.keras.layers import (LSTM, Conv1D, Dense, Dropout, Flatten, Input,
                                     MaxPooling1D, Reshape)
from tensorflow.keras.models import Sequential


def create_cnn_model(input_shape, num_classes):
    """Three Conv1D blocks (64-128-256 filters) followed by a dense classifier."""
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(64, 3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        Conv1D(128, 3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        Conv1D(256, 3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def create_lstm_model(input_shape, num_classes):
    """Four stacked LSTM layers (128-256-256-256 units) followed by a dense classifier."""
    model = Sequential([
        Input(shape=input_shape),
        LSTM(128, activation="tanh", return_sequences=True),
        Dropout(0.3),
        LSTM(256, activation="tanh", return_sequences=True),
        Dropout(0.3),
        LSTM(256, activation="tanh", return_sequences=True),
        Dropout(0.3),
        LSTM(256, activation="tanh"),
        Dropout(0.3),
        Flatten(),
        Dense(512, activation="relu"),
        Dropout(0.5),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def create_hybrid_model(input_shape, num_classes):
    """Two Conv1D blocks extract local patterns, an LSTM layer models them, dense layers classify."""
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(64, 3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        Conv1D(128, 3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        Flatten(),
        Reshape((1, -1)),
        LSTM(64, activation="relu"),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
