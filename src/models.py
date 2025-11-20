
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Dict, Optional
import yaml


def focal_loss(alpha=0.75, gamma=2.0):
    
    def focal_loss_fn(y_true, y_pred):
        
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        
        
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        
        
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        
        
        focal_weight = tf.pow(1 - p_t, gamma)
        
        
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        
        
        focal_loss = alpha_t * focal_weight * bce
        
        return tf.reduce_mean(focal_loss)
    
    return focal_loss_fn


def create_cnn_lstm_model(input_shape: tuple, config: Optional[Dict] = None) -> keras.Model:
    
    if config is None:
        config = {}
    
    
    cnn_filters = config.get('model', {}).get('cnn_filters', [32, 64, 128])
    lstm_units = config.get('model', {}).get('lstm_units', 100)
    lstm_layers = config.get('model', {}).get('lstm_layers', 2)
    dropout_rate = config.get('model', {}).get('dropout_rate', 0.3)
    dense_units = config.get('model', {}).get('dense_units', 64)
    learning_rate = config.get('training', {}).get('learning_rate', 0.001)
    
    
    inputs = layers.Input(shape=input_shape, name='input')
    
    
    x = inputs
    for i, filters in enumerate(cnn_filters):
        
        x = layers.Conv1D(
            filters=filters,
            kernel_size=3,
            padding='same',
            activation='relu',
            name=f'conv1d_{i+1}'
        )(x)
        
        
        x = layers.BatchNormalization(name=f'batch_norm_{i+1}')(x)
        
        
        x = layers.MaxPooling1D(pool_size=2, name=f'max_pool_{i+1}')(x)
        
        
        x = layers.Dropout(dropout_rate, name=f'dropout_conv_{i+1}')(x)
    
    
    for i in range(lstm_layers):
        x = layers.Bidirectional(
            layers.LSTM(
                lstm_units,
                return_sequences=(i < lstm_layers - 1),  
                name=f'lstm_{i+1}'
            ),
            name=f'bidirectional_lstm_{i+1}'
        )(x)
        
        
        if i < lstm_layers - 1:
            x = layers.Dropout(dropout_rate, name=f'dropout_lstm_{i+1}')(x)
    
    
    x = layers.Dense(dense_units, activation='relu', name='dense_1')(x)
    x = layers.Dropout(dropout_rate, name='dropout_dense')(x)
    
    
    outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='cnn_lstm_motor_failure')
    
    
    focal_alpha = config.get('training', {}).get('focal_alpha', 0.75)
    focal_gamma = config.get('training', {}).get('focal_gamma', 2.0)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=focal_loss(alpha=focal_alpha, gamma=focal_gamma),
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model


def create_simple_model(input_shape: tuple, config: Optional[Dict] = None) -> keras.Model:
    
    if config is None:
        config = {}
    
    learning_rate = config.get('training', {}).get('learning_rate', 0.001)
    
    inputs = layers.Input(shape=input_shape, name='input')
    
    
    x = layers.Flatten()(inputs)
    
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='simple_motor_failure')
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model


def load_model_from_config(config_path: str = "config.yaml", 
                           model_type: str = "cnn_lstm") -> keras.Model:
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    
    sequence_length = config.get('features', {}).get('sequence_length', 100)
    num_features = config.get('model', {}).get('input_features', 16)
    input_shape = (sequence_length, num_features)
    
    
    if model_type == "cnn_lstm":
        model = create_cnn_lstm_model(input_shape, config)
    elif model_type == "simple":
        model = create_simple_model(input_shape, config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


def get_model_summary(model: keras.Model):
    
    model.summary()
    
    
    total_params = model.count_params()
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")


if __name__ == "__main__":
    
    print("Testing model creation...")
    
    
    try:
        with open("config.yaml", 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        config = {}
        print("Config file not found, using defaults")
    
    
    sequence_length = config.get('features', {}).get('sequence_length', 100)
    num_features = config.get('model', {}).get('input_features', 16)
    input_shape = (sequence_length, num_features)
    
    print(f"Input shape: {input_shape}")
    
    model = create_cnn_lstm_model(input_shape, config)
    get_model_summary(model)

