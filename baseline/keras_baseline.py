import csv 
import time 
import numpy as np
import tensorflow as tf
keras = tf.keras

#seeds and data loading
np.random.seed(42)
tf.random.set_seed(42)
(X_full, y_full), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

#train/validation split and normalization
X_full = X_full / 255.0
X_test = X_test / 255.0
X_train, y_train = X_full[:55000], y_full[:55000]
X_val, y_val = X_full[55000:], y_full[55000:]

#baseline model
model = keras.models.Sequential([
    keras.layers.Flatten(input_shape=[28, 28]),
    keras.layers.Dense(128, activation="relu", kernel_initializer="he_normal"),
    keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal"),
    keras.layers.Dense(10, activation="softmax")
])

model.compile(loss="sparse_categorical_crossentropy",
              optimizer=keras.optimizers.Adam(learning_rate=0.001),
                metrics=["accuracy"])

#callback to time each epoch same way as in C++ NN
class EpochTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        elapsed_time = time.time() - self.start_time
        self.epoch_times.append(elapsed_time)
        print(f"Epoch {epoch + 1} took {elapsed_time:.2f} seconds")

timer = EpochTimer()
#training the model
history = model.fit(X_train, y_train, epochs=10, batch_size= 64, validation_data=(X_val, y_val), verbose=2, callbacks=[timer])

#saving results to csv
h = history.history
with open('results/keras_adam.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['epoch', "train_loss", 'val_loss', 'val_accuracy', 'epoch_time'])
    for i in range(len(h['loss'])):
        writer.writerow([i + 1, h['loss'][i], h['val_loss'][i], h['val_accuracy'][i], timer.epoch_times[i]])

#evaluating the model on the test set
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_accuracy:.4f}") #printing test loss and accuracy

