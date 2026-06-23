from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

model = Sequential()

# Layer 1
model.add(
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(48,48,1)
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

# Layer 2

model.add(
    Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

# Layer 3

model.add(
    Conv2D(
        128,
        (3,3),
        activation='relu'
    )
)

model.add(MaxPooling2D(pool_size=(2,2)))

# Convert 2D to 1D

model.add(Flatten())

# Hidden Layer

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.5))

# Output Layer

model.add(Dense(7, activation='softmax'))

model.summary()

train_path = "dataset/fer2013/train"
test_path = "dataset/fer2013/test"

train_data = ImageDataGenerator(
    rescale=1./255
)

test_data = ImageDataGenerator(
    rescale=1./255
)

train_generator = train_data.flow_from_directory(
    train_path,
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode="categorical"
)

test_generator = test_data.flow_from_directory(
    test_path,
    target_size=(48, 48),
    batch_size=64,
    color_mode="grayscale",
    class_mode="categorical"
)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=10
)

model.save("model/emotion_model.h5")

print("Model Saved Successfully!")

print("Model Compiled Successfully!")

print(train_generator.class_indices)

