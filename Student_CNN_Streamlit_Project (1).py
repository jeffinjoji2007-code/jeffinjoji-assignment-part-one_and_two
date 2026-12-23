# ============================================================
# CNN IMAGE CLASSIFICATION AND STREAMLIT PYTHON QUIZ APPLICATION
# Dataset: MNIST
#
# Run the CNN section:
#     python Student_CNN_Streamlit_Project.py --run-cnn
#
# Run the Streamlit quiz application:
#     streamlit run Student_CNN_Streamlit_Project.py
# ============================================================

import sys


# ============================================================
# PART A - CNN IMAGE CLASSIFICATION USING MNIST
# ============================================================

def run_cnn_project():
    """Load MNIST, preprocess images, train a CNN, and evaluate it."""

    import tensorflow as tf
    import numpy as np
    import matplotlib.pyplot as plt

    print("All libraries imported successfully!")

    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    print("Dataset loaded successfully!")

    # Display dataset information
    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)
    print("First image label:", y_train[0])

    # Display first 10 images
    plt.figure(figsize=(12, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title("Label: " + str(y_train[i]))
        plt.axis("off")
    plt.tight_layout()
    plt.show()

    # Normalize the images
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    print("Normalization completed!")
    print("Minimum value:", x_train.min())
    print("Maximum value:", x_train.max())

    # Reshape images for CNN
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    print("Training shape:", x_train.shape)
    print("Testing shape:", x_test.shape)

    plt.imshow(x_train[0].squeeze(), cmap="gray")
    plt.title("Preprocessed Image")
    plt.axis("off")
    plt.show()

    print("Final preprocessing report")
    print("-------------------------")
    print("Training data:", x_train.shape)
    print("Testing data:", x_test.shape)
    print("Pixel minimum:", x_train.min())
    print("Pixel maximum:", x_train.max())
    print("Data type:", x_train.dtype)
    print("Preprocessing completed!")

    # Build CNN model
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(
            32, (3, 3),
            activation="relu",
            input_shape=(28, 28, 1)
        ),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    print("CNN model created successfully!")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Model compiled successfully!")
    model.summary()

    # Train the CNN model
    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1
    )
    print("Model training completed!")

    # Evaluate CNN model
    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_accuracy * 100, "%")

    # Make predictions
    predictions = model.predict(x_test)
    predicted_labels = np.argmax(predictions, axis=1)

    print("Actual labels:", y_test[:10])
    print("Predicted labels:", predicted_labels[:10])

    # Display sample predictions
    plt.figure(figsize=(12, 5))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[i].squeeze(), cmap="gray")
        plt.title(
            f"Actual: {y_test[i]}\\nPredicted: {predicted_labels[i]}"
        )
        plt.axis("off")
    plt.tight_layout()
    plt.show()

    # Plot training and validation accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("CNN Model Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.show()

    # Plot training and validation loss
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("CNN Model Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.show()

    # Final CNN results
    correct_predictions = np.sum(predicted_labels == y_test)
    incorrect_predictions = np.sum(predicted_labels != y_test)
    total_predictions = len(y_test)

    print("Total Predictions:", total_predictions)
    print("Correct Predictions:", correct_predictions)
    print("Incorrect Predictions:", incorrect_predictions)
    print(
        "Final Accuracy:",
        (correct_predictions / total_predictions) * 100,
        "%"
    )


# ============================================================
# PART B - STREAMLIT PYTHON QUIZ APPLICATION
# ============================================================

def run_streamlit_quiz():
    """Display a five-question Python quiz using Streamlit."""

    import streamlit as st

    st.set_page_config(
        page_title="Python Quiz Application",
        page_icon="📝",
        layout="centered"
    )

    st.title("📝 Python Quiz Application")
    st.subheader("Test Your Python Knowledge!")
    st.write("Answer all five questions and submit your answers.")

    questions = [
        {
            "question": "1. Which function displays output in Python?",
            "options": ["input()", "print()", "display()", "output()"],
            "answer": "print()"
        },
        {
            "question": "2. Which symbol is used for comments in Python?",
            "options": ["//", "#", "/*", "&"],
            "answer": "#"
        },
        {
            "question": "3. Which data type stores True or False?",
            "options": ["int", "str", "bool", "float"],
            "answer": "bool"
        },
        {
            "question": "4. Which keyword defines a function?",
            "options": ["function", "define", "def", "fun"],
            "answer": "def"
        },
        {
            "question": "5. Which operator is used for exponentiation?",
            "options": ["*", "**", "//", "%"],
            "answer": "**"
        }
    ]

    user_answers = {}

    for question in questions:
        st.write("---")
        st.write(question["question"])
        user_answers[question["question"]] = st.radio(
            "Select your answer:",
            question["options"],
            index=None,
            key=question["question"]
        )

    if st.button("Submit Quiz"):
        if any(answer is None for answer in user_answers.values()):
            st.warning("Please answer all questions before submitting.")
        else:
            score = 0

            for question in questions:
                if (
                    user_answers[question["question"]]
                    == question["answer"]
                ):
                    score += 1

            st.success("Quiz submitted successfully!")
            st.subheader("Your Results")
            st.write("Total Questions:", len(questions))
            st.write("Correct Answers:", score)
            st.write("Incorrect Answers:", len(questions) - score)
            st.metric("Your Score", f"{score}/5")
            st.progress(score / 5)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    if "--run-cnn" in sys.argv:
        run_cnn_project()
    else:
        run_streamlit_quiz()
