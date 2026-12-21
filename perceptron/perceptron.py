
import numpy as np


class Perceptron:

    def __init__(self, learning_rate=0.1, epochs=10):

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    # Step activation function
    def activation(self, value):

        return 1 if value >= 0 else 0

    # Training the perceptron
    def fit(self, X, y):

        number_of_samples, number_of_features = X.shape

        self.weights = np.zeros(number_of_features)
        self.bias = 0

        for epoch in range(self.epochs):

            for i in range(number_of_samples):

                weighted_sum = np.dot(X[i], self.weights) + self.bias

                prediction = self.activation(weighted_sum)

                error = y[i] - prediction

                self.weights += (
                    self.learning_rate * error * X[i]
                )

                self.bias += self.learning_rate * error

    # Making predictions
    def predict(self, X):

        predictions = []

        for sample in X:

            weighted_sum = np.dot(sample, self.weights) + self.bias

            prediction = self.activation(weighted_sum)

            predictions.append(prediction)

        return np.array(predictions)


# Main program
if __name__ == "__main__":

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    y = np.array([0, 0, 0, 1])

    model = Perceptron(
        learning_rate=0.1,
        epochs=10
    )

    model.fit(X, y)

    predictions = model.predict(X)

    print("Perceptron Predictions:")

    for i in range(len(X)):

        print(
            X[i],
            "->",
            predictions[i]
        )

    print("Final Weights:", model.weights)
    print("Final Bias:", model.bias)
