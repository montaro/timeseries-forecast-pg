import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Helper function to create dataset for time-series forecasting
def create_dataset(dataset, look_back=1):
    data_x, data_y = [], []
    for i in range(len(dataset) - look_back):
        a = dataset[i:(i + look_back)]
        data_x.append(a)
        data_y.append(dataset[i + look_back])
    return np.array(data_x), np.array(data_y)

def main():
    # 1. Generate Dataset
    # Create a time vector and a sine wave signal
    time = np.arange(0, 400, 1)
    signal = np.sin(time / 40.0)

    # Add noise to the signal
    noise = 0.7 * np.random.normal(size=len(time))
    data = signal + noise

    # 2. Split into Train and Test sets
    train_size = int(len(data) * 0.75)
    train_data, test_data = data[0:train_size], data[train_size:len(data)]

    # 3. Reshape data for the model
    look_back = 10  # Use 10 previous time steps to predict the next one
    X_train, y_train = create_dataset(train_data, look_back)
    X_test, y_test = create_dataset(test_data, look_back)

    # 4. Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Make Predictions
    test_predict = model.predict(X_test)

    # 6. Assess the results
    # Calculate Mean Squared Error
    mse = mean_squared_error(y_test, test_predict)
    print(f'Test Mean Squared Error: {mse:.4f}')

    # Plot the results
    plt.figure(figsize=(15, 6))
    plt.plot(data, label='Original Dataset')

    # Create an array for the test predictions to align them with the original data
    test_predict_plot = np.empty_like(data)
    test_predict_plot[:] = np.nan
    test_predict_plot[len(train_data) + look_back:len(data)] = test_predict

    plt.plot(test_predict_plot, label='Test Predictions', color='red', linewidth=3)
    plt.title('Sine Wave Time-Series Forecasting')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.axvline(x=train_size, c='green', linestyle='--', label='Train/Test Split')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()