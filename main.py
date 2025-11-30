import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt 

#Loading the dataset
data = pd.read_csv("data/Cleased_Data.csv")

X = data.iloc[:-238, :-1].values
Y = data.iloc[:-238, -1].values.reshape(-1,1)

X_mean = X.mean(axis=0)           
X_std = X.std(axis=0)
X = (X - X_mean) / (X_std**2)  # Z-score Normalization


'''
X -> nx15, Y -> nx1, theta -> 15x1 ==> X(theta) = Y
Including Bias => X -> nx16, theta -> 16x1, Y -> nx1 ==> X(theta) = Y
'''

X = np.concatenate((np.ones((len(X),1)),X), axis=1)
theta_0 = np.zeros((len(X.T),1))
m = len(Y)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def J(x, y, theta, lamda):
    m = len(y)
    h = sigmoid((x @ theta))
    epsilon = 1e-10  # to avoid log(0)
    cost = (-1/m) * ((y.T @ np.log(h + epsilon)) + ((1 - y).T @ np.log(1 - h + epsilon))) + (lamda/(2*m)) * np.sum(np.square(theta[1:]))
    return cost[0][0]



def gradient(x, y, theta, lamda):
    m = len(y)
    h = sigmoid(x @ theta)
    gradient = (1/m) * (x.T @ (h - y)) + (lamda/m) * np.vstack(([0], theta[1:]))
    return gradient

def MBGD(x, y, theta_init, batch_size, iterations, alpha, lamda):
    theta = theta_init.copy()
    m = len(y)
    J_hist = np.zeros(iterations)
    stop = False
    for epoch in range(iterations):
        #np.random.seed(42)
        idx = np.random.permutation(m)
        x_shuffle = x[idx,:]
        y_shuffle = y[idx]
        J_hist[epoch] = J(x, y, theta, lamda)
        
        if epoch%400 == 0:
            print(f"Iteration {epoch:4d} | Cost Function = {J_hist[epoch]:.5f}")

        for i in range(0, m, batch_size):
            end_id = min(i + batch_size, m)
            x_i = x_shuffle[i:end_id]
            y_i = y_shuffle[i:end_id].reshape(-1,1)
            
            grad = gradient(x_i, y_i, theta, lamda)
            theta -= alpha*grad
            if(J(x, y, theta, lamda) < 1e-7):
                stop = True
                break
        if stop:
            break
    
    return theta, J_hist


start_time = time.time()

#F1-Score
def f1(y_pred, y_true):
    y_pred = y_pred.flatten()
    y_true = y_true.flatten()
    
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    if (tp + fp) == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)
    if (tp + fn) == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)
    if (precision + recall) == 0:
        return 0
    f1 = 1 - 2 * (precision * recall) / (precision + recall)
    
    return f1

#Paramaters
alpha = 0.1
lamda = 0.01
batch_size = 400
itr = 3601

theta, cost_history = MBGD(X, Y, theta_0, batch_size, itr, alpha, lamda)

def predict(x, theta, threshold=0.5):
    probabilities = sigmoid(x @ theta)
    return (probabilities >= threshold).astype(int)

predictions = predict(X, theta)
accuracy = np.mean(predictions == Y) * 100

stop_time = time.time() - start_time

print("\nInitial cost:", cost_history[0])
print(f"Training Accuracy: {accuracy}%")
print("Final cost after training:", cost_history[-1])
print(f"Time taken for training: {stop_time:.3f} seconds")


#Test Predictions
X_test = data.iloc[-238:, :-1].values
Y_test = data.iloc[-238:, -1].values.reshape(-1,1)

X_mean_test = X_test.mean(axis=0)           
X_std_test = X_test.std(axis=0)
X_test = (X_test - X_mean_test) / (X_std_test**2)  # Z-score Normalization

X_test = np.concatenate((np.ones((len(X_test),1)),X_test), axis=1) #Adding Bias

predictions_test = predict(X_test, theta)
accuracy_test = np.mean(predictions_test == Y_test)*100

print(f"\n\nTest Accuracy = {accuracy_test:.2f}%")
print("F1-Score on Test Results =", f1(predictions_test, Y_test))


#Plotting Graphs
plt.plot(cost_history, c="r", label="Cost Function")
plt.scatter(itr, cost_history[-1], c="g", marker="*", s=200, label="Optimum Cost Fuction", zorder=5)

plt.title("Cost Function Vs Number of Iterations", fontweight="bold", fontsize=25)
plt.xlabel("Iterations")
plt.ylabel("Cost Fuction Value")

plt.legend(loc="best")

plt.savefig("figs/image.png", dpi=300)
plt.show()
