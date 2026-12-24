from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPool2D
from tensorflow.keras.layers import Flatten
# from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Dense


#import the dataset mnist
mnistsk = load_digits()
type(mnistsk)
mnistsk.keys()
#print(mnist)

X = mnistsk['data']
y = mnistsk["target"]
X_train,X_test,Y_train,Y_test = train_test_split(X,y,test_size=0.2,random_state=42)


X_train = X_train / 255
X_test = X_test / 255
X_train = X_train.reshape(X_train.shape[0],-1)  # Reshape to 28x28 images
X_test = X_test.reshape(X_test.shape[0], -1)
nn = MLPClassifier(hidden_layer_sizes=(128,), max_iter=10, verbose=True)

nn.fit(X_train,Y_train)
y_pred = nn.predict(X_test)
print("Accuracy Score:", accuracy_score(Y_test,y_pred))
print("prediction: ", y_pred)
print("classification report: ",classification_report(Y_test,y_pred))

print("NOW WITH TENSORFLOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW")

(X_train1,y_train1) , (X_test1,y_test1)=mnist.load_data()
X_train1 = X_train1.reshape((X_train1.shape[0], X_train1.shape[1], X_train1.shape[2], 1))
X_test1 = X_test1.reshape((X_test1.shape[0],X_test1.shape[1],X_test1.shape[2],1))
print(X_train1.shape)
print(X_test1.shape)
X_train1=X_train1/255
X_test1=X_test1/255
model=Sequential([
    Conv2D(32,(3,3),activation = "relu",input_shape=(28,28,1)),
    MaxPool2D(2,2),
    Flatten(),
    Dense(100,activation="relu"),
    Dense(10,activation="softmax")
])

model.summary()
model.compile(loss="sparse_categorical_crossentropy",optimizer="adam",metrics=["accuracy"])
model.fit(X_train1,y_train1,epochs=10)
# model.evaluate(X_test,y_test1)
y_pred1 = model.predict(X_test1)
print(y_pred1.shape)
print(y_pred1)