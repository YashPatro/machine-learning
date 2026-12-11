'''#support vector machines 

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn import svm
import pandas as pd
from sklearn import metrics

cancerDict = datasets.load_breast_cancer()
print(cancerDict.keys())

cancerData = pd.DataFrame(cancerDict.data)

columns = cancerDict.feature_names

print(columns)
print(cancerData)
cancerData['isCancer'] = cancerDict.target
print(cancerData)
print(cancerData.info())
print(cancerData.head())'''

#finishing off hw
from sklearn import datasets, metrics, svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

#data
cancerDict = datasets.load_breast_cancer()
cancerData = pd.DataFrame(cancerDict.data, columns=cancerDict.feature_names)
cancerData["isCancer"] = cancerDict.target


Y = cancerData["isCancer"]
X = cancerData.drop("isCancer", axis=1)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=50
)
#scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kernels = ["linear", "poly", "rbf", "sigmoid"]
c_values = [0.01, 0.1, 1, 10, 100]
gamma_values = [0.01, 0.1, 1, 10, 100]

print("Testing Kernels and C (default gamma)")
for kernel in kernels:
  for c in c_values:
    cls = svm.SVC(kernel=kernel, C=c, random_state=50)
    cls.fit(X_train_scaled, Y_train)
    y_pred = cls.predict(X_test_scaled)
    acc = metrics.accuracy_score(Y_test, y_pred)
    print(f"kernel={kernel:7s} | C={c:5} | Accuracy={acc:.4f}")
