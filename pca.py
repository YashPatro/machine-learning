from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn import svm
import pandas as pd
from sklearn import metrics
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

from sklearn.decomposition import PCA



cancerDict = datasets.load_breast_cancer()
# print(cancerDict.keys())

# print(cancerDict['target'])

# print(cancerDict['target_names'])

# print(cancerDict['DESCR'])


# print(cancerDict['feature_names'])

#cancer dict is a raw data

data = pd.DataFrame(cancerDict['data'],columns = cancerDict['feature_names'])

print(data.info())
print(data.head())
print(data.tail())

sc  = MinMaxScaler()
sc.fit(data)

scaleData = sc.transform(data)

print(scaleData)
print(scaleData.shape)
obj  = PCA(n_components= 2)
obj.fit(scaleData)
newData = obj.transform(scaleData)

print(newData.shape)

plt.figure(figsize= (10,10))

plt.scatter(newData[:,0],newData[:,1],c =cancerDict['target']) 

plt.xlabel('FirstPrincipleComponent')

plt.ylabel('SecondPrincipleComponent')

plt.show()