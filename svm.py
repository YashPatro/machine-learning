#support vector machines 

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
print(cancerData.head())
