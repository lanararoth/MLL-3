"Python program to construct a Decision Tree using ID3 algorithm"
"This program uses sklearn library to implement the ID3 Algorithm for decision tree classification."
"Packages required: pandas, matplotlib, sklearn"

import numpy as np
from math import log2
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn import tree

#Loading the dataset
data = {
    'House':[1,2,3,4,5],
    'Furniture':['No','Yes','No','No','Yes'],
    'No.rooms':[3,3,4,3,4],
    'New kitchen':['Yes','No','No','No','No'],
    'Acceptable':['Yes','No','Yes','No','Yes']
}
df = pd.DataFrame(data)
print("Dataset:\n", df)

#Encode categorical variables
l=LabelEncoder()
for column in df.columns:
    df[column]=l.fit_transform(df[column])
print("\nEncoded Dataset:\n", df)

#Entropy calculation function
def entropy(target):
    values, counts = np.unique(target, return_counts=True)
    ent = 0
    for count in counts:
        p = count / len(target)
        ent -= p * log2(p)
    return ent

#Information Gain calculation function
def information_gain(data, attribute, target):
    total_entropy = entropy(data[target])
    values, counts = np.unique(data[attribute], return_counts=True)

    weighted_entropy = 0
    for value, count in zip(values, counts):
        subset = data[data[attribute] == value]
        weighted_entropy += (count / len(data)) * entropy(subset[target])
    return total_entropy - weighted_entropy

#Data splitting
x=df.drop('Acceptable',axis=1)
y=df['Acceptable']

#Show the information gain for each attribute
print("\nEntropy of Target (Acceptable):", entropy(df['Acceptable']))

attributes = ['House', 'Furniture', 'No.rooms', 'New kitchen']
print("\nInformation Gain for each attribute at ROOT node:")

for attr in attributes:
    ig = information_gain(df, attr, 'Acceptable')
    print(f"Information Gain ({attr}) = {ig:.4f}")
    
#Training of decision tree(ID3)
tc=DecisionTreeClassifier(criterion='entropy')
tc.fit(x,y)
print(tree.export_text(tc, feature_names=list(x.columns)))

#Plotting the decision tree
plt.figure(figsize=(8, 9))
tree.plot_tree(
    tc,
    feature_names=x.columns,
    class_names=['Not Acceptable', 'Acceptable'],
    filled=True
)
plt.title("Decision Tree using ID3 Algorithm")
plt.show()