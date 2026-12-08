====================================================================
PROGRAM 1: DATA LOADING & VISUALIZATION (IRIS)
====================================================================
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris()
print(iris)

# Create dataframe
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["class"] = iris.target_names[iris.target]

# Display dataset & summary info
print(df)
print(df.isnull().sum())
print(df.dtypes)
print(df.describe())

# Line plot
plt.plot(df["sepal length (cm)"])
plt.show()

# Histogram
plt.hist(df["sepal length (cm)"])
plt.show()

# Scatter plot
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"])
plt.show()

# Box plot
plt.boxplot(df.iloc[:, :4])
plt.show()

====================================================================
PROGRAM 2: LINEAR REGRESSION (DIABETES)
====================================================================
import matplotlib.pyplot as plt
from sklearn import datasets, linear_model, metrics

# load dataset
diabetes = datasets.load_diabetes()
# xy konk,2
X, y = diabetes.data[:, [2]], diabetes.target

# load model
model = linear_model.LinearRegression().fit(X, y)
y_pred = model.predict(X)

print("MSE:", metrics.mean_squared_error(y, y_pred))
print("R2:", metrics.r2_score(y, y_pred))

plt.scatter(X, y)
plt.plot(X, y_pred, color="red")
plt.show()

plt.scatter(y_pred, y - y_pred)
plt.axhline(0, color="red")
plt.show()


====================================================================
PROGRAM 3: LOGISTIC REGRESSION (BREAST CANCER)
====================================================================
from sklearn import datasets, linear_model, metrics

#load the dataset
cancer = datasets.load_breast_cancer()
X, y = cancer.data, cancer.target

#load the model
model = linear_model.LogisticRegression(max_iter=5000).fit(X, y)
y_pred = model.predict(X)

print("Accuracy:", metrics.accuracy_score(y, y_pred))
print("Precision:", metrics.precision_score(y, y_pred))
print("Recall:", metrics.recall_score(y, y_pred))
print("Confusion Matrix:\n", metrics.confusion_matrix(y, y_pred))


====================================================================
PROGRAM 4A: DECISION TREE CLASSIFIER (IRIS)
====================================================================
import matplotlib.pyplot as plt
from sklearn import datasets, metrics, model_selection, tree

#Load the dataset
iris = datasets.load_iris()
#tree is groot we train it! choose the model
X_train, X_test, y_train, y_test = model_selection.train_test_split(iris.data, iris.target, test_size=0.3, random_state=4)

#choose model, we're choosing from tree
model = tree.DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=4).fit(X_train, y_train)
y_pred = model.predict(X_test)

#Accuracy from y test y pred
print("Decision Tree Classifier Accuracy:", metrics.accuracy_score(y_test, y_pred))

print("Classification Report:\n",metrics.classification_report( y_test, y_pred, target_names=iris.target_names ))

#plot the tree, we'll plot using mfct filled
tree.plot_tree(model,feature_names=iris.feature_names, class_names=iris.target_names,filled=True)
plt.title("Decision Tree Visualization - Iris Dataset")
plt.show()

#show rules we are gonna export text
print( "Decision Rules:\n",tree.export_text(model, feature_names=iris.feature_names))


====================================================================
PROGRAM 4B: ID3 DECISION TREE (PLAY TENNIS)
====================================================================
import pandas as pd
from math import log
from collections import Counter
from pprint import pprint

df = pd.read_csv("play_tennis.csv")          # change to your path, e.g. r"D:\data set\weather.csv"

def entropy(col):
    cnt = Counter(col)
    print("No and Yes Classes:", col.name, cnt)
    return sum(-(c / len(col)) * log(c / len(col), 2) for c in cnt.values())

print("Entropy of given PlayTennis Data Set:", entropy(df["play"]))

def info_gain(df, attr, target):
    groups = df.groupby(attr)
    for name, group in groups:
        print(name)
        print(group)
        new = sum(entropy(g[target]) * (len(g) / len(df)) for _, g in groups)
        old = entropy(df[target])
    return old - new

print("Info-gain for Outlook is :" + str(info_gain(df, "outlook", "play")), "\n")
print("\n Info-gain for Humidity is: " + str(info_gain(df, "humidity", "play")), "\n")
print("\n Info-gain for Wind is:" + str(info_gain(df, "wind", "play")), "\n")
print("\n Info-gain for Temperature is:" + str(info_gain(df, "temp", "play")), "\n")

def id3(df, target, attrs):
    if df[target].nunique() == 1:
        return df[target].iloc[0]
    if not attrs:
        return df[target].mode()[0]
    gains = [info_gain(df, a, target) for a in attrs]
    best = attrs[gains.index(max(gains))]
    rest = [a for a in attrs if a != best]
    return {best: {v: id3(s, target, rest) for v, s in df.groupby(best)}}

attribute_names = list(df.columns)
print("List of Attributes:", attribute_names)
attribute_names.remove("day")
attribute_names.remove("play")
print("Predicting Attributes:", attribute_names)

tree = id3(df, "play", attribute_names)
print("\n\nThe Resultant Decision Tree is :\n")
pprint(tree)


====================================================================
PROGRAM 5: K-NEAREST NEIGHBORS (KNN)
====================================================================
import matplotlib.pyplot as plt
from sklearn import datasets, inspection, neighbors

iris = datasets.load_iris()
X, y = iris.data, iris.target

knn = neighbors.KNeighborsClassifier(n_neighbors=5).fit(X, y)
for s in [[2, 5, 4, 2], [7, 5, 9, 2], [5, 3, 1, 0]]:
  print(iris.target_names[knn.predict([s])])

for k in [1, 5, 15]:
  m = neighbors.KNeighborsClassifier(n_neighbors=k).fit(X[:, :2], y)
  inspection.DecisionBoundaryDisplay.from_estimator(m, X[:, :2], response_method="predict")
  plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
  plt.show()


====================================================================
PROGRAM 6: K-MEANS CLUSTERING
====================================================================
import matplotlib.pyplot as plt
from sklearn import cluster, datasets, metrics, model_selection

iris = datasets.load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y)

model = cluster.KMeans(n_clusters=3).fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", metrics.accuracy_score(y_test, y_pred))

plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred)
plt.title("K-Means")
plt.show()


====================================================================
PROGRAM 7: SUPPORT VECTOR MACHINES (SVM - MNIST)
====================================================================
import matplotlib.pyplot as plt
from sklearn import datasets, metrics, model_selection, svm

X, y = datasets.fetch_openml("mnist_784", as_frame=False, return_X_y=True)
X, y = X[:2000], y[:2000]

X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y)

model = svm.SVC().fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))
print(metrics.confusion_matrix(y_test, y_pred))

for i in range(10):
  plt.subplot(2, 5, i + 1)
  plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
  plt.title(f"True:{y_test[i]}\nPred:{y_pred[i]}")
  plt.axis("off")
plt.show()


====================================================================
PROGRAM 8: PRINCIPAL COMPONENT ANALYSIS (PCA - MNIST)
====================================================================
import matplotlib.pyplot as plt
from sklearn import datasets, decomposition, preprocessing

X, y = datasets.fetch_openml("mnist_784", as_frame=False, return_X_y=True)
X, y = X[:2000], y[:2000].astype(int)
print("Original shape:", X.shape)

X = preprocessing.StandardScaler().fit_transform(X)
pca = decomposition.PCA().fit(X)
X_pca = pca.transform(X)

cum = pca.explained_variance_ratio_.cumsum()
n = sum(cum < 0.95) + 1
print("95% components:", n)

plt.subplot(1, 2, 1)
plt.plot(pca.explained_variance_ratio_[:50])
plt.subplot(1, 2, 2)
plt.plot(cum)
plt.axhline(0.95, color="r")
plt.axvline(n, color="g")
plt.show()

X_2d = X_pca[:, :2]
print("Reduced shape:", X_2d.shape)
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y)
plt.colorbar()
plt.show()

print("95% shape:", X_pca[:, :n].shape)
