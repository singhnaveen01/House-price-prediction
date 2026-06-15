import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns




data=pd.read_csv("data/house_prices.csv")

print(data.head(5))

print(data.shape)

print(data.info())

print(data.describe())

print(data.isnull().sum())






# plt.figure(figsize=(10,6))

# sns.histplot(
#     data["Price"],
#     kde=True
# )

# plt.show()




plt.figure(figsize=(12,8))

sns.heatmap(
    data.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.show()