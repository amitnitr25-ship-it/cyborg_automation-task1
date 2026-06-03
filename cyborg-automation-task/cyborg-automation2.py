import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('fivethirtyeight')
df=pd.read_csv('placement_data.csv')
print(df.head())
plt.scatter(df['cgpa'],df['package'])
plt.title('CGPA vs Package')
plt.xlabel('CGPA')
plt.ylabel('Package')
plt.show()

X=df.iloc[:,0].values
Y=df.iloc[:,1].values
