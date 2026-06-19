import seaborn as sns
import matplotlib.pyplot as plt 
import numpy as np
import pandas as pd 
plt.style.use('fivethirtyeight')
data = sns.load_dataset('tips')
print(data)
# task1.1
#the first look:
# data.info()
print(data.head(10))
print(data['sex'].notnull(),'without loc')
print(data.loc[data['sex'].notnull()],'with loc')
# #data cleaning check
has_missing_data=data.isnull().values.any()
if has_missing_data:
    print('\nmissing data found')
else:
    print('\ndataset is clean')

# #featture engineering 
def categorize_party(party_size):
    if party_size <= 2:
        return "Small"
    elif party_size <= 4:
        return "Medium"
    else: 
        return "Large"

data['party_size_category']=data['size'].apply(categorize_party)
print(data[['party_size_category','size']].head(10))

# #task 1.2:vectorized operations(numpy)
print("------------------------------task 1.2:vectorized operations(numpy)----------------------------")
total_bill_arr=data.loc[:,'total_bill'] #it will give the total bill column in the form of array
print(total_bill_arr,'total_bill_arr')
print(type(total_bill_arr))
for i in np.nditer(total_bill_arr):
    print(i)

print('printing second array')

tip_arr=data.loc[:,'tip'].values
for i in  np.nditer(tip_arr):
    print(i)

percentage_arr=(tip_arr/total_bill_arr)*100
for i in np.nditer(percentage_arr):
    print(i)

data['tip_percentage']=np.round(percentage_arr,2)
print(data[['total_bill', 'tip', 'tip_percentage']].head())

#task1.3:visualization
unq_day=data['day'].unique()
print(unq_day)
for day in unq_day:
    new_data=data.loc[data['day']==day]
    avg_total_bill=new_data['total_bill'].mean()
    avg_tip=new_data['tip'].mean()
    print(f'Day:{day}, Average Total Bill: {avg_total_bill:.2f}, Average Tip: {avg_tip:.2f}')


unq_sex=data['sex'].unique()
unq_smoker=data['smoker'].unique()
print(unq_sex,'hello')
print(unq_smoker)
for sex in unq_sex:
    for smoker in unq_smoker:
        new_data=data.loc[(data['sex']==sex) & (data['smoker']==smoker)]
        avg_total_bill=new_data['total_bill'].mean()
        avg_tip=new_data['tip'].mean()
        print(f'sex:{sex}, smoker:{smoker}, Average Total Bill: {avg_total_bill:.2f}, Average Tip: {avg_tip:.2f}')

#task1.3:visualization
sns.barplot(data=data, x='day', y='total_bill', hue='time')
plt.title('Average Total Bill by Day (Lunch vs. Dinner)')
plt.show()
#matplotlib visualization
plt.figure(figsize=(8, 6))
smokers = data[data['smoker'] == 'Yes']
non_smokers = data[data['smoker'] == 'No']
plt.scatter(smokers['total_bill'], smokers['tip'], label='Smoker (Yes)', color='orange')
plt.scatter(non_smokers['total_bill'], non_smokers['tip'], label='Smoker (No)', color='blue')
plt.xlabel('Total Bill')
plt.ylabel('Tip Amount')
plt.title('Tip vs. Total Bill by Smoker Status')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
