import numpy as np
from matplotlib import pyplot as plt
import pandas as pd

raw_logits = np.load('logits.npy')
#print(raw_logits)# checks out

#torch doesn't work with this enviroment

#softmax converts logits to probabilities
e_x = np.exp(raw_logits - np.max(raw_logits))
prob = e_x / e_x.sum(axis=-1, keepdims=True)
#prob = np.round(prob, decimals=4)#might consider removing if more decimals are needed
#print(prob)# checks out seems to work well.

cr = np.sort(prob[:, 0])

array_1 = np.ones(2806)

cr = array_1 - cr

#print(cr)
#print(cr.shape)
#print("")

index = np.arange(1, 2807)

N = 2806
freq = index / N #works well; very nice

#print(freq)
#print(freq.shape)
#print("")

#freq2cr = np.concatenate((freq, cr), axis=0)
#print(freq2cr)

freq2cr = np.concatenate((freq[:, np.newaxis], cr[:, np.newaxis]), axis=-1)
#print(freq2cr)
#print(freq2cr.shape)
#print("")

#plots the cumulative distrobution of the confidence score
#plt.plot(freq, cr)
#plt.show()

df = pd.DataFrame({"freq_tot": freq2cr[:, 0], "conf_thresh" : freq2cr[:, 1]})
#print(df)#Checks out

#desired_frequency = 0.2
#filtered = df.loc[ df.freq_tot <= desired_frequency]

desired_conf = 0.998
filtered = df.loc[ df.conf_thresh >= desired_conf]

print(filtered)

#IMPLEMENTATION SECTION

e_x = np.exp(raw_logits - np.max(raw_logits))
prob = e_x / e_x.sum(axis=-1, keepdims=True)
cr = prob[:, 1]

conf_thresh = 0.5
ls = []
for x in cr:
    if x >= conf_thresh:
        ls.append(1)
    else:
        ls.append(0)

print(np.array(ls))

print(np.load('labels.npy'))

a1 = np.array(ls)
a2 = np.load('labels.npy')

sr = (a1 - a2)**2
print(sr)
print(sr.sum())

#This exactly matches what was expected 252
#the error of the model

print("")
print(a2.sum())

e_x = np.exp(raw_logits - np.max(raw_logits))
prob = e_x / e_x.sum(axis=-1, keepdims=True)
cr = np.sort(prob[:, 1])[:: -1]#the reason why you had to invert the probabilities is because the scores were in the second column
#cr = array_1 - cr

df2 = pd.DataFrame({"conf_score": cr})
print( df2.loc[ df2.conf_score >= 0.5] )

