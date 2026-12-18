from sklearn.datasets import load_diabetes, make_regression
from sklearn.metrics import r2_score, mean_squared_error, mean_squared_log_error  
from sklearn.model_selection import train_test_split 
import pandas as pd
import seaborn as sns
import pylab as pl


import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import math
from sklearn.metrics import accuracy_score
     


X, y = load_diabetes(return_X_y=True)
#X, y = make_regression(n_samples=600, n_features=10, noise=0.3)

X_train, X_test, y_train, y_test = train_test_split(
                         X, y, test_size=0.33, random_state=42)

y_train, y_test = y_train.reshape(-1,1), y_test.reshape(-1,1)

np.random.seed(0)

K_cent= 12
km= KMeans(n_clusters= K_cent, max_iter= 100)
km.fit(X_train)
cent= km.cluster_centers_

max=0 
for i in range(K_cent):
	for j in range(K_cent):
		d= np.linalg.norm(cent[i]-cent[j])
		if(d> max):
			max= d
d= max

sigma= d/math.sqrt(2*K_cent)
sigma=1.1

shape= X_train.shape
row= shape[0]
column= K_cent
G= np.empty((row,column), dtype= float)



for i in range(row):
  for j in range(column):
    dist= np.linalg.norm(X_train[i]-cent[j])
    G[i][j]= math.exp(-math.pow(dist,2)/math.pow(2*sigma,2))
    
    
    
GTG= np.dot(G.T,G)
GTG_inv= np.linalg.inv(GTG)
fac= np.dot(GTG_inv,G.T)
W= np.dot(fac,y_train)
     


row= X_test.shape[0]
column= K_cent
G_test= np.empty((row,column), dtype= float)
for i in range(row):
	for j in range(column):
		dist= np.linalg.norm(X_test[i]-cent[j])
		G_test[i][j]= math.exp(-math.pow(dist,2)/math.pow(2*sigma,2))
        
        
y_pred= np.dot(G_test,W)
#prediction= 0.5*(np.sign(prediction-0.5)+1)

pl.plot(y_test, y_test, 'k-', y_test, y_pred, 'o')


l = {          
        'R2'    : r2_score(y_test, y_pred),
        'MSE'   : mean_squared_error(y_test, y_pred),
        #'MSLE'  : mean_squared_log_error(y_test, y_pred),
        }
print(l)   
        
#%%


from keras import backend as K
from keras.layers import Layer
from keras.initializers import RandomUniform, Initializer, Constant
import numpy as np


class InitCentersRandom(Initializer):
    """ Initializer for initialization of centers of RBF network
        as random samples from the given data set.
    # Arguments
        X: matrix, dataset to choose the centers from (random rows
          are taken as centers)
    """

    def __init__(self, X):
        self.X = X

    def __call__(self, shape, dtype=None):
        assert shape[1] == self.X.shape[1]
        idx = np.random.randint(self.X.shape[0], size=shape[0])
        return self.X[idx, :]


class RBFLayer(Layer):
    """ Layer of Gaussian RBF units.
    # Example
    ```python
        model = Sequential()
        model.add(RBFLayer(10,
                           initializer=InitCentersRandom(X),
                           betas=1.0,
                           input_shape=(1,)))
        model.add(Dense(1))
    ```
    # Arguments
        output_dim: number of hidden units (i.e. number of outputs of the
                    layer)
        initializer: instance of initiliazer to initialize centers
        betas: float, initial value for betas
    """

    def __init__(self, output_dim, initializer=None, betas=1.0, **kwargs):
        self.output_dim = output_dim
        self.init_betas = betas
        if not initializer:
            self.initializer = RandomUniform(0.0, 1.0)
        else:
            self.initializer = initializer
        super(RBFLayer, self).__init__(**kwargs)

    def build(self, input_shape):

        self.centers = self.add_weight(name='centers',
                                       shape=(self.output_dim, input_shape[1]),
                                       initializer=self.initializer,
                                       trainable=True)
        self.betas = self.add_weight(name='betas',
                                     shape=(self.output_dim,),
                                     initializer=Constant(
                                         value=self.init_betas),
                                     # initializer='ones',
                                     trainable=True)

        super(RBFLayer, self).build(input_shape)

    def call(self, x):

        C = K.expand_dims(self.centers)
        H = K.transpose(C-K.transpose(x))
        return K.exp(-self.betas * K.sum(H**2, axis=1))

        # C = self.centers[np.newaxis, :, :]
        # X = x[:, np.newaxis, :]

        # diffnorm = K.sum((C-X)**2, axis=-1)
        # ret = K.exp( - self.betas * diffnorm)
        # return ret

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.output_dim)

    def get_config(self):
        # have to define get_config to be able to use model_from_json
        config = {
            'output_dim': self.output_dim
        }
        base_config = super(RBFLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))

from keras.initializers import Initializer
from sklearn.cluster import KMeans


class InitCentersKMeans(Initializer):
    """ Initializer for initialization of centers of RBF network
        by clustering the given data set.
    # Arguments
        X: matrix, dataset
    """

    def __init__(self, X, max_iter=100):
        self.X = X
        self.max_iter = max_iter

    def __call__(self, shape, dtype=None):
        assert shape[1] == self.X.shape[1]

        n_centers = shape[0]
        km = KMeans(n_clusters=n_centers, max_iter=self.max_iter, verbose=0)
        km.fit(self.X)
        return km.cluster_centers_

# Commented out IPython magic to ensure Python compatibility.
import numpy as np, pandas as pd
from keras.models import Sequential 
from keras.layers.core import Dense
from keras.layers import Activation
from keras.optimizers import RMSprop
import matplotlib.pyplot as plt



model = Sequential()
rbflayer = RBFLayer(15,
                        initializer=InitCentersKMeans(X_train),
                        betas=0.7,
                        input_shape=(X_train.shape[1],))
model.add(rbflayer)
model.add(Dense(1))
model.add(Activation('linear'))
model.compile(loss='mean_squared_error', optimizer=RMSprop(), metrics=['mse'])
print(model.summary())
history1 = model.fit(X_train, y_train, epochs=1000, batch_size=64)

import matplotlib.pyplot as plt
plt.plot(history1.history['mse'])
plt.plot(history1.history['loss'])
plt.title('train accuracy and loss')
plt.ylabel('MSE')
plt.xlabel('Epoch')
plt.legend(['accuracy', 'loss'], loc='upper left')
plt.show()


y_pred = model.predict(X_test).ravel()
pl.plot(y_test, y_test, 'k-', y_test, y_pred, 'ro')
l = {          
         'R2'    : r2_score(y_test, y_pred),
         'MSE'   : mean_squared_error(y_test, y_pred),
         #'MSLE'  : mean_squared_log_error(y_test, y_pred),
         }
print(l)   

#%%