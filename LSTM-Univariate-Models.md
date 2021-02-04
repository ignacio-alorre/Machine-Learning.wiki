
Used to model univariate time series forecasting problems. That is a single series of observations and a model is required to learn from past observations to predict the next value in the sequence.

* 1- [Data Preparation](https://github.com/ignacio-alorre/Machine-Learning/wiki/Univariate-LSTM-Models#1--data-preparation)
* 2- [Vanilla LSTM](https://github.com/ignacio-alorre/Machine-Learning/wiki/Univariate-LSTM-Models#2--vanilla-lstm)
* 3- [Stacked LSTM](https://github.com/ignacio-alorre/Machine-Learning/wiki/Univariate-LSTM-Models#3--stacked-lstm)
* 4- [Bidirectional LSTM](https://github.com/ignacio-alorre/Machine-Learning/wiki/Univariate-LSTM-Models#4--bidirectional-lstm)
* 5- [CNN LSTM](https://github.com/ignacio-alorre/Machine-Learning/wiki/Univariate-LSTM-Models#5--cnn-lstm)
* 6- [ConvLSTM](https://github.com/ignacio-alorre/Machine-Learning/wiki/Univariate-LSTM-Models#6--convlstm)

**Note** Each of the models are demonstrated for **one-step** univariate time series forecasting, but can easily be adapted and used as the input part of a model for other types of time series forecasting

### 1- Data Preparation

The LSTM model will learn function that maps a sequence of past observations as input to an output observation. As such, the sequence of observations must be transformed into multiple examples from which the LSTM can learn.

For example, we have a univariate sequence

```
[10, 20, 30, 40, 50 , 60, 70, 80, 90]
```

We can divide the sequence into multiple input/output patterns called samples, where three time steps are used as input and one time step is used as output for the one-step prediction that is being learned.

```
X             Y
10, 20, 30    40
20, 30, 40    50
30, 40, 50    60
```

The ```split_sequence()``` function below implements this behavior and will split a given univariate sequence into multiple samples where each sample has a specified number of time steps and the output is a single time step.

```python
def split_sequence(sequence, n_steps):
	X, y = list(), list()
	for i in range(len(sequence)):
		# find the end of this pattern
		end_ix = i + n_steps
		# check if we are beyond the sequence
		if end_ix > len(sequence)-1:
			break
		# gather input and output parts of the pattern
		seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
		X.append(seq_x)
		y.append(seq_y)
	return array(X), array(y)
```

So if we pass that function the following values:

```python
# define input sequence
raw_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90]

# choose a number of time steps
n_steps = 3

# split into samples
X, y = split_sequence(raw_seq, n_steps)

# summarize the data
for i in range(len(X)):
	print(X[i], y[i])
```

Output would be

```python
[10 20 30] 40
[20 30 40] 50
[30 40 50] 60
[40 50 60] 70
[50 60 70] 80
[60 70 80] 90
```

### 2- Vanilla LSTM

**<u>Model Definition</u>**<br>

It is a LSTM model that has a single hidden layer of LSTM units, and an output layer used to make a prediction. Below is a script to define a Vanilla LSTM for univariate time series forecasting:

```python
# define model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(n_steps, n_features)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
```

* Regarding the shape of the input, since we are working with a univariate series, the number of features is one for one variable. The number of time steps must be the same as used in ```split_sequence()```. Keep in mind that usually we have more than one sample, so we would have ```input_shape=(n_samples, n_steps, n_features)```

* The model has been defined with 50 LSTM units in the hidden layer and an output layer that predicts a single numerical value (that is why ```relu``` was used)

* The model is fit using the [Adam version of stochastic gradient descent](https://machinelearningmastery.com/adam-optimization-algorithm-for-deep-learning/). It is optimized using the mean squared error, or ```mse``` loss function

We need to add the value 1 (```n_features```) to every element which was outputed from ```split_sequence()```

```python
...
# reshape from [samples, timesteps] into [samples, timesteps, features]
n_features = 1
X = X.reshape((X.shape[0], X.shape[1], n_features))
```

**<u>Model Training</u>**<br>

```python
# fit model
model.fit(X, y, epochs=200, verbose=0)
```

**<u>Model Testing</u>**<br>

We pass now as input the continuation of the existing sequence and we see the output is ```100```

```python
...
# demonstrate prediction
x_input = array([70, 80, 90])
x_input = x_input.reshape((1, n_steps, n_features))
yhat = model.predict(x_input, verbose=0)
```

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Univar_Vanilla.py)

### 3- Stacked LSTM

Multiple hidden LSTM layers can be stacked one on top of another in what is referred to as a Stacked LSTM model.

An LSTM layer requires a three-dimensional (3D) input and LSTMs by default will produce a two-dimensional output as an interpretation from the end of the sequence.

We can address this by having the LSTM output a value for each time step in the input data by setting the ```return_sequences= True``` argument on the layer. This allows us to have 3D output from hidden LSTM layer as input to the next.

Below is the definition of a Stacked LSTM:

```python
# define model
model = Sequential()
model.add(LSTM(50, activation='relu', return_sequences=True, input_shape=(n_steps, n_features)))
model.add(LSTM(50, activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
```

### 4- Bidirectional LSTM

On some sequence prediction problems, it can be beneficial to allow the LSTM model to learn the input sequence both forward and backwards and concatenate both interpretations. This is called [Bidirectional LSTM](https://machinelearningmastery.com/develop-bidirectional-lstm-sequence-classification-python-keras/)

We can implement a Bidirectional LSTM for univariate time series forecasting by wrapping the first hidden layer in a wrapper layer called Bidirectional.

```python
from keras.layers import Bidirectional

# define model
model = Sequential()
model.add(Bidirectional(LSTM(50, activation='relu'), input_shape=(n_steps, n_features)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
```

### 5- CNN LSTM

A convolutional neural network(CNN) is a type of neural network developed for working with two-dimensional image data. The CNN can be very effective at automatically extracting and learning features from one-dimensional sequence data such as univariate time series data.

A CNN model can be used in a hybrid model with an LSTM backend where the CNN is used to interpret subsequences of input that together are provided as a sequence to an LSTM model to interpret. This hybrid model is called [CNN-LSTM](https://machinelearningmastery.com/cnn-long-short-term-memory-networks/)

**<u>Data Preparation</u>**

The first step is to split the input sequences into subsequences that can be processed by the CNN model. For example:

* First split our univariate time series data into input/output samples with four steps as input and one as output. 
* Each sample can then be split into two sub-samples, each with two time steps. 
* The CNN can interpret each subsequence of two time steps and provide a time series of interpretations of the subsequences to the LSTM model that process as input.

We can parameterize this and define the number of subsequences as ```n_seq``` and the number of time steps per subsequence as ```n_steps```. The input data can then be reshaped to have the required structure.

```python
[samples, subsequences, timesteps, features]
```

For example:

```python
# choose a number of time steps
n_steps = 4
# split into samples
X, y = split_sequence(raw_seq, n_steps)
# reshape from [samples, timesteps] into [samples, subsequences, timesteps, features]
n_features = 1
n_seq = 2
n_steps = 2
X = X.reshape((X.shape[0], n_seq, n_steps, n_features))
```

**<u>Model Definition</u>**

```python
model.add(TimeDistributed(Conv1D(filters=64, kernel_size=1, activation='relu'), input_shape=(None, n_steps, n_features)))
model.add(TimeDistributed(MaxPooling1D(pool_size=2)))
model.add(TimeDistributed(Flatten()))
model.add(LSTM(50, activation='relu'))
model.add(Dense(1))
```

* We want to reused the same CNN model when reading in each sub-sequence of data separately. This can be achieved by wrapping the entire CNN model in a [TimeDistributed wrapper](https://machinelearningmastery.com/timedistributed-layer-for-long-short-term-memory-networks-in-python/) that will apply the entire model once per input, in this case, once per input subsequence

* The CNN model first has a convolutional layer for reading across the subsequence that requires a number of filter and a kernel size to be specified. 
The number of *filters* is the number of reads or interpretations of the input sequence. The *kernel size* is the number of time-steps included of each 'read' operation fo the input sequence.

* The convolution layer is followed by a max pooling layer that distills the filter maps down to 1/2 of their size that includes the most salient features. 

* These structures are then flattened down to a single one-dimensional vector to be used as a single input time step to the LSTM layer

* Next, we can define the LSTM part of the model that interprets the CNN model’s read of the input sequence and makes a prediction.

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Univar_CNN.py)

### 6- ConvLSTM

It is a type of LSTM related to the CNN-LSTM, where the convolutional reading of input is built directly into each LSTM unit.

The ConvLSTM was developed for reading two-dimensional spatial-temporal data, but can be adapted for use with univariate time series forecasting

The layer expects input as a sequence of two-dimensional images, therefore the shape of input data must be:

```python
[samples, timesteps, rows, columns, features]
```

We can split each sample into subsequences where timesteps will become the number of subsequences, or ```n_seq```, and columns will be the number of time-steps for each subsequence, or ```n_steps```. The number of rows is fixed at 1 as we are working with one-dimensional data. We can reshape the prepared samples into the required structure

```python
# choose a number of time steps
n_steps = 4
# split into samples
X, y = split_sequence(raw_seq, n_steps)
# reshape from [samples, timesteps] into [samples, timesteps, rows, columns, features]
n_features = 1
n_seq = 2
n_steps = 2
X = X.reshape((X.shape[0], n_seq, 1, n_steps, n_features))
```

**<u>Model Definition</u>**

```python
model.add(ConvLSTM2D(filters=64, kernel_size=(1,2), activation='relu', input_shape=(n_seq, 1, n_steps, n_features)))
model.add(Flatten())
```

We  can define the ConvLSTM as a single layer in terms of the number of filters and a two-dimensional kernel size in terms of (rows, columns). As we are working with a one-dimensional series, the number of rows is always fixed to 1 in the kernel.

The output of the model must be flattened before it can be interpreted and a prediction made.

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Univar_Conv.py)

**Sources**
* https://machinelearningmastery.com/how-to-develop-lstm-models-for-time-series-forecasting/