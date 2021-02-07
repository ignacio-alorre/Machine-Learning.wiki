A time series forecasting problem that requires a prediction of multiple time steps into the future can be referred to as multi-step time series forecasting. Specifically, these are problems where the forecast horizon or interval is more than one time step. There are two main types of LSTM models that can be used for multi-step forecasting, they are:

* [Data Preparation](https://github.com/ignacio-alorre/Machine-Learning/wiki/LSTM-Multi-Step-Models#data-preparation)
* [Vector Output Model](https://github.com/ignacio-alorre/Machine-Learning/wiki/LSTM-Multi-Step-Models#vector-output-model)
* [Encoder-Decoder Model](https://github.com/ignacio-alorre/Machine-Learning/wiki/LSTM-Multi-Step-Models#encoder-decoder-model)

### 1- Data Preparation

As with one-step forecasting, a time series used for multi-step time series forecasting must be split into samples with input and output components. Both the input and output components will be comprised of multiple time steps and may or may not have the same number of steps. For example, given the univariate time series:

```python
[10, 20, 30, 40, 50, 60, 70, 80, 90]
```

We could use the last three time steps as input and forecast the next two time steps. The first sample would look as follows:

Input:

```python
[10, 20, 30]
```

Output:

```
[40, 50]
```

Function below will split a given univariate time series into samples with a specific number of input and output time steps

```python
# multi-step data preparation
from numpy import array

# split a univariate sequence into samples
def split_sequence(sequence, n_steps_in, n_steps_out):
	X, y = list(), list()
	for i in range(len(sequence)):
		# find the end of this pattern
		end_ix = i + n_steps_in
		out_end_ix = end_ix + n_steps_out
		# check if we are beyond the sequence
		if out_end_ix > len(sequence):
			break
		# gather input and output parts of the pattern
		seq_x, seq_y = sequence[i:end_ix], sequence[end_ix:out_end_ix]
		X.append(seq_x)
		y.append(seq_y)
	return array(X), array(y)
```

Triggering the data preparation step above

```python
# multi-step data preparation
from numpy import array
 
# split a univariate sequence into samples
def split_sequence(sequence, n_steps_in, n_steps_out):
	X, y = list(), list()
	for i in range(len(sequence)):
		# find the end of this pattern
		end_ix = i + n_steps_in
		out_end_ix = end_ix + n_steps_out
		# check if we are beyond the sequence
		if out_end_ix > len(sequence):
			break
		# gather input and output parts of the pattern
		seq_x, seq_y = sequence[i:end_ix], sequence[end_ix:out_end_ix]
		X.append(seq_x)
		y.append(seq_y)
	return array(X), array(y)
 
# define input sequence
raw_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90]
# choose a number of time steps
n_steps_in, n_steps_out = 3, 2
# split into samples
X, y = split_sequence(raw_seq, n_steps_in, n_steps_out)
# summarize the data
for i in range(len(X)):
	print(X[i], y[i])
```

The output will be

```python
[10 20 30] [40 50]
[20 30 40] [50 60]
[30 40 50] [60 70]
[40 50 60] [70 80]
[50 60 70] [80 90]
```

### 2- Vector Output Model

The LSTM can output a vector directly that can be interpreted  as a multi-step forecast. The prepared samples must first be reshaped. The LSTM expects data to have a three-dimensional structure of *samples*, *timesteps*, *features*. In this case we only have one feature so the reshape would be:

```python
# reshape from [samples, timesteps] into [samples, timesteps, features]
n_features = 1
X = X.reshape((X.shape[0], X.shape[1], n_features))
```

With the number of input and output steps specified in the ```n_steps_in``` and ```n_steps_out``` variables, we can define a multi-step time-series forecasting model. In the example below it will be used a Stacked LSTM for multi-step forecasting.

```python
# define model
model = Sequential()
model.add(LSTM(100, activation='relu', return_sequences=True, input_shape=(n_steps_in, n_features)))
model.add(LSTM(100, activation='relu'))
model.add(Dense(n_steps_out))
model.compile(optimizer='adam', loss='mse')
```

The model can make a prediction for a single sample. We can predict the next two steps beyond the end of the dataset by providing the input:

```python
[# demonstrate prediction
x_input = array([70, 80, 90])
x_input = x_input.reshape((1, n_steps_in, n_features))
yhat = model.predict(x_input, verbose=0)
```

We would expect the predicted output to be:

```python
[100, 110]
```

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Univar_Multistep_Stacked.py)

### 3- Encoder-Decoder Model

A model specifically developed for forecasting variable length output sequences is called the [Encoder-Decoder LSTM](https://machinelearningmastery.com/encoder-decoder-long-short-term-memory-networks/). The model was designed for prediction problems where there are both input and output sequences, so-called sequence-to-sequence, or seq2seq problems, such as translating text from one language to another. This model is comprised of two sub-models: the encoder and the decoder. 

The **encoder** is a model responsible for reading and interpreting the input sequence. The output of the encoder is a fixed length vector that represents the model's interpretation of the sequence. The encoder is traditionally a Vanilla LSTM model, although other encoder models can be used such as Stacked, Bidirectional and CNN models.

```python
model.add(LSTM(100, activation='relu', input_shape=(n_steps_in, n_features)))
```

The **decoder** uses the output of the encoder as an input: 

* First, the fixed-length output of the encoder is repeated, once for each required time step in the output sequence.
* This sequence is then provided to an LSTM decoder model. The model must output a value for each value in the output time step, which can be interpreted by a single output model
* We can use the same output layer or layers to make each one-step prediction in the output sequence. This can be achieved by wrapping the output part of the model in a [TimeDistributed wrapper](https://machinelearningmastery.com/timedistributed-layer-for-long-short-term-memory-networks-in-python/)

```python
model.add(RepeatVector(n_steps_out))
model.add(LSTM(100, activation='relu', return_sequences=True))
model.add(TimeDistributed(Dense(1)))
```

The full definition for an Encoder-Decoder model for multi-step time series forecasting would be:

```python
# define model
model = Sequential()
model.add(LSTM(100, activation='relu', input_shape=(n_steps_in, n_features)))
model.add(RepeatVector(n_steps_out))
model.add(LSTM(100, activation='relu', return_sequences=True))
model.add(TimeDistributed(Dense(1)))
model.compile(optimizer='adam', loss='mse')
```

As with other LSTM models, the input data must be reshaped into the expected 3-Dimensional shape of [sample, timesteps, features]

```python
X = X.reshape((X.shape[0], X.shape[1], n_features))
```

In the case of the Encoder-Decoder model, the output (```y```) of the training dataset must also have this shape. This is because the model will predict a given number of time steps with a given number of features for each input sample

```python
y = y.reshape((y.shape[0], y.shape[1], n_features))
```

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Univar_Multistep_EncodDecod.py)


**Sources**

* https://machinelearningmastery.com/how-to-develop-lstm-models-for-time-series-forecasting/