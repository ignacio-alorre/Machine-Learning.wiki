Multivariate time series data means data where there is more than one observation for each time step.

There are two main models that we may require with multivariate time series data:

* [Multiple Input Series](https://github.com/ignacio-alorre/Machine-Learning/wiki/Multivariate-LSTM-Models#multiple-input-series)
* [Multiple Parallel Series](https://github.com/ignacio-alorre/Machine-Learning/wiki/Multivariate-LSTM-Models#multiple-parallel-series)

### Multiple Input Series

A problem may have two or more parallel (each series has an observation at the same time steps) input time series and an output time series that is dependent on the input time series. 

Then, we can reshape these three arrays of data as a single dataset where **each row is a time step**, and **each column is a separate time series**. This is a standard way of sorting parallel time series in CSV file.

```ptyhon
# define input sequence
in_seq1 = array([10, 20, 30, 40, 50, 60, 70, 80, 90])
in_seq2 = array([15, 25, 35, 45, 55, 65, 75, 85, 95])
out_seq = array([in_seq1[i]+in_seq2[i] for i in range(len(in_seq1))])

# convert to [rows, columns] structure
in_seq1 = in_seq1.reshape((len(in_seq1), 1))
in_seq2 = in_seq2.reshape((len(in_seq2), 1))
out_seq = out_seq.reshape((len(out_seq), 1))
# horizontally stack columns
dataset = hstack((in_seq1, in_seq2, out_seq))
```

The output would be

```python
[[ 10  15  25]
 [ 20  25  45]
 [ 30  35  65]
 [ 40  45  85]
 [ 50  55 105]
 [ 60  65 125]
 [ 70  75 145]
 [ 80  85 165]
 [ 90  95 185]]
```

We must structure this data into samples with input and output elements. An LSTM model needs sufficient context to learn a mapping from an input sequence to an output value. LSTMs can support parallel input time series as separate variables or features. If we chose three input time steps, then the first sample would look as follows:

```python
10, 15
20, 25
30, 35

# Output
65
```

That is the first three time steps of each parallel series are provided as input to the model and the model associates this with the value in the output series at the third time step, in this case 65. We need to take into account that we will have to discard some values from the output time series where we do not have values in the input time series at prior time steps.

Following function will take a dataset as we have defined it with rows for time steps and columns for parallel series and return input/output samples

```python
# split a multivariate sequence into samples
def split_sequences(sequences, n_steps):
	X, y = list(), list()
	for i in range(len(sequences)):
		# find the end of this pattern
		end_ix = i + n_steps
		# check if we are beyond the dataset
		if end_ix > len(sequences):
			break
		# gather input and output parts of the pattern
		seq_x, seq_y = sequences[i:end_ix, :-1], sequences[end_ix-1, -1]
		X.append(seq_x)
		y.append(seq_y)
	return array(X), array(y)
```

* ```X``` component has a 3D structure. The 1st dimension is the number of samples, in this case *7*. 2nd dimension is the number of time steps per sample, in this case *3*. Last dimension specifies the number of parallel time series or the number of variables, in this case *2* (for two parallel series)

The output of the above code would be:

```python
[[10 15][20 25][30 35]] 65
[[20 25][30 35][40 45]] 85
[[30 35][40 45][50 55]] 105
[[40 45][50 55][60 65]] 125
[[50 55][60 65][70 75]] 145
[[60 65][70 75][80 85]] 165
[[70 75][80 85][90 95]] 185
```

Any of the varieties of LSTMs in the previous section can be used, such as Vanilla, Stacked, Bidirectional, CNN or ConvLSTM model. For the example we are selecting Vanilla LSTM.

```python
# define model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(n_steps, n_features)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
```

When making a prediction, the model expects three time steps for two input time series. We can predict the next value in the output series providing the following input value:

```python
80, 85
90, 95
100, 105
```
We would expect the next value in the sequence to be ```100 + 105 (205)```

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Multivar_Vanilla.py)

### Multiple Parallel Series

An alternative time series problem is the case where there are multiple parallel time series and a value must be predicted for each. For example, for a given:

```python
[[ 10  15  25]
 [ 20  25  45]
 [ 30  35  65]
 [ 40  45  85]
 [ 50  55 105]
 [ 60  65 125]
 [ 70  75 145]
 [ 80  85 165]
 [ 90  95 185]]
```

We may want to predict the value for each of the three time series for the next time step. This might be referred to as multivariate forecasting. The data must be split into input/output samples in order to train a model.

Input:

```python
10, 15, 25
20, 25, 45
30, 35, 65
```

Output:

```python
40, 45, 85
```

The function below will split multiple parallel time series with rows for time steps and one series per column into the required input/output shape.

```python
def split_sequences(sequences, n_steps):
	X, y = list(), list()
	for i in range(len(sequences)):
		# find the end of this pattern
		end_ix = i + n_steps
		# check if we are beyond the dataset
		if end_ix > len(sequences)-1:
			break
		# gather input and output parts of the pattern
		seq_x, seq_y = sequences[i:end_ix, :], sequences[end_ix, :]
		X.append(seq_x)
		y.append(seq_y)
	return array(X), array(y)
```

The shape of ```X``` is a 3-dimensional, including the number of samples *6*, the number of time steps chosen per sample *3* and the number of parallel time series or features *3*.

The shape of ```y``` is 2-dimensional, including the number of samples *6* and the number of time variables per sample to be predicted *3*

After running the code above, the output will be:

```python
(6, 3, 3) (6, 3)
 
[[10 15 25][20 25 45][30 35 65]] [40 45 85]
[[20 25 45][30 35 65][40 45 85]] [50 55 105]
[[30 35 65][40 45 85][50 55 105]] [60 65 125]
[[40 45 85][50 55 105][60 65 125]] [70 75 145]
[[50 55 105][60 65 125][70 75 145]] [80 85 165]
[[60 65 125][70 75 145][80 85 165]] [90 95 185]
```

Any of the LSTM varieties used for univariate could be used here. It will be used in this case Stacked LSTM, where the number of time steps and parallel series (features) are specified for the input layer via the ```input_shape``` argument. The number of parallel series is also used in the specification of the number of values to predict by the model in the output layer, again this is three.

```python
# define model
model = Sequential()
model.add(LSTM(100, activation='relu', return_sequences=True, input_shape=(n_steps, n_features)))
model.add(LSTM(100, activation='relu'))
model.add(Dense(n_features))
model.compile(optimizer='adam', loss='mse')
```

We can predict the next value in each of the three parallel series by providing an input of three time steps for each series:

```python
70, 75, 145
80, 85, 165
90, 95, 185
```

We can demonstrate the prediction with

```python
# demonstrate prediction
x_input = array([[70,75,145], [80,85,165], [90,95,185]])
x_input = x_input.reshape((1, n_steps, n_features))
yhat = model.predict(x_input, verbose=0)
```

We would expect the vector output to be:

```python
[100, 105, 205]
```

[Template](https://github.com/ignacio-alorre/Machine-Learning/blob/master/Templates/LSTM/LSTM_Multivar_Multioutput_Stacked.py)

**Sources**

* https://machinelearningmastery.com/how-to-develop-lstm-models-for-time-series-forecasting/ 