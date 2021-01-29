
### Univariate LSTM Models

Used to model univariate time series forecasting problems. That is a single series of observations and a model is required to learn from past observations to predict the next value in the sequence.

**Note** Each of the models are demonstrated for **one-step** univariate time series forecasting, but can easily be adapted and used as the input part of a model for other types of time series forecasting

### Data Preparation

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

