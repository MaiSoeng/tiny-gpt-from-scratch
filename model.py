"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_vocab
def build_vocab(text):
    """Return a sorted list of unique characters in text."""
    # TODO: return a sorted list of every unique character in text
    letter = set(text)
    vocab = sorted(letter)
    return vocab
    pass

# Step 2 - build_stoi
def build_stoi(vocab):
    """Return a dict mapping each character in vocab to its index."""
    # TODO: map each character in vocab to its integer position
    stoi = {char: i for i, char in enumerate(vocab)}
    return stoi
    pass

# Step 3 - build_itos
def build_itos(vocab):
    """Return a dict mapping each index 0..len(vocab)-1 to its character."""
    # TODO: build an int-to-string lookup from the vocab list
    itos = dict(enumerate(vocab))
    return itos
    pass

# Step 4 - encode_char
def encode_char(ch, stoi):
    """Return the integer token id for a single character ch using stoi."""
    # TODO: look up ch in the stoi mapping and return its id
    token_id = stoi[ch]
    return token_id
    pass

# Step 5 - encode_string
def encode_string(text, stoi):
    """Encode a full string into a list of token ids using stoi."""
    # TODO: map each char in text through stoi (via encode_char) into a list of ids
    token_ids = []
    for char in text:
        token_ids.append(encode_char(char, stoi))
    return token_ids
    pass

# Step 6 - decode_int
def decode_int(token_id, itos):
    """Return the single character mapped to token_id by itos."""
    # TODO: look up the character for token_id in the itos dict
    char_id = itos[token_id]
    return char_id
    pass

# Step 7 - decode_ids
def decode_ids(ids, itos):
    """Decode a list of token ids into a string using itos."""
    # TODO: map each id through decode_int and join the characters into one string.
    char_ids = []
    for i in ids:
        char_ids.append(decode_int(i, itos))
    return "".join(char_ids)
    pass

# Step 8 - make_1d_array
import numpy as np

def make_1d_array(values):
    """Create a 1D NumPy array from a Python list of numbers."""
    # TODO: convert the input list into a 1D numpy ndarray
    array = np.array(values)
    return array
    pass

# Step 9 - get_array_shape
import numpy as np

def get_array_shape(arr):
    """Return the shape tuple of a NumPy array."""
    # TODO: return the shape of arr
    shape = np.shape(arr)
    return shape
    pass

# Step 10 - get_array_dtype
import numpy as np

def get_array_dtype(arr):
    """Return the dtype of a NumPy array."""
    # TODO: return the dtype attribute of arr
    return arr.dtype
    pass

# Step 11 - make_2d_zeros
import numpy as np

def make_2d_zeros(rows, cols):
    """Return a 2D NumPy array of zeros with shape (rows, cols)."""
    # TODO: allocate a (rows, cols) array of zeros and return it
    zero_array = np.zeros((rows, cols))
    return zero_array
    pass

# Step 12 - make_2d_random
import numpy as np

def make_2d_random(rows, cols, seed):
    """Return a (rows, cols) array of uniform floats in [0, 1) seeded by `seed`."""
    # TODO: build a seeded RNG and draw a (rows, cols) uniform sample in [0, 1).
    rng = np.random.default_rng(seed)
    arr = rng.random((rows, cols))
    return arr
    pass

# Step 13 - index_element
def index_element(arr, i, j):
    """Return the scalar element at position (i, j) of a 2D array."""
    # TODO: return the value at row i, column j of arr
    num = arr[i][j]
    return num
    pass

# Step 14 - slice_row
import numpy as np

def slice_row(arr, i):
    """Return row i of a 2D array as a 1D view."""
    # TODO: return the i-th row of arr as a 1D array of shape (C,)
    row = arr[i, :]
    return row
    pass

# Step 15 - slice_column
import numpy as np

def slice_column(arr, j):
    """Return column j of a 2D array as a 1D array of length R."""
    # TODO: index into arr to extract the j-th column as a 1D array.
    return arr[:, j]
    pass

# Step 16 - slice_subblock
import numpy as np

def slice_subblock(arr, r0, r1, c0, c1):
    """Return the sub-block arr[r0:r1, c0:c1] of a 2D array."""
    # TODO: return the rectangular sub-block of arr bounded by rows [r0,r1) and cols [c0,c1).
    return arr[r0:r1, c0:c1]
    pass

# Step 17 - elementwise_add
import numpy as np

def elementwise_add(a, b):
    """Return the elementwise sum of two same-shape arrays."""
    # TODO: return a new array whose entries are the pairwise sums of a and b
    return a + b
    pass

# Step 18 - elementwise_multiply
import numpy as np

def elementwise_multiply(a, b):
    """Return the elementwise product of two same-shape arrays."""
    # TODO: compute the elementwise (Hadamard) product of a and b
    return a * b 
    pass

# Step 19 - scalar_broadcast_add
import numpy as np

def scalar_broadcast_add(arr, scalar):
    """Return a new array equal to arr with scalar added to every element."""
    # TODO: add a Python scalar to every element of an array via broadcasting
    return scalar + arr
    pass

# Step 20 - vector_matrix_broadcast_add
import numpy as np

def vector_matrix_broadcast_add(matrix, vector):
    """Add a 1D vector to each row of a 2D matrix via broadcasting."""
    # TODO: return matrix + vector broadcast across rows
    return matrix + vector
    pass

# Step 21 - array_exp
import numpy as np

def array_exp(arr):
    """Return the elementwise exponential of arr."""
    # TODO: apply elementwise exponential to arr and return the result
    return np.exp(arr)
    pass

# Step 22 - array_log
import numpy as np

def array_log(arr):
    """Return the elementwise natural log of arr (assumes arr > 0)."""
    # TODO: apply elementwise natural log to arr and return the result
    return np.log(arr)
    pass

# Step 23 - sum_all
import numpy as np

def sum_all(arr):
    """Return the sum of every element of arr as a scalar."""
    # TODO: collapse every element of arr into a single scalar total
    return np.sum(arr)
    pass

# Step 24 - sum_axis0
import numpy as np

def sum_axis0(arr):
    """Sum a 2D array along axis 0, collapsing rows into a 1D vector of column sums."""
    # TODO: reduce the row dimension of arr so the result has shape (C,).
    return np.sum(arr, axis = 0)
    pass

# Step 25 - sum_axis1
import numpy as np

def sum_axis1(arr):
    """Sum a 2D array along axis 1, returning a 1D array of row sums."""
    # TODO: collapse the column dimension by summing each row
    return np.sum(arr, axis = 1)
    pass

# Step 26 - max_along_axis
import numpy as np

def max_along_axis(arr, axis):
    """Return the maximum of arr along the given axis, with that axis removed."""
    # TODO: compute the maximum value of arr along the given axis
    return np.max(arr, axis)
    pass

# Step 27 - matmul
import numpy as np

def matmul(a, b):
    """Return the matrix product a @ b for 2D arrays a (M,K) and b (K,N)."""
    # TODO: compute the matrix product of a and b
    return a @ b
    pass

# Step 28 - transpose_matrix
def transpose_matrix(arr):
    """Return the transpose of a 2D array."""
    # TODO: return the transpose of arr using the .T attribute
    return arr.T
    pass

# Step 29 - sum_keepdims
import numpy as np

def sum_keepdims(arr, axis):
    """Sum along `axis` while keeping that dimension as size 1."""
    # TODO: sum along the given axis preserving the reduced dim as size 1
    return np.sum(arr, axis, keepdims = True)
    pass

# Step 30 - naive_softmax_1d
import numpy as np

def naive_softmax_1d(logits):
    """Compute softmax of a 1D logits vector via the direct exp/sum formula."""
    # TODO: exponentiate the logits, then divide by their total sum
    logits_exp = array_exp(logits)
    logits_sum = sum_all(logits_exp)
    return logits_exp / logits_sum
    pass

# Step 31 - softmax_overflow_demo
def softmax_overflow_demo(large_value):
    """Show that naive exp overflows on a large logit.

    Return {'naive_exp': float, 'overflowed': bool}.
    """
    # TODO: exponentiate large_value via array_exp and report whether it is inf.
    logits_exp = array_exp(large_value)
    return {
        'naive_exp': float(logits_exp),
        'overflowed': bool(np.isinf(logits_exp))
    }
    pass

# Step 32 - stable_softmax_1d
import numpy as np

def stable_softmax_1d(logits):
    """Numerically stable softmax over a 1D logits vector."""
    # TODO: subtract the max before exponentiating, then normalize.
    before_exp = logits - max_along_axis(logits, axis = 0)
    return array_exp(before_exp) / sum_all(array_exp(before_exp))
    pass

# Step 33 - stable_softmax_2d_rowwise
import numpy as np

def stable_softmax_2d_rowwise(logits):
    """Row-wise numerically stable softmax of a 2D logits array."""
    # TODO: turn each row of logits into a probability distribution without overflowing
    trans_logits = logits - max_along_axis(logits, axis = -1).reshape(-1, 1)
    exp_logits = array_exp(trans_logits)
    sum_logits = sum_keepdims(exp_logits, axis = -1)
    return exp_logits / sum_logits
    pass

# Step 34 - read_text_file
def read_text_file(text_blob):
    """Return text_blob unchanged after validating it is a non-empty string."""
    # TODO: validate that text_blob is a non-empty str and return it as the corpus string
    if text_blob == '':
        raise ValueError
    if not isinstance(text_blob, str):
        raise TypeError
    else:
        return text_blob
    pass

# Step 35 - encode_corpus_to_int_array
def encode_corpus_to_int_array(text, stoi):
    """Convert the corpus string into a 1D NumPy int64 array of token ids."""
    # TODO: map every character in text through stoi and return as a 1D int64 array
    arr_list = encode_string(text, stoi)
    return np.array(arr_list, dtype = np.int64)
    pass

# Step 36 - pick_split_point
def pick_split_point(n, train_frac):
    """Return integer split index so data[:idx] is train and data[idx:] is val."""
    # TODO: compute the integer split index from n and train_frac
    return int(n * train_frac)
    pass

# Step 37 - slice_train_and_val
def slice_train_and_val(data, split_idx):
    """Split a 1D token-id array into (train, val) at split_idx."""
    # TODO: return (data[:split_idx], data[split_idx:])
    train = data[:split_idx]
    val = data[split_idx:]
    return train, val
    pass

# Step 38 - pick_block_size
def pick_block_size(default_size):
    """Return the context length (block_size) for training windows."""
    # TODO: return an integer block size, at least 1, derived from default_size
    if default_size < 1:
        return 1
    else:
        return default_size
    pass

# Step 39 - slice_x_at_offset
import numpy as np

def slice_x_at_offset(data, i, block_size):
    """Return the input window data[i : i + block_size]."""
    # TODO: extract a single input window of length block_size starting at index i
    return data[i : i + block_size]
    pass

# Step 40 - slice_y_at_offset
import numpy as np

def slice_y_at_offset(data, i, block_size):
    """Return the target window of length block_size starting at i+1."""
    # TODO: extract the target window Y = data[i+1 : i+1+block_size] shifted by one.
    return data[i+1:i+1+block_size]
    pass

# Step 41 - sample_random_batch_offsets
def sample_random_batch_offsets(data_len, block_size, batch_size, rng):
    """Sample batch_size random valid starting offsets for (block_size+1)-windows."""
    # TODO: sample batch_size offsets in the valid range for a (block_size+1)-window.
    return rng.integers(
        low = 0,
        high = data_len - block_size,
        size = batch_size,
    )
    pass

# Step 42 - stack_x_batch
import numpy as np

def stack_x_batch(data, offsets, block_size):
    """Stack per-offset X windows into a 2D batch matrix of shape (B, block_size)."""
    # TODO: for each offset, take a length-block_size slice of data and stack them as rows
    row = []
    for i in offsets:
        row.append(data[i:i+block_size])
    return np.stack(row, axis = 0)
    pass

# Step 43 - stack_y_batch
import numpy as np

def stack_y_batch(data, offsets, block_size):
    """Stack per-offset Y windows into a 2D (B, block_size) target matrix."""
    # TODO: for each offset, take the length-block_size slice starting at i+1 and stack rows
    col = []
    for i in offsets:
        col.append(data[i+1:i+1+block_size])
    return np.stack(col, axis = 0)
    pass

# Step 44 - get_batch
def get_batch(data, block_size, batch_size, rng):
    # TODO: package one training batch (X, Y) of shape (batch_size, block_size) from data using rng.
    offsets = sample_random_batch_offsets(len(data), block_size, batch_size, rng)
    X = stack_x_batch(data, offsets, block_size)
    Y = stack_y_batch(data, offsets, block_size)
    return X, Y
    pass

# Step 45 - allocate_count_matrix
import numpy as np

def allocate_count_matrix(vocab_size):
    """Allocate a (V, V) integer zero matrix for bigram counts."""
    # TODO: return a (vocab_size, vocab_size) integer array of zeros.
    float_zeros = make_2d_zeros(vocab_size, vocab_size)
    return float_zeros.astype(np.int_)
    pass

# Step 46 - loop_fill_counts
import numpy as np

def loop_fill_counts(n_matrix, data):
    """Increment n_matrix[curr, next] for every consecutive pair in data."""
    # TODO: walk consecutive (current, next) pairs in data and add 1 to the matching cell
    for i in range(len(data) - 1):
        current_token = data[i]
        next_token = data[i + 1]
        n_matrix[current_token, next_token] += 1

    return n_matrix
    pass

# Step 47 - vectorize_counts_add_at
import numpy as np

def vectorize_counts_add_at(vocab_size, data):
    """Build (V, V) bigram counts from a 1D id array using vectorized scatter-add."""
    # TODO: allocate counts, then scatter-add 1 at each (data[:-1], data[1:]) pair
    counts = allocate_count_matrix(vocab_size)
    np.add.at(counts, (data[:-1], data[1:]), 1)
    return counts
    pass

# Step 48 - add_one_smoothing
import numpy as np

def add_one_smoothing(n_matrix):
    """Return n_matrix with every entry incremented by 1 (Laplace smoothing)."""
    # TODO: apply +1 Laplace smoothing to the bigram count matrix
    return n_matrix + 1
    pass

# Step 49 - row_sums_of_counts
def row_sums_of_counts(n_matrix):
    """Return per-row sums of n_matrix with shape (V, 1)."""
    # TODO: compute per-row sums of the count matrix as a column vector for normalization.
    return sum_keepdims(n_matrix, axis = 1)
    pass

# Step 50 - normalize_counts_to_probs
def normalize_counts_to_probs(n_matrix):
    """Normalize a (V, V) count matrix into a row-stochastic probability matrix."""
    # TODO: divide each row of n_matrix by its row sum to produce probabilities
    return n_matrix / row_sums_of_counts(n_matrix)
    pass

# Step 51 - sample_next_token
def sample_next_token(p_matrix, current_id, rng):
    """Sample the next token id from P[current_id] using rng."""
    # TODO: draw one categorical sample from the row of p_matrix at current_id
    probabilities = p_matrix[current_id]
    vocab_size = len(probabilities)
    return int(rng.choice(vocab_size, p = probabilities))
    pass

# Step 52 - generate_sequence
def generate_sequence(p_matrix, start_id, length, rng):
    """Autoregressively sample `length` token ids from a bigram matrix, starting with `start_id`."""
    # TODO: build a length-L int array starting at start_id, then sample each next id from p_matrix
    sequence = [start_id]

    for _ in range(length - 1):
        current_id = sequence[-1] # get the last id from the sequence
        next_id = sample_next_token(p_matrix, current_id, rng)
        sequence.append(next_id)
    
    return np.array(sequence, dtype = np.int64)
    pass

# Step 53 - decode_generated_sequence
def decode_generated_sequence(ids, itos):
    """Decode a generated 1D array/list of token ids into a string via itos."""
    # TODO: turn ids into a readable string using itos
    string = []

    for i in ids:
        string.append(itos[i])
    return "".join(string)
    pass

# Step 54 - log_prob_of_pair
def log_prob_of_pair(p_matrix, current_id, next_id):
    """Return the log probability of a single (current, next) bigram."""
    # TODO: pick out P[current_id, next_id] and return its natural log
    num = index_element(p_matrix, current_id, next_id)
    return array_log(num)
    pass

# Step 55 - sum_negative_log_probs
def sum_negative_log_probs(p_matrix, data):
    # TODO: sum the negative log probabilities of all consecutive bigrams in data
    logits = []
    for i in range(len(data) - 1):
        logits.append(log_prob_of_pair(p_matrix, data[i], data[i + 1]))

    return -np.sum(logits)
    pass

# Step 56 - average_nll
def average_nll(p_matrix, data):
    # TODO: return mean negative log likelihood per bigram over consecutive pairs in data.
    probs = sum_negative_log_probs(p_matrix, data)
    return probs / (len(data) - 1)
    pass

# Step 57 - initialize_w_random
import numpy as np

def initialize_w_random(vocab_size, rng):
    """Return a (vocab_size, vocab_size) float64 matrix of N(0,1) samples drawn from rng."""
    # TODO: sample a (vocab_size, vocab_size) array of standard normal values using rng
    return rng.standard_normal([vocab_size, vocab_size])
    pass

# Step 58 - scale_w_small
import numpy as np

def scale_w_small(w_matrix, scale):
    """Return w_matrix scaled by the given small factor."""
    # TODO: return a new array equal to w_matrix multiplied by scale
    return w_matrix * scale
    pass

# Step 59 - one_hot_encode_batch
import numpy as np

def one_hot_encode_batch(ids, vocab_size):
    """Convert a 1D array of token ids into a (N, vocab_size) one-hot matrix."""
    # TODO: allocate an (N, vocab_size) zero matrix and set one 1 per row at ids[i]
    matrix = make_2d_zeros(len(ids), vocab_size)
    
    for i in range(len(ids)):
        j = ids[i]
        matrix[i, j] = 1
    
    return matrix
    pass

# Step 60 - forward_logits_onehot
def forward_logits_onehot(onehot, w_matrix):
    # TODO: compute logits for the neural bigram model as the matrix product of one-hot inputs and W.
    return matmul(onehot, w_matrix)
    pass

# Step 61 - observe_lookup_equivalence
import numpy as np

def observe_lookup_equivalence(w, ids):
    """Show that one-hot @ W equals W[ids] for a small example.
    Returns a dict with keys 'onehot_result' and 'index_result'.
    """
    # TODO: compute logits two ways and return both in a dict
    one_hot = one_hot_encode_batch(ids, w.shape[0])
    result_logits1 = one_hot @ w
    result_logits2 = w[ids]
    
    return {
        'onehot_result': result_logits1,
        'index_result': result_logits2
    }
    pass

# Step 62 - forward_logits_lookup
def forward_logits_lookup(w, ids):
    """Return logits (B, V) by gathering rows of w at positions ids."""
    # TODO: return the logits for a batch of token ids by direct row lookup into W.
    return w[ids]
    pass

# Step 63 - logits_to_probs_rowwise
def logits_to_probs_rowwise(logits):
    # TODO: convert a (B, V) logits matrix into a row-wise probability matrix
    return stable_softmax_2d_rowwise(logits)
    pass

# Step 64 - gather_correct_token_probs
def gather_correct_token_probs(probs, targets):
    """Return probs[i, targets[i]] for each i, shape (B,)."""
    # TODO: pick out the probability assigned to the correct next token for each batch row
    token_probs = []
    for i in range(len(targets)):
        token_probs.append(probs[i, targets[i]])
    return np.array(token_probs)
    pass

# Step 65 - cross_entropy_loss
import numpy as np

def cross_entropy_loss(probs, targets):
    """Mean negative log-likelihood over a batch."""
    # TODO: gather correct-token probs, take log, average the negatives
    token_probs = gather_correct_token_probs(probs, targets)
    log_probs = array_log(token_probs)
    return -np.mean(log_probs)
    pass

# Step 66 - derive_dlogits_on_paper
def derive_dlogits_on_paper():
    """Return a string summarizing the derivation of dL/dlogits for mean cross-entropy."""
    # TODO: return a short written derivation ending in dL/dlogits = (probs - onehot(targets)) / B
    return (
        "For one example, L = -log(p_target), with probs = softmax(logits). "
        "Differentiating gives probs - onehot(targets). "
        "Averaging over B examples gives "
        "dL/dlogits = (probs - onehot(targets)) / B"
    )
    pass

# Step 67 - compute_dlogits
def compute_dlogits(probs, targets):
    """Gradient of mean cross-entropy w.r.t. logits. probs: (B,V), targets: (B,)."""
    # TODO: return dL/dlogits of shape (B, V) averaged over the batch.
    one_hot = one_hot_encode_batch(targets, probs.shape[1])
    return (probs - one_hot) / len(targets)
    pass

# Step 68 - derive_dw_on_paper
def derive_dw_on_paper():
    """Return a short written derivation of dL/dW for the lookup-as-matmul forward."""
    return """Forward: logits = onehot(ids) @ W, equivalently logits[b] = W[ids[b]].
Shapes: ids (B,), onehot O (B, V), W (V, D), logits (B, D), dlogits (B, D).
Chain rule: dL/dW = O.T @ dlogits, shape (V, D).
Since O has a single 1 per row at column ids[b], O.T @ dlogits sums rows of dlogits into rows of dW.
Row v of dW equals the sum of dlogits[b] over all b with ids[b] == v.
Implementation: scatter-add dlogits rows into dW at indices ids."""
    # TODO: return a fixed multi-line string describing the scatter-add gradient.

# Step 69 - compute_dw_scatter_add
import numpy as np

def compute_dw_scatter_add(ids, dlogits, vocab_size):
    """Scatter-add dlogits rows into dW at positions given by ids."""
    # TODO: build a (vocab_size, vocab_size) dW and accumulate dlogits[b] into row ids[b].
    dW = np.zeros((vocab_size, dlogits.shape[1]), dtype=float)
    np.add.at(dW, ids, dlogits)
    return dW
    pass

# Step 70 - sgd_update_w
import numpy as np

def sgd_update_w(w, dw, learning_rate):
    """Apply one SGD step: return w - learning_rate * dw as a new array."""
    # TODO: subtract the scaled gradient from the weights and return the new matrix
    return w - learning_rate * dw
    pass

# Step 71 - run_one_training_step
def run_one_training_step(w, ids, targets, learning_rate):
    """Run forward, loss, backward, and SGD update once. Return {'w': new_w, 'loss': float}."""
    # TODO: chain the upstream forward/loss/backward/update helpers into one step
    logits = forward_logits_lookup(w, ids)
    probs = logits_to_probs_rowwise(logits)
    entropy_loss = cross_entropy_loss(probs, targets)
    dlogits = compute_dlogits(probs, targets)
    dW = compute_dw_scatter_add(ids, dlogits, dlogits.shape[1])
    new_w = sgd_update_w(w, dW, learning_rate)
    return {'w': new_w, 'loss': entropy_loss}
    pass

# Step 72 - train_neural_bigram_loop
def train_neural_bigram_loop(w, data, block_size, batch_size, learning_rate, num_steps, log_every):
    """Run the neural bigram training loop and return {'w', 'loss_history'}."""
    # TODO: repeatedly sample a batch, run one training step, and log loss every log_every steps
    rng = np.random.default_rng()

    loss_history = []
    for step in range(num_steps):
        ids, targets = get_batch(data, block_size, batch_size, rng)
        # flatten to one dimension
        ids = np.asarray(ids).reshape(-1)
        targets = np.asarray(targets).reshape(-1)


        result = run_one_training_step(w, ids, targets, learning_rate)
        w = result['w']
        loss = result['loss']
        
        if step % log_every == 0:
            loss_history.append(loss)

    return {
        'w': w,
        'loss_history': loss_history
    }
    pass

# Step 73 - sample_from_neural_bigram
def sample_from_neural_bigram(w, start_id, num_tokens, itos):
    """Generate a string by repeatedly sampling from softmax of W[id]."""
    # TODO: starting from start_id, sample num_tokens new ids and decode the full sequence...
    current_id = start_id
    generate_ids = [start_id]
    rng = np.random.default_rng()

    for _ in range(num_tokens):
        # the dimension is (1, len(logits))
        logits = forward_logits_lookup(w, np.array([current_id]))
        # calculate probabilities and get one row
        probs = logits_to_probs_rowwise(logits)[0]
        next_id = int(rng.choice(len(probs), p = probs))
        generate_ids.append(next_id)
        current_id = next_id

    string = decode_ids(generate_ids, itos)
    return string
    
    pass

# Step 74 - linear_forward
def linear_forward(x, w):
    # TODO: compute Y = X @ W and return {'y': Y, 'cache': {'x': x, 'w': w}}.
    Y = matmul(x, w)
    return {
        'y': Y,
        'cache': {'x': x, 'w': w}
    }
    pass

# Step 75 - derive_dx_on_paper
def derive_dx_on_paper():
    """Return notes deriving dL/dX = dY @ W.T for Y = X @ W."""
    # TODO: return a multi-line string with the derivation and shape check
    return (
        "Y = X @ W\n"
        "dL/dX = dY @ W.T\n"
        "shapes: X (B, In), W (In, Out), dY (B, Out) -> dL/dX (B, In)"
    )
    
    pass

# Step 76 - derive_linear_dw_on_paper
def derive_linear_dw_on_paper():
    """Return a string with the derivation of dL/dW for Y = X @ W."""
    # TODO: return notes that include the final identity dL/dW = X.T @ dY
    return (
        "Forward: Y = X @ W.\n"
        "Shapes: X (N, D_in), W (D_in, D_out), Y (N, D_out).\n"
        "Let dY = dL/dY be the upstream gradient.\n"
        "Elementwise: Y[n, j] = sum_k X[n, k] * W[k, j].\n"
        "By the chain rule: dL/dW[k, j] = sum_n X[n, k] * dY[n, j].\n"
        "Therefore, dL/dW = X.T @ dY.\n"
        "Shape check: (D_in, N) @ (N, D_out) = (D_in, D_out), matching W."
    )
    pass

# Step 77 - linear_backward_dx
def linear_backward_dx(dy, cache):
    # TODO: compute the gradient of the loss w.r.t. the linear layer input X given dy and cache
    x = cache['x']
    w = cache['w']
    y = matmul(x, w)
    wT = transpose_matrix(w)
    dx = matmul(dy, wT)
    return dx
    pass

# Step 78 - linear_backward_dw
def linear_backward_dw(dy, cache):
    """Return dL/dW for a linear layer Y = X @ W."""
    # TODO: compute the weight gradient using x from cache and the upstream dy
    x = cache['x']
    w = cache['w']
    y = matmul(x, w)
    xT = transpose_matrix(x)
    dw = matmul(xT, dy)
    return dw
    pass

# Step 79 - bias_add_forward
def bias_add_forward(x, b):
    """Add bias vector b (D,) to every row of x (B, D).

    Returns {'y': ndarray (B, D), 'cache': {'b_shape': tuple}}.
    """
    # TODO: add b to each row of x and cache b's shape for the backward pass
    y = x + b
    return {'y': y, 'cache': {'b_shape': b.shape}}
    pass

# Step 80 - bias_add_backward_db
def bias_add_backward_db(dy, cache):
    """Compute db from upstream gradient dy for y = x + b."""
    # TODO: sum the upstream gradient over the batch dimension to get db of shape (D,)
    dy_sum = sum_axis0(dy)
    return dy_sum
    pass

# Step 81 - relu_forward
def relu_forward(x):
    """Apply elementwise ReLU and cache the input for backward.

    Returns a dict with keys 'y' (activated array) and 'cache' (dict with 'x').
    """
    # TODO: apply elementwise ReLU and cache the input for backward.
    activated_x = np.maximum(0, x)
    return {
        'y': activated_x,
        'cache': {'x': x}
    }
    pass

# Step 82 - relu_backward
def relu_backward(dy, cache):
    """Backward pass for ReLU. cache['x'] holds the original input."""
    # TODO: return dx with gradient zeroed where the cached input was non-positive.
    x = cache['x']
    mask = x > 0
    return dy * mask
    pass

# Step 83 - softmax_cross_entropy_backward
def softmax_cross_entropy_backward(probs, targets):
    """Return dL/dlogits for mean cross-entropy with softmax probs."""
    # TODO: produce the (B, V) gradient of mean cross-entropy w.r.t. logits.
    return compute_dlogits(probs, targets)
    pass

# Step 84 - layernorm_forward_mean
import numpy as np

def layernorm_forward_mean(x):
    """Return the per-row mean of x with shape (B, 1)."""
    # TODO: compute the per-row mean of x, preserving the reduced axis as size 1
    return sum_keepdims(x, axis = -1) / x.shape[-1]
    pass

# Step 85 - layernorm_forward_variance
import numpy as np

def layernorm_forward_variance(x, mean):
    """Compute the per-row (biased) variance of x given its per-row mean.

    Args:
        x: ndarray of shape (B, D).
        mean: ndarray of shape (B, 1), the per-row mean of x.

    Returns:
        var: ndarray of shape (B, 1), the per-row variance.
    """
    # TODO: compute per-row variance using mean and return a (B, 1) array
    variance = (x - mean) ** 2 / x.shape[-1]
    return sum_keepdims(variance, axis = -1)
    pass

# Step 86 - layernorm_forward_normalize
import numpy as np

def layernorm_forward_normalize(x, mean, var, eps):
    """Normalize each row of x to zero mean and unit variance."""
    # TODO: subtract the per-row mean and divide by sqrt(var + eps)
    return (x - mean) / np.sqrt(var + eps)
    pass

# Step 87 - layernorm_forward_affine
def layernorm_forward_affine(x, gamma, beta, eps):
    """Run LayerNorm forward over rows of x with affine params gamma, beta."""
    # TODO: normalize each row to zero mean / unit variance, then apply gamma and beta.
    mean = layernorm_forward_mean(x)
    var = layernorm_forward_variance(x, mean)
    x_hat = layernorm_forward_normalize(x, mean, var, eps)
    y = vector_matrix_broadcast_add(elementwise_multiply(gamma, x_hat), beta)

    return {
        'y': y,
        'cache': {'x': x, 'x_hat': x_hat, 'mean': mean,
        'var': var, 'gamma': gamma, 'eps': eps}
    }
    pass

# Step 88 - layernorm_backward_subtract_mean
import numpy as np

def layernorm_backward_subtract_mean(dy, cache):
    """Gradient through y = x - mean(x, axis=1, keepdims=True).

    dy: (B, D) upstream gradient w.r.t. the centered output.
    cache: dict with keys 'x' (B, D) and 'mean' (B,).
    Returns dx of shape (B, D).
    """
    # TODO: compute the gradient contribution of the subtract-mean op
    return dy - np.mean(dy, axis=1, keepdims=True)
    pass

# Step 89 - layernorm_backward_divide_std
def layernorm_backward_divide_std(dy, cache):
    """Propagate dy through the divide-by-std step of LayerNorm."""
    # TODO: propagate the upstream gradient through the divide-by-std step of LayerNorm
    eps = cache['eps']
    var = cache['var']

    return dy / np.sqrt(var + eps) 
    pass

# Step 90 - layernorm_backward_full
import numpy as np

def layernorm_backward_full(dy, cache):
    """Full LayerNorm backward. Return {'dx', 'dgamma', 'dbeta'}."""
    # TODO: chain rule back through affine, divide-by-std, and subtract-mean.
    # get value from previous steps
    x_hat = cache['x_hat']
    gamma = cache['gamma']
    var = cache['var']
    eps = cache['eps']
    
    # calculate the value
    std = np.sqrt(var + eps).reshape(-1, 1)
    g = dy * gamma
    D = dy.shape[1]

    dbeta = np.sum(dy, axis=0)
    dgamma = np.sum(dy * x_hat, axis=0)

    sum_g = np.sum(g, axis=1, keepdims=True)
    sum_x_hat_g = np.sum(g * x_hat, axis=1, keepdims=True)
    dx = (D * g - sum_g - x_hat * sum_x_hat_g) / (D * std)

    return {
        'dx': dx,
        'dbeta': dbeta,
        'dgamma': dgamma
    }

    pass

# Step 91 - layernorm_backward_implementation
def layernorm_backward_implementation(d_out, cache):
    # TODO: return {'dx', 'dgamma', 'dbeta'} gradients for LayerNorm given d_out and the forward cache.
    return layernorm_backward_full(d_out, cache)
    pass

# Step 92 - create_token_embedding
def create_token_embedding(vocab_size, d_model, scale=0.02):
    """Initialize the token embedding matrix E of shape (vocab_size, d_model)."""
    # TODO: return a (vocab_size, d_model) array of small random values controlled by scale
    samples = np.random.randn(vocab_size, d_model)
    return scale_w_small(samples, scale)
    pass

# Step 93 - token_embedding_forward
def token_embedding_forward(token_ids, embedding_matrix):
    """Look up token embeddings for a batch of integer token ids.

    Inputs:
        token_ids: ndarray of shape (B, T), dtype int
        embedding_matrix: ndarray of shape (V, d_model)
    Returns:
        out: ndarray of shape (B, T, d_model)
        cache: dict with keys 'token_ids', 'vocab_size'
    """
    # TODO: look up the embedding row for each token id and build the cache
    out = embedding_matrix[token_ids]
    cache = {'vocab_size': len(embedding_matrix), 'token_ids': token_ids}
    
    return out, cache
    pass

# Step 94 - token_embedding_backward
import numpy as np

def token_embedding_backward(d_out, cache):
    # TODO: scatter-add d_out into a (vocab_size, d_model) dE using cache['token_ids'].
    token_ids = cache['token_ids']
    vocab = cache['vocab_size']
    d_model = d_out.shape[-1]
    dE = np.zeros((vocab, d_model))
    
    np.add.at(dE, token_ids, d_out)
    return dE

    pass

# Step 95 - create_positional_embedding
def create_positional_embedding(block_size, d_model, scale=0.02):
    """Initialize the learned positional embedding matrix P of shape (block_size, d_model)."""
    # TODO: build a (block_size, d_model) matrix of small random values scaled by `scale`
    matrix = make_2d_random(block_size, d_model, seed=None)
    return scale_w_small(matrix, scale)
    pass

# Step 96 - slice_positional_embedding
import numpy as np

def slice_positional_embedding(positional_matrix, seq_len):
    """Return the first seq_len rows of the positional embedding matrix."""
    # TODO: return the leading seq_len rows of positional_matrix as a (seq_len, d_model) array.
    return slice_subblock(positional_matrix, 0, seq_len, 0, positional_matrix.shape[-1])
    pass

# Step 97 - add_token_and_positional_embeddings
def add_token_and_positional_embeddings(token_emb, pos_emb):
    """Sum token embeddings (B,T,d_model) and positional embeddings (T,d_model)."""
    # TODO: combine token and positional embeddings into a single (B,T,d_model) tensor
    return elementwise_add(token_emb, pos_emb)
    pass

# Step 98 - embedding_sum_backward
def embedding_sum_backward(d_out):
    """Backprop through H = token_emb + pos_emb (with broadcasting over batch)."""
    # TODO: route d_out to both branches, reducing over the batch axis for pos_emb.
    d_pos_emb = sum_axis0(d_out)
    return {
        'd_token_emb': d_out,
        'd_pos_emb': d_pos_emb,
    }
    pass

# Step 99 - create_qkv_projections
def create_qkv_projections(d_model, d_head, scale=0.02):
    # TODO: return a dict with 'Wq','Wk','Wv', each of shape (d_model, d_head)
    Wq = make_2d_random(d_model, d_head, seed=0)
    Wk = make_2d_random(d_model, d_head, seed=1)
    Wv = make_2d_random(d_model, d_head, seed=2)
    return {
        'Wq': scale_w_small(Wq, scale),
        'Wk': scale_w_small(Wk, scale),
        'Wv': scale_w_small(Wv, scale)
    }
    pass

# Step 100 - compute_query
import numpy as np

def compute_query(x, w_q):
    """Project x (B, T, d_model) into queries Q (B, T, d_head) using w_q."""
    # TODO: project x into the query space using w_q
    return matmul(x, w_q)
    pass

# Step 101 - compute_key
def compute_key(x, w_k):
    """Project x through Wk to get keys K of shape (B, T, d_head)."""
    # TODO: project the (B, T, d_model) input through w_k to produce (B, T, d_head) keys.
    return matmul(x, w_k)
    pass

# Step 102 - compute_value
def compute_value(x, w_v):
    # TODO: project x of shape (B, T, d_model) by w_v of shape (d_model, d_head)
    return matmul(x, w_v)
    pass

# Step 103 - compute_attention_scores
import numpy as np

def compute_attention_scores(q, k):
    """Return raw attention scores Q @ K^T with shape (B, T, T)."""
    # TODO: compute raw attention scores Q @ K^T per batch element
    k_reshape = np.swapaxes(k, -1, 1)
    return matmul(q, k_reshape)
    pass

# Step 104 - scale_attention_scores
import numpy as np

def scale_attention_scores(scores, d_head):
    """Rescale (B, T, T) attention scores by a function of d_head."""
    # TODO: rescale the scores so their variance does not grow with d_head.
    return scores / np.sqrt(d_head)
    pass

# Step 105 - build_causal_mask
import numpy as np

def build_causal_mask(seq_len):
    """Return a (seq_len, seq_len) boolean lower-triangular mask."""
    # TODO: build a (T, T) boolean mask where True marks allowed (query, key) pairs
    tri = np.tri(seq_len, seq_len, k=0)
    return np.ma.make_mask(tri)
    pass

# Step 106 - apply_causal_mask
import numpy as np

def apply_causal_mask(scaled_scores, causal_mask):
    """Replace future positions in scaled_scores with -inf using causal_mask."""
    # TODO: return a (B,T,T) array where positions with causal_mask False are -inf...
    return np.where(causal_mask, scaled_scores, -np.inf)
    pass

# Step 107 - softmax_attention_weights
import numpy as np

def softmax_attention_weights(masked_scores):
    """Row-wise stable softmax over the last axis of (B, T, T) scores."""
    # TODO: apply numerically stable softmax along the last axis of masked_scores
    trans_scores = masked_scores - np.max(masked_scores, axis=-1, keepdims=True)
    exp_scores = np.exp(trans_scores)
    softmax_scores = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    return softmax_scores
    pass

# Step 108 - attention_weighted_values
import numpy as np

def attention_weighted_values(attn, v):
    """Combine attention weights with values: out = attn @ V.

    attn: (B, T, T) softmaxed attention weights
    v:    (B, T, d_head) value vectors
    returns: (B, T, d_head)
    """
    # TODO: mix the value vectors using the attention weights
    return matmul(attn, v)
    pass

# Step 109 - apply_output_projection
import numpy as np

def apply_output_projection(attn_out, w_o):
    """Project attention output (B,T,d_head) through Wo (d_head,d_model)."""
    # TODO: return attn_out projected through w_o to shape (B, T, d_model)
    return matmul(attn_out, w_o)
    pass

# Step 110 - output_projection_backward
def output_projection_backward(d_proj, cache):
    """Backprop through proj = attn_out @ w_o. Return {'d_attn_out', 'dw_o'}."""
    # TODO: backprop through proj = attn_out @ w_o, return gradients for attn_out and w_o
    attn_out = cache['attn_out']
    w_o = cache['w_o']

    attn_flat = attn_out.reshape(-1, attn_out.shape[-1])
    grad_flat = d_proj.reshape(-1, d_proj.shape[-1])
    
    return {
        'd_attn_out': matmul(d_proj, transpose_matrix(w_o)),
        'dw_o': matmul(transpose_matrix(attn_flat), grad_flat)
    }
    pass

# Step 111 - attention_value_backward
import numpy as np

def attention_value_backward(d_attn_out, cache):
    """Backprop through out = attn @ V.

    d_attn_out: (B, T, d_head) upstream gradient w.r.t. attention output.
    cache: dict with 'attn' of shape (B, T, T) and 'v' of shape (B, T, d_head).
    Returns dict with 'd_attn' (B, T, T) and 'd_v' (B, T, d_head).
    """
    # TODO: backprop through out = attn @ V to obtain gradients for attn and V.
    attn = cache['attn']
    v = cache['v']

    trans_v = np.transpose(v, (0, 2, 1))
    d_attn = d_attn_out @ trans_v
    trans_attn = np.transpose(attn, (0, 2, 1))
    d_v = trans_attn @ d_attn_out 

    return {
        'd_attn': d_attn,
        'd_v': d_v
    }
    pass

# Step 112 - masked_softmax_backward
import numpy as np

def masked_softmax_backward(d_attn, cache):
    """Backprop through the masked row-wise softmax.

    d_attn: ndarray of shape (B, T, T) -- gradient w.r.t. attention weights.
    cache: dict with 'attn' (B,T,T) and 'causal_mask' (T,T) boolean.
    Returns d_masked_scores of shape (B, T, T).
    """
    # TODO: propagate the softmax Jacobian per row and zero out masked positions.
    attn = cache['attn']
    causal_mask = cache['causal_mask']

    p = attn
    d_masked_attn = np.where(causal_mask, d_attn, 0.0)
    d_masked_scores = p * (d_masked_attn - np.sum((p * d_masked_attn), axis=-1, keepdims=True))
    
    return np.where(causal_mask, d_masked_scores, 0.0)
    pass

# Step 113 - scale_scores_backward
import numpy as np

def scale_scores_backward(d_scaled_scores, d_head):
    """Backprop through the 1/sqrt(d_head) attention score scaling."""
    # TODO: propagate d_scaled_scores back through the sqrt(d_head) scaling
    return d_scaled_scores / np.sqrt(d_head)
    pass

# Step 114 - qk_scores_backward
import numpy as np

def qk_scores_backward(d_scores, cache):
    """Backprop through scores = Q @ K^T.

    d_scores: (B, T, T)
    cache: dict with 'q' and 'k', each (B, T, d_head)
    returns: {'d_q': (B, T, d_head), 'd_k': (B, T, d_head)}
    """
    # TODO: backprop scores = Q @ K^T to obtain gradients for Q and K
    q = cache['q']
    k = cache['k']

    d_q = matmul(d_scores, k)
    d_k = matmul(np.swapaxes(d_scores, -1, -2), q)

    return {
        'd_q': d_q,
        'd_k': d_k
    }
    pass

# Step 115 - qkv_projection_backward
def qkv_projection_backward(d_q, d_k, d_v, cache):
    # TODO: backprop through Q=x@Wq, K=x@Wk, V=x@Wv to get dx and dw_q, dw_k, dw_v.
    x = cache['x']
    w_q = cache['w_q']
    w_k = cache['w_k']
    w_v = cache['w_v']

    dx_q = d_q @ np.swapaxes(w_q, -1, -2)
    dx_k = d_k @ np.swapaxes(w_k, -1, -2)
    dx_v = d_v @ np.swapaxes(w_v, -1, -2)

    dx = dx_q + dx_k + dx_v

    x_flat = x.reshape(-1, x.shape[-1])
    dq_flat = d_q.reshape(-1, d_q.shape[-1])
    dk_flat = d_k.reshape(-1, d_k.shape[-1])
    dv_flat = d_v.reshape(-1, d_v.shape[-1])

    return {
        'dx': dx,
        'dw_q': x_flat.T @ dq_flat,
        'dw_k': x_flat.T @ dk_flat,
        'dw_v': x_flat.T @ dv_flat
    }

    pass

# Step 116 - choose_attention_head_config
def choose_attention_head_config(d_model, n_heads):
    """Return a config dict {'n_heads', 'd_head', 'd_model'} for multi-head attention."""
    # TODO: split d_model into n_heads equal-sized d_head chunks and return the config dict
    if d_model % n_heads == 0:
        d_head = int(d_model / n_heads)
    else:
        raise(ValueError)

    return {
        'n_heads': n_heads,
        'd_head': d_head,
        'd_model': d_model
    }
    pass

# Step 117 - create_multihead_qkv_projections
def create_multihead_qkv_projections(d_model, scale=0.02):
    """Initialize Wq, Wk, Wv as (d_model, d_model) matrices for multi-head attention."""
    # TODO: build a dict with keys 'Wq', 'Wk', 'Wv', each a scaled (d_model, d_model) random matrix
    Wq_ori = make_2d_random(d_model, d_model, 0)
    Wk_ori = make_2d_random(d_model, d_model, 1)
    Wv_ori = make_2d_random(d_model, d_model, 2)

    return {
        'Wq': scale_w_small(Wq_ori, scale),
        'Wk': scale_w_small(Wk_ori, scale),
        'Wv': scale_w_small(Wv_ori, scale)
    }


    pass

# Step 118 - create_multihead_output_projection
def create_multihead_output_projection(d_model, scale=0.02):
    """Initialize Wo of shape (d_model, d_model) for multi-head attention output projection."""
    # TODO: build a (d_model, d_model) random matrix and scale it down by `scale`.
    Wo_ori = make_2d_random(d_model, d_model, 0)
    return scale_w_small(Wo_ori, scale)
    pass

# Step 119 - reshape_to_heads
import numpy as np

def reshape_to_heads(x, n_heads, d_head):
    """Reshape (B, T, d_model) into (B, T, n_heads, d_head)."""
    # TODO: split the last dimension of x into n_heads chunks of size d_head
    B = x.shape[0]
    T = x.shape[1]
    
    return x.reshape(B, T, n_heads, d_head)
    pass

# Step 120 - transpose_heads_to_front
import numpy as np

def transpose_heads_to_front(x_heads):
    """Transpose (B, T, n_heads, d_head) to (B, n_heads, T, d_head)."""
    # TODO: move the heads axis in front of the time axis
    return np.swapaxes(x_heads, 1, 2)
    pass

# Step 121 - get_multihead_n_heads
def get_multihead_n_heads(config):
    # TODO: return the number of attention heads stored in the multi-head config dict.
    return config['n_heads']
    pass

# Step 122 - get_multihead_sequence_length
import numpy as np

def get_multihead_sequence_length(x):
    """Return T from x of shape (B, T, d_model)."""
    # TODO: return the sequence length T from the (B, T, d_model) tensor.
    shape = get_array_shape(x)
    return shape[1]
    pass

# Step 123 - compute_d_head
def compute_d_head(d_model, n_heads):
    # TODO: return the per-head dimension d_head for multi-head attention.
    config = choose_attention_head_config(d_model, n_heads)
    return config['d_head']
    pass

# Step 124 - multihead_masked_softmax_scores
def multihead_masked_softmax_scores(scores, mask):
    """Apply causal mask and row-wise softmax to multi-head attention scores.

    Args:
        scores: ndarray of shape (B, n_heads, T, T)
        mask:   ndarray of shape (T, T), True where positions are kept

    Returns:
        weights: ndarray of shape (B, n_heads, T, T)
    """
    # TODO: mask future positions then row-wise softmax over the last axis
    masked_scores = apply_causal_mask(scores, mask)
    rows = masked_scores.reshape(-1, masked_scores.shape[-1])
    softmax_scores = stable_softmax_2d_rowwise(rows)
    return softmax_scores.reshape(scores.shape)
    pass

# Step 125 - multihead_weighted_sum
import numpy as np

def multihead_weighted_sum(weights, v_heads):
    """Compute per-head attention output as weights @ V across all heads."""
    # TODO: combine attention weights with values across heads
    return matmul(weights, v_heads)
    pass

# Step 126 - transpose_heads_to_back
def transpose_heads_to_back(x_heads):
    # TODO: move the heads axis back so the result has shape (B, T, n_heads, d_head).
    return np.swapaxes(x_heads, -2, -3)
    pass

# Step 127 - get_multihead_output_sequence_length
def get_multihead_output_sequence_length(x_heads_back):
    """Return T from a (B, T, n_heads, d_head) tensor."""
    # TODO: read the sequence-length dimension from x_heads_back's shape
    shape = get_array_shape(x_heads_back)
    return shape[1]
    pass

# Step 128 - merge_heads_to_d_model
import numpy as np

def merge_heads_to_d_model(x_heads_back):
    """Reshape (B, T, n_heads, d_head) into (B, T, d_model)."""
    # TODO: collapse the last two axes into a single d_model axis
    shape = get_array_shape(x_heads_back)
    third_dim = shape[-1] * shape[-2]
    first_dim = shape[0]
    second_dim = shape[1]
    return x_heads_back.reshape(first_dim, second_dim, third_dim)
    pass

# Step 129 - multihead_output_projection_forward
def multihead_output_projection_forward(merged, w_out, b_out):
    """Project the merged multi-head output through the output linear layer.

    Inputs:
      merged: (B, T, d_model)
      w_out:  (d_model, d_model)
      b_out:  (d_model,)
    Returns dict with keys {'out', 'cache'}; cache holds {'merged', 'w_out'}.
    """
    # TODO: project merged through w_out, add b_out, and stash inputs in the cache.
    dict_linear_for = linear_forward(merged, w_out)
    linear = dict_linear_for['y']
    out_dict = bias_add_forward(linear, b_out)
    y = out_dict['y']
    return {
      'out': y,
      'cache': {'merged': merged, 'w_out': w_out}
    }
    pass

# Step 130 - multihead_reshape_transpose_backward
def multihead_reshape_transpose_backward(d_merged, shape_info):
    """Invert merge_heads_to_d_model to recover (B, n_heads, T, d_head) gradients."""
    # TODO: undo the merge/transpose/reshape chain from the forward pass
    n_heads = shape_info['n_heads']
    d_head = shape_info['d_head']
    reshape_heads = reshape_to_heads(d_merged, n_heads, d_head)
    trans_heads = transpose_heads_to_front(reshape_heads)
    return trans_heads
    pass

# Step 131 - ffn_linear_one_forward
def ffn_linear_one_forward(x, w1, b1):
    """First FFN linear: lift (B, T, d_model) up to (B, T, d_ff) and add bias."""
    # TODO: apply the first FFN linear that expands d_model to d_ff
    linear_y = linear_forward(x, w1)['y']
    h1 = bias_add_forward(linear_y, b1)['y']
    return {
        'h1': h1,
        'cache': {'w1': w1, 'x': x}
    }
    pass

# Step 132 - ffn_activation_forward
def ffn_activation_forward(h1):
    """Apply ReLU to FFN hidden pre-activations.

    Args:
        h1: ndarray of shape (B, T, d_ff)

    Returns:
        a1: ndarray of shape (B, T, d_ff)
        cache: dict with key 'h1'
    """
    # TODO: apply ReLU activation in the FFN hidden layer and cache h1
    relu = relu_forward(h1)
    a1 = relu['y']
    return a1, {
        'h1': h1
    }
    pass

# Step 133 - ffn_linear_two_forward
def ffn_linear_two_forward(a1, w2, b2):
    # TODO: project a1 (B, T, d_ff) down to (B, T, d_model) using w2 and b2, return h2 and cache
    linear_y = linear_forward(a1, w2)['y']
    h2 = bias_add_forward(linear_y, b2)['y']
    return {
        'h2': h2,
        'cache': {'a1': a1, 'w2': w2}
    }
    pass

# Step 134 - ffn_backward
def ffn_backward(d_out, cache):
    """Backprop through linear2 -> ReLU -> linear1 of the FFN.

    cache keys: 'x', 'w1', 'h1', 'a1', 'w2'.
    Returns dict with keys: 'dx', 'dw1', 'db1', 'dw2', 'db2'.
    """
    # TODO: route d_out back through linear2, ReLU, and linear1 to get input and param grads
    # get parameters from cache keys
    x = cache['x']
    w1 = cache['w1']
    w2 = cache['w2']
    a1 = cache['a1']
    h1 = cache['h1']

    # flat the matrices
    a1_flat = a1.reshape(-1, a1.shape[-1])
    x_flat = x.reshape(-1, x.shape[-1])
    dout_flat = d_out.reshape(-1, d_out.shape[-1])

    # calculate the second linear layer
    linear2_cache = {'x': a1_flat, 'w': w2}
    da1 = linear_backward_dx(dout_flat, linear2_cache)
    dw2 = linear_backward_dw(dout_flat, linear2_cache)
    db2 = bias_add_backward_db(dout_flat, {})

    # calculate the activation layer
    h1_flat = h1.reshape(a1_flat.shape)
    dh1 = relu_backward(da1, {'x': h1_flat})

    # calculate the first layer
    linear1_cache = {'x': x_flat, 'w': w1}
    dx = linear_backward_dx(dh1, linear1_cache)
    dw1 = linear_backward_dw(dh1, linear1_cache)
    db1 = bias_add_backward_db(dh1, {})

    return {
        'dx': dx.reshape(x.shape), 'dw1': dw1, 'db1': db1, 'dw2': dw2, 'db2': db2
    } 
    pass

# Step 135 - residual_forward
def residual_forward(x, sublayer_out):
    """Return x + sublayer_out for a residual connection."""
    # TODO: add the sublayer output to its input to form a residual connection.
    return x + sublayer_out
    pass

# Step 136 - residual_backward
def residual_backward(d_y):
    """Backprop through y = x + sublayer_out. Returns (d_x, d_sublayer_out)."""
    # TODO: route the upstream gradient to both branches of the residual add.
    return d_y.copy(), d_y.copy()
    pass

# Step 137 - pre_layernorm_sublayer_forward
def pre_layernorm_sublayer_forward(x, ln_params, sublayer_fn, sublayer_params):
    # TODO: apply LayerNorm to x, run sublayer_fn on the result, then residual-add back to x.
    # get layernorm parameters
    gamma = ln_params['gamma']
    beta = ln_params['beta']
    eps = 1e-5

    layernorm_forward = layernorm_forward_affine(x, gamma, beta, eps)
    sublayer_result = sublayer_fn(layernorm_forward['y'], sublayer_params)
    y = residual_forward(x, sublayer_result['y'])
    return {
        'y': y,
        'cache': {'ln_cache': layernorm_forward['cache'], 
        'sublayer_cache': sublayer_result['cache'],
        'x': x}
    }
    pass

# Step 138 - transformer_block_forward
def transformer_block_forward(x, block_params):
    """Run one pre-LN Transformer block forward.

    Args:
        x: ndarray of shape (B, T, d_model).
        block_params: dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        dict with 'y' (B, T, d_model) and 'cache' with keys
        'attn_branch' and 'ffn_branch'.
    """
    # TODO: compose pre-LN attention sublayer then pre-LN FFN sublayer with residuals
    B, T, d_model = x.shape
    
    # Attention layer
    def attn_layer(x, attn_params):
        # get parameters
        Wq = attn_params['Wq']
        Wk = attn_params['Wk']
        Wv = attn_params['Wv']
        n_heads = attn_params['n_heads']

        # calculate q, k, v, d_head
        q = x @ Wq 
        k = x @ Wk
        v = x @ Wv
        d_head = compute_d_head(d_model, n_heads)

        # reshape q, k, v
        q = transpose_heads_to_front(reshape_to_heads(q, n_heads, d_head))
        k = transpose_heads_to_front(reshape_to_heads(k, n_heads, d_head))
        v = transpose_heads_to_front(reshape_to_heads(v, n_heads, d_head))
        mask = build_causal_mask(T)

        # calculate scores
        scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(d_head)
        # calculate the masked softmax scores
        scores = multihead_masked_softmax_scores(scores, mask)
        # calculate per head attention, transpose the last two axes, merge the last two axes
        scores = merge_heads_to_d_model(transpose_heads_to_back(multihead_weighted_sum(scores, v)))
        y = multihead_output_projection_forward(scores, attn_params['Wo'], attn_params['bo'])['out']

        return {
            'y': y,
            'cache': {
                'x': x,
                'q': q,
                'k': k,
                'v': v,
                'Wq': Wq,
                'Wk': Wk,
                'Wv': Wv,
                'Wo': attn_params['Wo'],
                'merged': scores,
                'mask': mask,
                'scale': np.sqrt(d_head)
            }
        }
    
    # FFN layer
    def ffn_layer(x, ffn_params):
        # get parameters
        w1 = ffn_params['w1']
        w2 = ffn_params['w2']
        b1 = ffn_params['b1']
        b2 = ffn_params['b2']

        # calculate ffn layer using linear forward - activation - linear forward
        h1 = ffn_linear_one_forward(x, w1, b1)['h1']
        a1, _ = ffn_activation_forward(h1)
        h2 = ffn_linear_two_forward(a1, w2, b2)['h2']
        
        return {
            'y': h2,
            'cache': {
                'x': x,
                'w1': w1,
                'h1': h1,
                'a1': a1,
                'w2': w2 
            }
        }
    
    # y1 = x + Attn(LN1(x))
    ln1 = block_params['ln1']
    ln2 = block_params['ln2']
    
    # y1 = x + Attn(LN1(x))
    attn_result = pre_layernorm_sublayer_forward(x, ln1, attn_layer, block_params['attn'])
    # y2 = y1 + FFN(LN2(y1))
    ffn_result = pre_layernorm_sublayer_forward(attn_result['y'], ln2, ffn_layer, block_params['ffn'])

    return {
        'y': ffn_result['y'],
        'cache': {
            'attn_branch': attn_result['cache'],
            'ffn_branch': ffn_result['cache']
        }
    }
    pass

# Step 139 - transformer_block_backward
def transformer_block_backward(d_y, cache, block_params):
    """Backward pass for a pre-LN Transformer block.

    Args:
        d_y: upstream gradient w.r.t. block output, shape (B, T, D).
        cache: dict from transformer_block_forward, with keys 'attn_branch' and 'ffn_branch'.
        block_params: nested dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        (d_x, grads) where d_x has shape (B, T, D) and grads is a nested dict
        with keys 'ln1', 'ln2', 'attn', 'ffn' mirroring block_params.
    """
    # Tip: recover x from cache['attn_branch']['x'] and call _complete_block_cache(x, block_params)
    # to guarantee every field the backward helpers need is present, no matter what the forward saved.
    # TODO: reverse the FFN branch then the attention branch, summing residual + sublayer gradients
    
    # get parameters and branches from previous steps 
    x = cache['attn_branch']['x']
    block_cache = _complete_block_cache(x, block_params)

    # do the ffn backward process
    d_ln2, ffn_grads = _ffn_sublayer_backward(d_y, block_cache['ffn_branch']['sublayer_cache'], block_params['ffn'])
    d_ffn_out, d_gamma_ffn, d_beta_ffn = layernorm_backward_affine(d_ln2, block_cache['ffn_branch']['ln_cache'])
    d_ffn_out = d_y + d_ffn_out

    # do the attn backward process
    d_ln1, attn_grads = _attn_sublayer_backward(d_ffn_out, block_cache['attn_branch']['sublayer_cache'], block_params['attn'])
    d_x, d_gamma_attn, d_beta_attn = layernorm_backward_affine(d_ln1, block_cache['attn_branch']['ln_cache'])
    d_x = d_x + d_ffn_out

    return d_x, {
        'ln1': {'gamma': d_gamma_attn, 'beta': d_beta_attn},
        'ln2': {'gamma': d_gamma_ffn, 'beta': d_beta_ffn},
        'attn': attn_grads,
        'ffn': ffn_grads
    }

    pass

# Step 140 - stack_transformer_blocks
import numpy as np

def stack_transformer_blocks(n_layers, d_model, n_heads, d_ff):
    """Build a list of n_layers Transformer block parameter dicts.

    Each block dict has keys 'ln1', 'attn', 'ln2', 'ffn'.
    """
    # TODO: create n_layers initialized block parameter dicts and return them as a list
    params_stack = []
    for _ in range(n_layers):
        # initialize parameters (pre-attention LayerNorm)
        params = {}
        gamma1 = np.ones(d_model)
        beta1 = np.zeros(d_model)

        # attention layer
        attn_dict = create_multihead_qkv_projections(d_model, scale=0.02)
        Wo = create_multihead_output_projection(d_model, scale=0.02)
        bo = np.zeros(d_model)
        attn_dict['Wo'] = Wo
        attn_dict['bo'] = bo

        # pre-FFN LayerNorm
        gamma2 = np.ones(d_model)
        beta2 = np.zeros(d_model)

        # FFN layer
        W1_ori = make_2d_random(d_model, d_ff, 0)
        W1 = scale_w_small(W1_ori, scale=0.02)
        W2_ori = make_2d_random(d_ff, d_model, 0)
        W2 = scale_w_small(W2_ori, scale=0.02)
        b1 = np.zeros(d_ff)
        b2 = np.zeros(d_model)

        params['ln1'] = {'gamma': gamma1, 'beta': beta1}
        params['ln2'] = {'gamma': gamma2, 'beta': beta2}
        params['attn'] = attn_dict
        params['ffn'] = {'W1': W1, 'W2': W2, 'b1': b1, 'b2': b2}
        params_stack.append(params)

    return params_stack



        
    pass

# Step 141 - forward_through_all_blocks
def forward_through_all_blocks(x, blocks):
    """Run x through every Transformer block in order, collecting caches."""
    # TODO: thread x through each block in `blocks`, collecting per-block caches
    cache = []
    for params in blocks:
        block = transformer_block_forward(x, params)
        cache.append(block['cache'])
        x = block['y']

    return x, cache  

    pass

# Step 142 - backward_through_all_blocks
def backward_through_all_blocks(d_y, caches, blocks):
    """Backprop through a stack of Transformer blocks.

    Inputs:
      d_y     : (B, T, d_model) upstream gradient at the top of the stack
      caches  : list of per-block forward caches
      blocks  : list of per-block parameter dicts

    Returns:
      d_x        : (B, T, d_model) gradient at the input of the stack
      grads_list : list of per-block parameter-gradient dicts, in block order
    """
    # TODO: walk the blocks in reverse, calling transformer_block_backward each step.
    grads_list = []
    for i in range(len(blocks)-1, -1, -1):
      dx, block = transformer_block_backward(d_y, caches[i], blocks[i])
      grads_list.append(block)
      d_y = dx
    
    grads_list.reverse()
    
    return d_y, grads_list

    pass

# Step 143 - final_layernorm_forward
def final_layernorm_forward(x, gamma, beta):
    """Apply LayerNorm to a (B, T, d_model) tensor with affine params gamma, beta.

    Returns (y, cache) where cache has keys 'x', 'mean', 'var', 'x_hat', 'gamma'.
    """
    # TODO: normalize each (b, t) position across the d_model channels, then apply gamma/beta.
    x_flat = x.reshape(-1, x.shape[-1])
    layernorm_cache = layernorm_forward_affine(x_flat, gamma, beta, eps=1e-5)
    y_flat = layernorm_cache['y']
    
    # reshape the result
    y = y_flat.reshape(x.shape)
    layernorm_cache['cache']['x'] =  layernorm_cache['cache']['x'].reshape(x.shape)
    layernorm_cache['cache']['x_hat'] =  layernorm_cache['cache']['x_hat'].reshape(x.shape)
    layernorm_cache['cache']['mean'] =  layernorm_cache['cache']['mean'].reshape(x.shape[0], x.shape[1], 1)
    layernorm_cache['cache']['var'] =  layernorm_cache['cache']['var'].reshape(x.shape[0], x.shape[1], 1)

    return y, layernorm_cache['cache']
    pass

# Step 144 - lm_head_linear_forward
def lm_head_linear_forward(x, w_lm, b_lm):
    """Project hidden states (B,T,d_model) to logits (B,T,vocab_size)."""
    # TODO: project final hidden states to vocab-size logits via the language model head.
    x_flat = x.reshape(-1, x.shape[-1])
    linear_cache = linear_forward(x_flat, w_lm)
    bias_cache = bias_add_forward(linear_cache['y'], b_lm)
    
    # reshape
    y = bias_cache['y'].reshape(x.shape[0], x.shape[1], w_lm.shape[-1])
    return {'logits': y, 
    'cache': {'w_lm': w_lm, 'x': x}}
    pass

# Step 145 - full_model_forward
def full_model_forward(x_ids, model_params):
    """Run embeddings, all blocks, final LN, and LM head; return logits and caches."""
    # TODO: chain token+positional embeddings, Transformer blocks, final LayerNorm, and LM head.
    # token and positional embeddings
    token_mat = model_params['tok_emb']
    tok_emb, tok_emb_cache = token_embedding_forward(x_ids, token_mat)
    pos_mat = model_params['pos_emb']
    pos_emb = slice_positional_embedding(pos_mat, x_ids.shape[1])
    x = add_token_and_positional_embeddings(tok_emb, pos_emb)

    # Transformer blocks + final LayerNorm + LM head
    blocks = model_params['blocks']
    transformer_x, transformer_cache = forward_through_all_blocks(x, blocks)
    gamma, beta = model_params['ln_f']['gamma'], model_params['ln_f']['beta']
    layernorm_y, layernorm_cache = final_layernorm_forward(transformer_x, gamma, beta)
    w_lm, b_lm = model_params['lm_head']['w_lm'], model_params['lm_head']['b_lm']
    forward_dict = lm_head_linear_forward(layernorm_y, w_lm, b_lm)

    # get results
    caches = {}
    logits = forward_dict['logits']
    caches['emb'] = tok_emb_cache
    caches['blocks'] = transformer_cache
    caches['ln_f'] = layernorm_cache
    caches['lm_head'] = forward_dict['cache']

    return logits, caches
    pass

# Step 146 - full_model_backward
def full_model_backward(d_logits, caches, model_params):
    """Propagate d_logits back through LM head, final LN, blocks, and embeddings.

    Args:
        d_logits: (B, T, V) gradient w.r.t. the model output
        caches: nested dict from full_model_forward with keys
                'emb', 'blocks', 'ln_f', 'lm_head'
        model_params: nested dict matching the forward's parameter tree

    Returns:
        grads: nested dict mirroring model_params with keys
               'tok_emb', 'pos_emb', 'blocks', 'ln_f': {'gamma', 'beta'},
               'lm_head': {'w_lm', 'b_lm'}
    """
    # TODO: walk the forward chain in reverse, returning a grads tree shaped like model_params
    # grads = {}
    # calculate dw_lm, db and dz
    x = caches['lm_head']['x']
    dw_lm = np.einsum("btd,btv -> dv", x, d_logits)
    db_lm = np.sum(d_logits, axis = (0, 1))
    dz = d_logits @ caches['lm_head']['w_lm'].T

    # LN layer
    caches['ln_f']['eps'] = 1e-5
    dz_flat = dz.reshape(-1, dz.shape[-1])
    caches['ln_f']['x_hat'] = caches['ln_f']['x_hat'].reshape(dz_flat.shape)
    layernorm_dict = layernorm_backward_full(dz_flat, caches['ln_f'])

    # Transformer backward layer
    d_ln_flat = layernorm_dict['dx']
    d_ln = d_ln_flat.reshape(dz.shape)
    d_emb, grads_list = backward_through_all_blocks(d_ln, caches['blocks'], model_params['blocks'])

    # split the embeddings
    d_emb_dict = embedding_sum_backward(d_emb)
    d_tok_emb = token_embedding_backward(d_emb_dict['d_token_emb'], caches['emb']['tok_cache'])
    d_pos_emb = np.zeros_like(model_params['pos_emb'])
    d_pos_emb[:caches['emb']['seq_len']] = d_emb_dict['d_pos_emb']

    return {
        'tok_emb': d_tok_emb,
        'pos_emb': d_pos_emb,
        'blocks': grads_list,
        'ln_f': {'gamma': layernorm_dict['dgamma'], 'beta': layernorm_dict['dbeta']},
        'lm_head': {'w_lm': dw_lm, 'b_lm': db_lm}
    }



    pass

# Step 147 - initialize_adam_moments
import numpy as np

def initialize_adam_moments(model_params):
    """Allocate zeroed Adam first- and second-moment buffers matching model_params."""
    # TODO: walk the nested parameter dict and build parallel (m, v) zero buffers
    m = {}
    v = {}

    for key in model_params:
        if isinstance(model_params[key], dict):
            m[key], v[key] = initialize_adam_moments(model_params[key])
        elif isinstance(model_params[key], list):
            moments = [initialize_adam_moments(param) for param in model_params[key]]
            m[key] = [moment[0] for moment in moments]
            v[key] = [moment[1] for moment in moments]
        else:
            m[key] = np.zeros_like(model_params[key])
            v[key] = np.zeros_like(model_params[key])

    return m,v

    pass

# Step 148 - initialize_adam_step_counter
def initialize_adam_step_counter():
    """Return the initial Adam step counter t."""
    # TODO: return the starting value of the Adam time-step counter.
    return 0
    pass

# Step 149 - adam_increment_step
def adam_increment_step(t):
    """Return t + 1 so Adam bias correction sees a positive step."""
    # TODO: return the next Adam step counter value
    return t + 1
    pass

# Step 150 - adam_update_first_moment
import numpy as np

def adam_update_first_moment(m, grad, beta1):
    """Return the updated Adam first-moment estimate."""
    # TODO: blend previous moment m with current grad using decay beta1
    m_t = elementwise_multiply(beta1, m) + elementwise_multiply((1 - beta1), grad)
    return m_t
    pass

# Step 151 - adam_update_second_moment
def adam_update_second_moment(v_prev, grad, beta2):
    """Update Adam's second-moment estimate v using squared gradient EMA."""
    # TODO: blend v_prev with the squared gradient using beta2
    v_t = elementwise_multiply(beta2, v_prev) + elementwise_multiply((1 - beta2), grad**2)
    return v_t
    pass

# Step 152 - adam_bias_correction
def adam_bias_correction(m, v, beta1, beta2, t):
    """Return bias-corrected (m_hat, v_hat) for Adam at step t."""
    # TODO: divide m and v by (1 - beta**t) factors to remove init bias
    m_hat = m / (1 - np.power(beta1, t))
    v_hat = v / (1 - np.power(beta2, t))
    return m_hat, v_hat
    pass

# Step 153 - adam_parameter_update
import numpy as np

def adam_parameter_update(param, m_hat, v_hat, lr, eps):
    """Apply the Adam update: param - lr * m_hat / (sqrt(v_hat) + eps)."""
    # TODO: return the updated parameter array of the same shape as param.
    param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return param
    pass

# Step 154 - wire_full_training_loop
def wire_full_training_loop(params, train_ids, val_ids, block_size, batch_size, n_steps, lr, betas, eps):
    """Run the full GPT training loop for n_steps and return (updated_params, history)."""
    # TODO: drive sample-batch -> forward -> loss -> backward -> Adam-update for n_steps...
    rng = np.random.default_rng()

    def adam_update(params, grads, m, v, t):
        for key in params:
            if isinstance(params[key], dict):
                params[key], m[key], v[key] = adam_update(params[key], grads[key], m[key], v[key], t)
            elif isinstance(params[key], list):
                results = [adam_update(pi, gi, mi, vi, t) for pi, gi, mi, vi in zip(params[key], grads[key], m[key], v[key])]
                params[key] = [result[0] for result in results]
                m[key] = [result[1] for result in results]
                v[key] = [result[2] for result in results]
            else:
                m[key] = adam_update_first_moment(m[key], grads[key], betas[0])
                v[key] = adam_update_second_moment(v[key], grads[key], betas[1])
                m_hat, v_hat = adam_bias_correction(m[key], v[key], betas[0], betas[1], t)
                params[key] = adam_parameter_update(params[key], m_hat, v_hat, lr, eps)
        return params, m, v
    
    # initialize parameters
    adam_m, adam_v = initialize_adam_moments(params)
    t = initialize_adam_step_counter()
    history = []

    # calculate according to sample-batch - forward - loss - backward - adam_update
    for step in range(n_steps):
        X, Y = get_batch(train_ids, block_size, batch_size ,rng)
        logits, caches = full_model_forward(X, params)
        # calculate loss
        logits_flat = logits.reshape(-1, logits.shape[-1])
        targets_flat = Y.reshape(-1)
        probs = logits_to_probs_rowwise(logits_flat)
        loss = cross_entropy_loss(probs, targets_flat)
        # calculate dlogits
        dlogits_flat = compute_dlogits(probs, targets_flat)
        dlogits = dlogits_flat.reshape(logits.shape)
        # calculate backward process
        caches['emb'] = {'tok_cache': caches['emb'], 'seq_len': dlogits.shape[1]}
        grads = full_model_backward(dlogits, caches, params)
        # adam update
        t += 1 # update t every loop
        params, adam_m, adam_v = adam_update(params, grads, adam_m, adam_v, t)
        history.append({'step': step, 'train_loss': loss})
    
    return params, history
    pass

# Step 155 - logging_and_validation_loss
def logging_and_validation_loss(params, val_ids, block_size, batch_size, n_eval_batches):
    """Estimate validation cross-entropy loss by averaging over several batches."""
    # TODO: sample n_eval_batches from val_ids and average the per-batch cross-entropy loss
    rng = np.random.default_rng()
    loss = 0

    for batch in range(n_eval_batches):
        X, Y = get_batch(val_ids, block_size, batch_size, rng)
        logits, caches = full_model_forward(X, params)
        logits_flat = logits.reshape(-1, logits.shape[-1])
        targets_flat = Y.reshape(-1)
        probs = stable_softmax_2d_rowwise(logits_flat)
        batch_loss = cross_entropy_loss(probs, targets_flat)
        loss += batch_loss
    
    return loss / n_eval_batches
    pass

# Step 156 - encode_prompt
import numpy as np

def encode_prompt(prompt, stoi):
    """Encode a string prompt to an int ndarray of shape (1, T)."""
    # TODO: convert prompt characters to ids via stoi and reshape to (1, T)
    token_ids = encode_string(prompt, stoi)
    return np.array(token_ids).reshape(1, len(token_ids))
    pass

# Step 157 - crop_context_to_block_size
def crop_context_to_block_size(context_ids, block_size):
    # TODO: keep only the most recent block_size tokens of a (1, T) context
    T = context_ids.shape[1]
    end_id = min(T, block_size)
    return context_ids[:, -end_id:]
    pass

# Step 158 - forward_to_get_logits
def forward_to_get_logits(params, context_ids):
    """Run the full model forward and return only the logits tensor."""
    # TODO: drive the full Tiny GPT forward pipeline and return logits of shape (1, T, V).
    return full_model_forward(context_ids, params)[0]
    pass

# Step 159 - take_last_position_logits
def take_last_position_logits(logits):
    """Return logits at the final time step with shape (1, vocab_size)."""
    # TODO: slice out the logits at the final time step from a (1, T, V) tensor.
    return logits[:, -1, :]
    pass

# Step 160 - apply_temperature
def apply_temperature(logits, temperature):
    """Scale logits by 1/temperature before softmax sampling."""
    # TODO: rescale logits by the temperature to sharpen or flatten sampling
    return logits / temperature
    pass

# Step 161 - top_k_filter
def top_k_filter(logits, k):
    """Return logits with all but the top-k entries per row set to -inf."""
    # TODO: keep only the top-k logits per row, replace the rest with -inf.
    filtered = np.full_like(logits, -np.inf)
    idx = min(k, logits.shape[1])
    partition_idx = np.argpartition(logits, logits.shape[1]-idx, axis=1)
    top_idx = partition_idx[:, -k:]

    rows = np.arange(logits.shape[0])[:, None]
    filtered[rows, top_idx] = logits[rows, top_idx]

    return filtered
    pass

# Step 162 - softmax_to_probs
def softmax_to_probs(logits):
    """Convert (1, V) logits into a row-wise probability distribution."""
    # TODO: apply numerically stable row-wise softmax to the input logits
    return stable_softmax_2d_rowwise(logits)
    pass

# Step 163 - sample_one_token
def sample_one_token(probs, rng):
    """Sample one token id from probs of shape (1, vocab_size) using rng."""
    # TODO: draw a single next-token id from the categorical distribution probs[0]
    return rng.choice(probs.shape[1], p=probs[0])
    pass

# Step 164 - append_token_to_sequence
import numpy as np

def append_token_to_sequence(context_ids, token_id):
    """Append token_id as a new final column to context_ids of shape (1, T)."""
    # TODO: return a (1, T+1) int array with token_id appended on the time axis
    return np.append(context_ids, [[token_id]], axis=1)
    pass

# Step 165 - generation_loop_for_n_steps
def generation_loop_for_n_steps(params, prompt_ids, n_new_tokens, block_size, temperature, top_k, rng):
    """Iteratively generate n_new_tokens by repeatedly forwarding the cropped context."""
    # TODO: loop n_new_tokens times: crop, forward, last-step, temperature, top-k, softmax, sample, append
    context_ids = prompt_ids.copy()

    # extends a prompt using for loop
    # crop - forward - last-step - temperature - top-k - softmax - sample - append
    for _ in range(n_new_tokens):
        cropped_context_ids = crop_context_to_block_size(context_ids, block_size)
        logits = forward_to_get_logits(params, cropped_context_ids)
        pos_logits = take_last_position_logits(logits)
        scaled_logits = apply_temperature(pos_logits, temperature)
        top_logits = top_k_filter(scaled_logits, top_k)
        probs = softmax_to_probs(top_logits)
        next_token_id = sample_one_token(probs, rng)
        context_ids = append_token_to_sequence(context_ids, next_token_id)
    
    return context_ids
    pass

# Step 166 - decode_final_sequence
def decode_final_sequence(generated_ids, itos):
    """Decode a (1, T) id tensor into a string using itos."""
    # TODO: take the single row of generated_ids and decode it into a string.
    generated_ids = generated_ids.reshape(-1)
    return decode_ids(generated_ids, itos)
    pass

