import os
import numpy as np

DATA_PATH = os.path.join('../training_data')

actions = np.array(["you", "hello", "morning", "good", "nice", "meet"])

no_sequences = 30

sequence_length = 30