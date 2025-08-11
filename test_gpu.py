import tensorflow as tf
# Get the list of available physical GPU devices
gpus = tf.config.list_physical_devices('GPU')

if gpus:
    # If a GPU is available, TensorFlow will automatically use it.
    # We can see the details of the GPU.
    try:
        # Currently, memory growth needs to be the same across GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        print("TensorFlow will use the GPU:", gpus[0])
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(e)
else:
    print("TensorFlow cannot find the GPU. It will use the CPU instead.")