The Trainer object requires some setup before it can be created. In particular, it requires:

* Two pytorch models (the generator and the discriminator)
* The optimizer and loss function for each model
* A function to draw from the latent space
* A function to draw from the real data
* The device on which to train the models
* Optionally, the Trainer object can also take:
* A ToTrain object
* The desired positive result threshold for the discriminator, used for calculating certain metrics

### Environment Setup
The package requires pandas, numpy, matplotlib, and pytorch. To install pytorch, follow the directions at: https://pytorch.org/get-started/locally/

#### subheader

Numpy, pandas, and matplotlib can be installed via pip, but will also be installed automatically on installing the package. The package can be installed via pip by running the command: `pip install git+https://github.com/deoliveirajoshua/pytorch_GAN_package.git`
### Imports
First, we need to import the packages we plan on using.
```python
from GANTrainer.SimpleGANTrainer import SimpleGANTrainer
from GANTrainer.ToTrain import TwoFiveRule
import torch
import torch.nn as nn
import numpy as np
```


### Designing the GAN

Before we can train a GAN, we need to know what we want the GAN to do. For this tutorial, we will create an extremely simple GAN - the generator will generate 7-bit even binary numbers, and the discriminator will distinguish between even and odd 7-bit binary numbers.

### Models

The simplest possible generator which meets our requirements is a single layer consisting of 7 inputs and outputs and with a Sigmoid activation. This model is defined as follows:
```python
# Generator
class Generator(nn.Module):
		
 def __init__(self):
	 super(Generator, self).__init__()
	 self.dense_layer = nn.Linear(7, 7)
	 self.activation = nn.Sigmoid()
		
 def forward(self, x):
 	return self.activation(self.dense_layer(x))
```

Our discriminator is similarly simple. It consists of a single layer with 7 inputs and 1 output, again with a Sigmoid activation. It is defined as follows:

```python
# Discriminator
class Discriminator(nn.Module):
    	
 def __init__(self):
  super(Discriminator, self).__init__()
 	self.dense = nn.Linear(7, 1)
 	self.activation = nn.Sigmoid()

 def forward(self, x):
 	return self.activation(self.dense(x))
```

Finally, we create the model objects:

```python
# Model objects
gen = Generator()
dis = Discriminator()
```

The Trainer object stores the models in its models dictionary. Specifically, the models dictionary is of the form: `{“G”:generator, “D”:discriminator}`. The models are kept in training mode normally, though the discriminator is set to eval mode while training the generator, and the `eval(model, in_dat)` function sets the specified model to eval mode before evaluating, and returns it to train mode afterwards.

### Optimizers and Loss Functions

For our GAN we simply use built-in optimizers and loss functions:
```python
# built-in optimizers and loss functions:
gen_opt = torch.optim.Adam(gen.parameters(), lr=0.001)
dis_opt = torch.optim.Adam(dis.parameters(), lr=0.001)

gen_loss = nn.BCELoss()
dis_loss = nn.BCELoss()
```
However, any optimizers and loss functions which work in a pytorch training loop, including custom objects, work perfectly fine with the Trainer object.

### Latent Space and Dataset Functions

We now need functions to draw from the latent space and dataset. The latent space is the parameter space from which the generator draws. For our GAN, this is just a simple random tensor of size 7:
```python
# random tensor of size 7
def lat_space(batch_size, dev):
	return torch.randint(0, 2, size=(batch_size, 7), device=dev).float()
```
The dataset function is a function designed to return a batch of real data. Real data for us is just an even number, so it’s easier to generate data than retrieve it from a database.
```python
# dataset function
def batch_from_data(batch_size, dev):
	max_int = 128
	# Get the number of binary places needed to represent the maximum number
	max_length = int(math.log(max_int, 2))

	# Sample batch_size number of integers in range 0-max_int
	sampled_integers = np.random.randint(0, int(max_int / 2), batch_size)

 # create a list of labels - all ones because all numbers are even
	labels = [1] * batch_size

	# Generate a list of binary numbers for training.
	data = [list_from_num(int(x * 2)) for x in sampled_integers]
	data = [([0] * (max_length - len(x))) + x for x in data]

	return torch.tensor(data, device=dev).float()
 
 def list_from_num(num):
  return [int(x) for x in list(bin(num))[2:]]
```
Both the latent space and dataset functions take the parameters `(batch_size, device)`. The `batch_size` parameter determines the size of the batch, and the device parameter is the device on which the tensors are created.
The functions must output a tensor of the shape `(batch_size, input_size)` - the outputs of the latent space and dataset functions are passed directly into the generator and discriminator respectively.

### Device

The Trainer object supports training on any device visible to PyTorch. We want to train on the GPU, so we use:
```python
# train on GPU
GAN_DEVICE = "cuda"
```
If we do not have a GPU, we would use:
```python
# train without GPU
GAN_DEVICE = "cpu"
  ```
### ToTrain Object

ToTrain objects are objects designed to determine which model to train during the training process. The package comes with a number of built-in ToTrain objects, and they are designed to be as easy as possible to build your own custom ToTrain object.
Our GAN just uses the Two-Five Rule ToTrain object, which trains the generator for two epochs then trains the discriminator for five epochs.

### Discriminator Positive Threshold

The Trainer object allows the user to specify the threshold above which output from the discriminator is considered to be positive. This only impacts calculation of certain metrics (precision, recall, and false positive rate specifically), and does not affect training.
By default, this parameter is set to 0.5 if not specified. This is fine for our purposes, and so we do not set this parameter.

### Creating the Trainer Object

All that is left to do is to create the trainer object. This is done by:
```python
# trainer object creation
gan = SimpleGANTrainer(gen, dis, lat_space, batch_from_data, gen_loss, dis_loss, gen_opt, dis_opt, device, sw)