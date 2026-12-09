# Development Log 

### 23/11/2026

Created repository with structured sections. Roughly planned the design of the project and created needed files/folders. 
Researched into neural networks and functions relating to that
- ReLu (Rectified Linear Unit)
- Sigmoid
Learned about hidden layers and how they are trained to hold different weights and biases and compared at the end

### 29/11/2026

Created rough training data (subject to change) and also started programming the network, data and model files. 
Programmed the sigmoid function along with the training data extraction in data.py and model extraction in model.py
Learned about the csv library and the methods that come with it (DictReader, nextline, etc)

I also researched into neural network structures and learnt about MLP (Multi Layer Perceptron) which consists for 1-2 hidden layers with around 16-512 neurons each using ReLu activations. Decided to start with a simple version having 7 input neurons with a hidden layer consisting of 6 neurons feeding into an output.
(7 -> 6 -> 1)

### 09/12/2026

Created the hidden neurons using ReLu and the output neuron using sigmoid. Tested with the training data and got 1.0 every time due to the large wordcount skewing the other measures. 

Researched about backpropagation and decided to choose a simplified version instead of using true backpropagation, however when I implemented it the entire neural network crashed because of the similarity of updating all the neurons meant that the features were being treated similarly producing inaccurate predictions. 

Reverted to a only updating the output weights and biases, created a saveModel() function to save the updates values to a csv, meaning that the neural network is basically finished.
